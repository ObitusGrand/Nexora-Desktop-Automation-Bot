"""
NEXORA OmniParser v2 Vision Engine
==================================
YOLO-based icon detection + PaddleOCR text extraction.
Target: <500ms full screen parse + SoM annotation.

This module handles the visual perception part of the hybrid screen parser.
It detects icons and text that might not be present in the accessibility tree.
"""

import logging
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

# Guard against PaddlePaddle 3.x CPU oneDNN crashes before paddle imports
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_DISABLE_ONEDNN", "1")

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    CV2_AVAILABLE = False

# Lazy imports for heavy ML libraries
_YOLO = None
_PaddleOCR = None

logger = logging.getLogger(__name__)

class OmniParserEngine:
    """
    Hybrid Vision Engine using YOLO for icons and PaddleOCR for text.
    """

    def __init__(
        self,
        icon_model_path: str = "weights/icon_detect.pt",
        ocr_model_path: Optional[str] = None,
        ocr_lang: str = "en",
        use_gpu: bool = False
    ):
        self.icon_model_path = Path(icon_model_path)
        self.ocr_model_path = Path(ocr_model_path) if ocr_model_path else None
        self.ocr_lang = ocr_lang
        self.use_gpu = use_gpu

        self.icon_model = None
        self.ocr_engine = None
        self._ocr_backend = None  # 'paddle' | 'easyocr' | 'pytesseract'
        self._initialized = False

    def _lazy_init(self):
        """Initialize models only when needed to save memory/startup time."""
        if self._initialized:
            return

        global _YOLO, _PaddleOCR

        # Initialize YOLO
        if self.icon_model_path.exists():
            try:
                if _YOLO is None:
                    from ultralytics import YOLO
                    _YOLO = YOLO

                self.icon_model = _YOLO(str(self.icon_model_path))
                if self.use_gpu:
                    self.icon_model.to("cuda")
                logger.info(f"Loaded icon detection model: {self.icon_model_path}")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
        else:
            logger.warning(f"Icon model not found at {self.icon_model_path}. Icon detection will be skipped.")

        # Initialize OCR engine: PaddleOCR -> EasyOCR fallback -> pytesseract fallback
        try:
            if _PaddleOCR is None:
                from paddleocr import PaddleOCR
                _PaddleOCR = PaddleOCR

            try:
                self.ocr_engine = _PaddleOCR(lang=self.ocr_lang)
                self._ocr_backend = "paddle"
                logger.info(f"Initialized PaddleOCR (lang={self.ocr_lang})")
            except Exception as e1:
                try:
                    self.ocr_engine = _PaddleOCR(
                        use_angle_cls=True,
                        lang=self.ocr_lang,
                        use_gpu=self.use_gpu,
                        enable_mkldnn=False if not self.use_gpu else True,
                        show_log=False,
                    )
                    self._ocr_backend = "paddle"
                    logger.info(f"Initialized PaddleOCR 2.x (lang={self.ocr_lang}, gpu={self.use_gpu})")
                except Exception as e2:
                    raise Exception(f"PaddleOCR 3.x init failed: {e1}; PaddleOCR 2.x init failed: {e2}")
        except Exception as e:
            logger.warning(f"PaddleOCR unavailable ({e}); trying fallback OCR engines")
            self._init_fallback_ocr()

        self._initialized = True

    def _init_fallback_ocr(self) -> None:
        """Initialize fallback CPU OCR (EasyOCR or pytesseract) when PaddleOCR is unavailable."""
        try:
            import easyocr
            self.ocr_engine = easyocr.Reader([self.ocr_lang], gpu=self.use_gpu)
            self._ocr_backend = "easyocr"
            logger.info(f"Initialized EasyOCR fallback (lang={self.ocr_lang})")
            return
        except Exception:
            pass

        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self.ocr_engine = pytesseract
            self._ocr_backend = "pytesseract"
            logger.info("Initialized pytesseract fallback OCR")
            return
        except Exception:
            pass

        self.ocr_engine = None
        self._ocr_backend = None
        logger.warning("No OCR backend available (PaddleOCR/EasyOCR/Tesseract missing)")

    def parse(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Parse the image using vision models.

        Args:
            image: BGR numpy array (OpenCV format)

        Returns:
            List of detected elements with bboxes and labels.
        """
        self._lazy_init()

        start_time = time.perf_counter()
        detections = []

        # 1. Icon Detection
        if self.icon_model:
            try:
                results = self.icon_model.predict(image, conf=0.25, verbose=False)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        label = self.icon_model.names[cls]

                        detections.append({
                            "type": "icon",
                            "label": label,
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "conf": conf,
                            "source": "vision_icon"
                        })
            except Exception as e:
                logger.error(f"Icon detection error: {e}")

        # 2. Text Detection (OCR)
        if self.ocr_engine:
            try:
                if self._ocr_backend == "easyocr":
                    for poly, text, conf in self.ocr_engine.readtext(image):
                        if not text:
                            continue
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        detections.append({
                            "type": "text",
                            "label": str(text),
                            "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                            "conf": float(conf),
                            "source": "vision_ocr",
                        })
                elif self._ocr_backend == "pytesseract":
                    data = self.ocr_engine.image_to_data(image, output_type=self.ocr_engine.Output.DICT)
                    for idx, text in enumerate(data.get("text", [])):
                        text_clean = (text or "").strip()
                        if not text_clean:
                            continue
                        conf_raw = float(data["conf"][idx]) if data["conf"][idx] != "-1" else 0.0
                        x, y = int(data["left"][idx]), int(data["top"][idx])
                        w, h = int(data["width"][idx]), int(data["height"][idx])
                        detections.append({
                            "type": "text",
                            "label": text_clean,
                            "bbox": [x, y, x + w, y + h],
                            "conf": max(0.0, min(1.0, conf_raw / 100.0)),
                            "source": "vision_ocr",
                        })
                else:
                    # PaddleOCR 3.x uses predict() with no cls argument;
                    # PaddleOCR 2.x uses ocr() with cls=True.
                    results = None
                    if hasattr(self.ocr_engine, 'predict'):
                        results = self.ocr_engine.predict(image)
                    else:
                        results = self.ocr_engine.ocr(image, cls=True)

                    if results:
                        if isinstance(results, list) and len(results) > 0 and isinstance(results[0], dict):
                            for res in results:
                                texts = res.get('rec_texts', [])
                                scores = res.get('rec_scores', [])
                                polys = res.get('dt_polys', [])
                                for text, conf, poly in zip(texts, scores, polys):
                                    if not text:
                                        continue
                                    xs = [p[0] for p in poly]
                                    ys = [p[1] for p in poly]
                                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                                    detections.append({
                                        "type": "text",
                                        "label": text,
                                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                                        "conf": float(conf),
                                        "source": "vision_ocr"
                                    })
                        elif isinstance(results, list) and len(results) > 0 and isinstance(results[0], list):
                            for line in results[0]:
                                if not line:
                                    continue
                                points = line[0]
                                text, conf = line[1]
                                xs = [p[0] for p in points]
                                ys = [p[1] for p in points]
                                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                                detections.append({
                                    "type": "text",
                                    "label": text,
                                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                                    "conf": float(conf),
                                    "source": "vision_ocr"
                                })
            except Exception as e:
                logger.error(f"OCR error ({self._ocr_backend}): {e}")
                if self._ocr_backend == "paddle":
                    self._init_fallback_ocr()

        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.debug(f"OmniParser parse: {len(detections)} elements in {latency_ms:.2f}ms")

        return detections

def get_som_labeled_image(image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """
    Apply Set-of-Mark (SoM) annotations to the image.
    Draws numbered boxes and labels for visualization.
    """
    if not CV2_AVAILABLE:
        from backend.perception.som_annotator import SoMAnnotator
        return SoMAnnotator().annotate(image, detections)

    annotated = image.copy()

    for i, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det["bbox"]

        # Color based on source
        color = (0, 255, 0) if det.get("source") == "uia" else (255, 0, 0)

        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Draw ID label
        label = f"[{i}]"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - h - 5), (x1 + w, y1), color, -1)
        cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return annotated
