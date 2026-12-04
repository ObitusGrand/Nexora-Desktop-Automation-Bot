"""
NEXORA OmniParser v2 Vision Engine
==================================
YOLO-based icon detection + PaddleOCR text extraction.
Target: <500ms full screen parse + SoM annotation.

This module handles the visual perception part of the hybrid screen parser.
It detects icons and text that might not be present in the accessibility tree.
"""

import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np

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

        # Initialize PaddleOCR
        try:
            if _PaddleOCR is None:
                from paddleocr import PaddleOCR
                _PaddleOCR = PaddleOCR

            # PaddleOCR 3.x uses different API; gracefully handle version differences
            try:
                # Try PaddleOCR 3.x API (no use_gpu, use_angle_cls, show_log params)
                self.ocr_engine = _PaddleOCR(
                    lang=self.ocr_lang,
                )
                logger.info(f"Initialized PaddleOCR (lang={self.ocr_lang})")
            except Exception as e1:
                # Fallback to PaddleOCR 2.x API for older versions
                try:
                    self.ocr_engine = _PaddleOCR(
                        use_angle_cls=True,
                        lang=self.ocr_lang,
                        use_gpu=self.use_gpu,
                        show_log=False
                    )
                    logger.info(f"Initialized PaddleOCR 2.x (lang={self.ocr_lang}, gpu={self.use_gpu})")
                except Exception as e2:
                    raise Exception(f"PaddleOCR 3.x init failed: {e1}; PaddleOCR 2.x init failed: {e2}")
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {e}")
            self.ocr_engine = None

        self._initialized = True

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
                # PaddleOCR 3.x uses predict() with no cls argument;
                # PaddleOCR 2.x uses ocr() with cls=True.
                results = None
                if hasattr(self.ocr_engine, 'predict'):
                    # PaddleOCR 3.x API
                    results = self.ocr_engine.predict(image)
                else:
                    # PaddleOCR 2.x API
                    results = self.ocr_engine.ocr(image, cls=True)

                # Handle PaddleOCR 3.x result format (list of dicts or list of lists)
                if results:
                    # PaddleOCR 3.x: results is a list of dicts with 'rec_texts', 'rec_scores', 'dt_polys'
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
                    # PaddleOCR 2.x: results is [[[points, (text, conf)], ...]]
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
                logger.error(f"OCR error: {e}")

        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.debug(f"OmniParser parse: {len(detections)} elements in {latency_ms:.2f}ms")

        return detections

def get_som_labeled_image(image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """
    Apply Set-of-Mark (SoM) annotations to the image.
    Draws numbered boxes and labels for visualization.
    """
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
