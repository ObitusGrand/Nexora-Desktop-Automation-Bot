"""
NEXORA OmniParser v2 Vision Engine
==================================
YOLO-based icon detection + PaddleOCR text extraction.
Target: <500ms full screen parse + SoM annotation.

This module handles the visual perception part of the hybrid screen parser.
It detects icons and text that might not be present in the accessibility tree.

Icon detection backends:
- ``torchscript_v3``: Microsoft OmniParser ``icon_detect_v3`` weights
  (``weights/icon_detect_v3/model.pt``) — a self-contained TorchScript
  YOLOv9-E interactable-region detector (MIT licensed). Inference needs
  only ``torch``/``torchvision``; no Ultralytics at runtime.
- ``ultralytics``: classic OmniParser ``icon_detect`` checkpoint
  (YOLOv8, AGPL-3.0) loaded via ``ultralytics.YOLO``.

The backend is auto-detected from the model path (``icon_detect_v3`` in
the path selects TorchScript) and can be forced via ``icon_model_backend``.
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

# icon_detect_v3 (TorchScript YOLOv9-E) inference constants, per the
# upstream microsoft/OmniParser-v2.0 model card.
V3_IMGSZ = 1280
V3_STRIDES = (8, 16, 32)
V3_CONF_THRESHOLD = 0.05
V3_IOU_THRESHOLD = 0.45
V3_LETTERBOX_FILL = (114, 114, 114)

# Default icon model: MIT-licensed icon_detect_v3 TorchScript weights.
DEFAULT_ICON_MODEL_PATH = "weights/icon_detect_v3/model.pt"

class OmniParserEngine:
    """
    Hybrid Vision Engine using YOLO for icons and PaddleOCR for text.
    """

    def __init__(
        self,
        icon_model_path: str = DEFAULT_ICON_MODEL_PATH,
        ocr_model_path: Optional[str] = None,
        ocr_lang: str = "en",
        use_gpu: bool = False,
        icon_model_backend: Optional[str] = None,
        icon_conf_threshold: float = V3_CONF_THRESHOLD,
        icon_iou_threshold: float = V3_IOU_THRESHOLD,
    ):
        self.icon_model_path = Path(icon_model_path)
        self.ocr_model_path = Path(ocr_model_path) if ocr_model_path else None
        self.ocr_lang = ocr_lang
        self.use_gpu = use_gpu
        # 'torchscript_v3' (icon_detect_v3) or 'ultralytics' (icon_detect);
        # auto-detected from the path when not given explicitly.
        self._icon_backend = icon_model_backend or self._detect_icon_backend(self.icon_model_path)
        self.icon_conf_threshold = icon_conf_threshold
        self.icon_iou_threshold = icon_iou_threshold

        self.icon_model = None
        self._icon_device = "cpu"
        self._v3_grid_cache: Dict[tuple, Any] = {}
        self.ocr_engine = None
        self._ocr_backend = None  # 'paddle' | 'easyocr' | 'pytesseract'
        self._icons_initialized = False
        self._ocr_initialized = False
        self._initialized = False

    @staticmethod
    def _detect_icon_backend(model_path: Path) -> str:
        """Pick the icon-detection backend from the weights path."""
        normalized = str(model_path).replace("\\", "/").lower()
        if "icon_detect_v3" in normalized:
            return "torchscript_v3"
        return "ultralytics"

    def _lazy_init(self, load_icons: bool = True, load_ocr: bool = True):
        """Initialize models only when needed to save memory/startup time."""
        if self._initialized:
            return

        global _YOLO, _PaddleOCR

        # Initialize icon detection model
        if load_icons and not self._icons_initialized:
            if self.icon_model_path.exists():
                try:
                    if self._icon_backend == "torchscript_v3":
                        self.icon_model = self._load_torchscript_v3_model()
                    else:
                        self.icon_model = self._load_ultralytics_model()
                    logger.info(
                        f"Loaded icon detection model: {self.icon_model_path} "
                        f"(backend={self._icon_backend})"
                    )
                except Exception as e:
                    logger.error(f"Failed to load YOLO model: {e}")
                    # A TorchScript checkpoint renamed to a generic .pt name
                    # cannot be loaded by Ultralytics (and vice versa) — retry
                    # once with the other backend before giving up.
                    try:
                        if self._icon_backend == "torchscript_v3":
                            self._icon_backend = "ultralytics"
                            self.icon_model = self._load_ultralytics_model()
                        else:
                            self._icon_backend = "torchscript_v3"
                            self.icon_model = self._load_torchscript_v3_model()
                        logger.info(
                            f"Loaded icon detection model via fallback backend "
                            f"'{self._icon_backend}': {self.icon_model_path}"
                        )
                    except Exception as fallback_e:
                        logger.error(f"Icon model fallback load also failed: {fallback_e}")
                        self.icon_model = None
            else:
                logger.warning(f"Icon model not found at {self.icon_model_path}. Icon detection will be skipped.")
            self._icons_initialized = True

        # Initialize OCR engine: PaddleOCR -> EasyOCR fallback -> pytesseract fallback
        if load_ocr and not self._ocr_initialized:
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
            self._ocr_initialized = True

        self._initialized = self._icons_initialized and self._ocr_initialized

    def _load_ultralytics_model(self):
        """Load a classic Ultralytics YOLO checkpoint (icon_detect, YOLOv8)."""
        global _YOLO
        if _YOLO is None:
            from ultralytics import YOLO
            _YOLO = YOLO

        model = _YOLO(str(self.icon_model_path))
        if self.use_gpu:
            model.to("cuda")
            self._icon_device = "cuda"
        return model

    def _load_torchscript_v3_model(self):
        """Load the icon_detect_v3 TorchScript module (YOLOv9-E, MIT).

        The weights are a self-contained TorchScript archive: inference
        needs only torch/torchvision, no ultralytics.
        """
        import warnings

        import torch

        if self.use_gpu and torch.cuda.is_available():
            self._icon_device = "cuda"
        else:
            self._icon_device = "cpu"

        # icon_detect_v3 ships as a TorchScript archive, so torch.jit.load
        # is required despite its deprecation warning in newer torch.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*torch\\.jit\\.load is deprecated.*", category=FutureWarning
            )
            model = torch.jit.load(
                str(self.icon_model_path), map_location=self._icon_device
            ).eval()
        if self._icon_device == "cuda":
            model.to("cuda")
        return model

    def _v3_grid_centers(self, grid: int, device) -> Any:
        """Cached (cx, cy) cell-center coordinate grids for a decode scale."""
        import torch

        key = (grid, str(device))
        cached = self._v3_grid_cache.get(key)
        if cached is None:
            gy, gx = torch.meshgrid(
                torch.arange(grid, dtype=torch.float32, device=device),
                torch.arange(grid, dtype=torch.float32, device=device),
                indexing="ij",
            )
            cached = (gx + 0.5, gy + 0.5)
            self._v3_grid_cache[key] = cached
        return cached

    def _detect_icons_torchscript_v3(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Run icon_detect_v3 on a BGR frame and return icon detections.

        Follows the upstream microsoft/OmniParser-v2.0 inference recipe:
        letterbox (top-left anchored, 114 grey fill) to 1280x1280, decode
        the raw per-stride heads (sigmoid class logits; left/top/right/
        bottom distances in grid units), NMS, then map boxes back to
        original image coordinates by dividing by the letterbox scale.
        """
        import torch
        from PIL import Image
        from torchvision.ops import nms

        if image.ndim == 2:
            rgb = np.stack([image] * 3, axis=-1)
        else:
            rgb = np.ascontiguousarray(image[:, :, :3][:, :, ::-1])  # BGR(A) -> RGB

        height, width = rgb.shape[:2]
        pil_image = Image.fromarray(rgb)
        scale = min(V3_IMGSZ / width, V3_IMGSZ / height)
        resized = pil_image.resize(
            (round(width * scale), round(height * scale)), Image.BILINEAR
        )
        canvas = Image.new("RGB", (V3_IMGSZ, V3_IMGSZ), V3_LETTERBOX_FILL)
        canvas.paste(resized, (0, 0))
        x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float()[None] / 255.0
        x = x.to(self._icon_device)

        with torch.no_grad():
            outputs = self.icon_model(x)  # (cls_logits, box_ltrb) per stride

        boxes, scores = [], []
        for i, stride in enumerate(V3_STRIDES):
            cls = outputs[2 * i].sigmoid()[0, 0]
            ltrb = outputs[2 * i + 1][0]
            grid = cls.shape[-1]
            cx, cy = self._v3_grid_centers(grid, cls.device)
            left, top, right, bottom = ltrb
            boxes.append(
                torch.stack(
                    [(cx - left) * stride, (cy - top) * stride,
                     (cx + right) * stride, (cy + bottom) * stride], dim=-1
                ).reshape(-1, 4)
            )
            scores.append(cls.reshape(-1))

        boxes, scores = torch.cat(boxes), torch.cat(scores)
        keep = scores > self.icon_conf_threshold
        boxes, scores = boxes[keep], scores[keep]
        if boxes.numel() == 0:
            return []

        keep = nms(boxes, scores, self.icon_iou_threshold)
        boxes, scores = boxes[keep].cpu(), scores[keep].cpu()

        # Map letterboxed-canvas boxes back to original image coordinates.
        boxes = boxes / scale
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height)

        return [
            {
                "type": "icon",
                "label": "icon",  # icon_detect_v3 is single-class (interactable region)
                "bbox": [int(v) for v in box],
                "conf": float(conf),
                "source": "vision_icon",
            }
            for box, conf in zip(boxes.tolist(), scores.tolist())
        ]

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

    def parse(self, image: np.ndarray, include_icons: bool = True) -> List[Dict[str, Any]]:
        """
        Parse the image using vision models.

        Args:
            image: BGR numpy array (OpenCV format)
            include_icons: Whether to run YOLO/TorchScript icon detection

        Returns:
            List of detected elements with bboxes and labels.
        """
        self._lazy_init(load_icons=include_icons, load_ocr=True)

        start_time = time.perf_counter()
        detections = []

        # 1. Icon Detection
        if include_icons and self.icon_model:
            try:
                if self._icon_backend == "torchscript_v3":
                    detections.extend(self._detect_icons_torchscript_v3(image))
                else:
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
