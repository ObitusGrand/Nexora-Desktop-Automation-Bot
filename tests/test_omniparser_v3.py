"""
OmniParser icon_detect_v3 (TorchScript YOLOv9-E) backend tests.

Verifies backend auto-detection from the weights path and the v3
letterbox/decode/NMS coordinate mapping using a fake TorchScript model
that returns synthetic per-stride heads — no real weights required.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.perception.omniparser_engine import (
    V3_STRIDES,
    OmniParserEngine,
)


class FakeV3Model:
    """Stand-in for the TorchScript icon_detect_v3 module.

    Returns (cls_logits, box_ltrb) per stride. One hot cell is placed on
    the stride-8 head at (row=20, col=30) with 2-grid-unit margins on
    every side, unless ``hot`` is False (all confidences below threshold).
    """

    def __init__(self, hot: bool = True):
        self.hot = hot
        self.seen_shape = None

    def __call__(self, x):
        import torch

        self.seen_shape = tuple(x.shape)
        outputs = []
        for i, stride in enumerate(V3_STRIDES):
            grid = 1280 // stride
            cls = torch.full((1, 1, grid, grid), -10.0)
            ltrb = torch.zeros((1, 4, grid, grid))
            if self.hot and i == 0:
                cls[0, 0, 20, 30] = 10.0  # sigmoid ~= 1.0
                ltrb[0, :, 20, 30] = 2.0  # left=top=right=bottom=2 grid units
            outputs.extend([cls, ltrb])
        return tuple(outputs)


def _engine_with_fake(hot: bool) -> OmniParserEngine:
    engine = OmniParserEngine(icon_model_path="weights/icon_detect_v3/model.pt")
    engine.icon_model = FakeV3Model(hot=hot)
    engine._icon_device = "cpu"
    return engine


def test_backend_autodetection():
    assert (
        OmniParserEngine._detect_icon_backend(Path("weights/icon_detect_v3/model.pt"))
        == "torchscript_v3"
    )
    assert (
        OmniParserEngine._detect_icon_backend(Path("weights/icon_detect.pt"))
        == "ultralytics"
    )
    # Windows-style separators must not break detection.
    assert (
        OmniParserEngine._detect_icon_backend(Path("weights\\icon_detect_v3\\model.pt"))
        == "torchscript_v3"
    )


def test_default_icon_model_is_v3():
    engine = OmniParserEngine()
    assert engine._icon_backend == "torchscript_v3"
    assert str(engine.icon_model_path).replace("\\", "/").endswith(
        "weights/icon_detect_v3/model.pt"
    )


def test_v3_decode_maps_box_back_to_original_coordinates():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    engine = _engine_with_fake(hot=True)

    # 640x480 BGR frame -> letterbox scale = min(1280/640, 1280/480) = 2.0.
    # Cell (row=20, col=30), stride 8, margins 2 grid units:
    # canvas box = [(30.5-2)*8, (20.5-2)*8, (30.5+2)*8, (20.5+2)*8]
    #           = [228, 148, 260, 180] -> /2.0 = [114, 74, 130, 90].
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = engine._detect_icons_torchscript_v3(image)

    assert engine.icon_model.seen_shape == (1, 3, 1280, 1280)
    assert len(detections) == 1
    det = detections[0]
    assert det["type"] == "icon"
    assert det["source"] == "vision_icon"
    assert det["bbox"] == [114, 74, 130, 90]
    assert det["conf"] == pytest.approx(1.0, abs=1e-3)


def test_parse_uses_torchscript_v3_backend():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    engine = _engine_with_fake(hot=True)
    engine._initialized = True  # skip OCR/model lazy init; fake model is set
    engine.ocr_engine = None
    engine._ocr_backend = None

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = engine.parse(image)

    icons = [d for d in detections if d["type"] == "icon"]
    assert len(icons) == 1
    assert icons[0]["bbox"] == [114, 74, 130, 90]


def test_v3_below_threshold_returns_no_detections():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    engine = _engine_with_fake(hot=False)

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    assert engine._detect_icons_torchscript_v3(image) == []
