"""
NEXORA Perception Pipeline
==========================
Multimodal perception for desktop automation.

Modules:
- screen_capture: Ultra-fast mss capture with DPI normalization
- uia_tree: Windows UI Automation tree extraction
- omniparser_engine: YOLO icon detection + PaddleOCR text
- fusion: UIA + Vision fusion with IoU dedup
- som_annotator: Set-of-Mark numbered annotation
- perception_pipeline: Complete perception orchestration
"""

from backend.perception.screen_capture import ScreenCapture, DPIAwareness
from backend.perception.uia_tree import UIATreeExtractor
from backend.perception.omniparser_engine import OmniParserEngine
from backend.perception.fusion import fuse_perceptions, calculate_iou
from backend.perception.som_annotator import SoMAnnotator
from backend.perception.perception_pipeline import PerceptionPipeline, PerceptionResult

__all__ = [
    "ScreenCapture",
    "DPIAwareness",
    "UIATreeExtractor",
    "OmniParserEngine",
    "SoMAnnotator",
    "PerceptionPipeline",
    "PerceptionResult",
    "fuse_perceptions",
    "calculate_iou",
]