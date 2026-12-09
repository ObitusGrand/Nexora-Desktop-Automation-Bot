"""
NEXORA Perception Fusion
========================
Fuses pywinauto Accessibility Tree with OmniParser Vision Detections
using IoU deduplication.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


def calculate_iou(box1: list[int], box2: list[int]) -> float:
    """Calculate Intersection over Union (IoU) of two boxes."""
    # box: [x1, y1, x2, y2]
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def _get_rect(uia) -> list:
    """Extract rect as [x1, y1, x2, y2] from UIA element (object or dict)."""
    if isinstance(uia, dict):
        # Dict format
        if "bbox" in uia:
            return list(uia["bbox"])
        if "rect" in uia:
            r = uia["rect"]
            if isinstance(r, (list, tuple)):
                return list(r)
            return [r[0], r[1], r[2], r[3]] if len(r) >= 4 else [0, 0, 0, 0]
        if "bounding_box" in uia:
            bb = uia["bounding_box"]
            return [bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3]]
        return [0, 0, 0, 0]
    else:
        # Object with .rect attribute
        try:
            r = uia.rect
            if isinstance(r, (list, tuple)):
                return list(r)
            return [r.left, r.top, r.right, r.bottom]
        except Exception:
            return [0, 0, 0, 0]


def _get_center(uia) -> tuple:
    """Extract center from UIA element (object or dict)."""
    if isinstance(uia, dict):
        if "center" in uia:
            c = uia["center"]
            return (c[0], c[1]) if isinstance(c, (list, tuple)) else c
        bbox = _get_rect(uia)
        return ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
    else:
        try:
            return uia.center
        except Exception:
            bbox = _get_rect(uia)
            return ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)


def _get_type(uia) -> str:
    """Extract type from UIA element (object or dict)."""
    if isinstance(uia, dict):
        return uia.get("type", uia.get("control_type", "Unknown"))
    try:
        return uia.control_type
    except Exception:
        return "Unknown"


def _get_label(uia) -> str:
    """Extract label from UIA element (object or dict)."""
    if isinstance(uia, dict):
        return uia.get("label", uia.get("name", uia.get("automation_id", "")))
    try:
        return uia.name or uia.automation_id or ""
    except Exception:
        return ""


def fuse_perceptions(uia_elements: list, vision_elements: list, iou_threshold: float = 0.7) -> list:
    """
    Fuse Accessibility Tree elements with Vision detections.

    Strategy:
    1. Prefer UIA elements for precision (they have reliable metadata).
    2. Add Vision elements if they do NOT overlap with any UIA element (IoU < threshold).

    Supports both UIAElement objects and dicts.
    """
    fused = []

    # 1. Start with all UIA elements
    for uia in uia_elements:
        uia_box = _get_rect(uia)
        fused.append({
            "source": "uia",
            "type": _get_type(uia),
            "label": _get_label(uia),
            "bbox": [int(v) for v in uia_box],
            "center": [int(v) for v in _get_center(uia)],
        })

    # 2. Add non-overlapping vision elements
    for vis in vision_elements:
        vis_box = vis["bbox"] if isinstance(vis, dict) else vis.bbox

        is_covered = False
        for uia in uia_elements:
            uia_box = _get_rect(uia)
            if calculate_iou(vis_box, uia_box) > iou_threshold:
                is_covered = True
                break

        if not is_covered:
            fused.append({
                "source": "vision",
                "type": vis.get("type", "Unknown") if isinstance(vis, dict) else vis.type,
                "label": vis.get("label", "") if isinstance(vis, dict) else vis.label,
                "bbox": vis_box,
                "center": [(vis_box[0] + vis_box[2]) // 2, (vis_box[1] + vis_box[3]) // 2],
            })

    logger.info(f"Fusion complete: {len(fused)} elements ({len(uia_elements)} UIA + {len(fused)-len(uia_elements)} Vision)")
    return fused
