"""
NEXORA Set-of-Mark (SoM) Annotator
==================================
Draws high-contrast numbered tags on detected UI elements for visual grounding.
Target: <100ms annotation latency.
"""

import logging
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    CV2_AVAILABLE = False

logger = logging.getLogger(__name__)


class SoMAnnotator:
    """
    Annotates images with numbered bounding boxes for Set-of-Mark grounding.
    """

    def __init__(self, font_scale: float = 0.5, thickness: int = 1):
        self.font_scale = font_scale
        self.thickness = thickness
        self.font = cv2.FONT_HERSHEY_SIMPLEX if CV2_AVAILABLE else None

    def annotate(self, image: np.ndarray, elements: list[dict]) -> np.ndarray:
        """
        Draw bounding boxes and ID tags on the image.

        Args:
            image: BGR numpy array
            elements: List of fused elements (must contain 'bbox' and 'center')

        Returns:
            Annotated BGR image
        """
        if not CV2_AVAILABLE:
            from PIL import Image, ImageDraw
            pil_img = Image.fromarray(image.astype(np.uint8))
            draw = ImageDraw.Draw(pil_img)
            for i, elem in enumerate(elements, start=1):
                x1, y1, x2, y2 = [int(v) for v in elem["bbox"]]
                draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 0), width=2)
                tag = f"[{i}]"
                tag_h = 14
                tag_w = len(tag) * 7 + 4
                tag_top = y1 - tag_h if y1 >= tag_h else y1
                tag_bottom = y1 if y1 >= tag_h else y1 + tag_h
                draw.rectangle([x1, tag_top, x1 + tag_w, tag_bottom], fill=(0, 200, 100))
                draw.text((x1 + 2, tag_top + 1), tag, fill=(255, 255, 255))
            return np.array(pil_img)

        annotated_img = image.copy()
        img_h, img_w = annotated_img.shape[:2]

        for i, elem in enumerate(elements, start=1):
            bbox = elem["bbox"]  # [x1, y1, x2, y2]
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # 1. Draw Bounding Box (Cyan)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (255, 255, 0), 2)

            # 2. Draw ID Tag (Emerald background, white text), clamped inside image bounds
            tag = f"[{i}]"
            (text_width, text_height), _ = cv2.getTextSize(tag, self.font, self.font_scale, self.thickness)

            if y1 - text_height - 5 >= 0:
                tag_top, tag_bottom = y1 - text_height - 5, y1
            else:
                tag_top, tag_bottom = y1, min(img_h, y1 + text_height + 5)

            tag_left = max(0, min(x1, img_w - text_width))
            cv2.rectangle(
                annotated_img,
                (tag_left, tag_top),
                (min(img_w, tag_left + text_width), tag_bottom),
                (0, 200, 100),
                -1
            )

            cv2.putText(
                annotated_img,
                tag,
                (tag_left, tag_bottom - 4),
                self.font,
                self.font_scale,
                (255, 255, 255),
                self.thickness,
                cv2.LINE_AA
            )

        return annotated_img
