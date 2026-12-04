"""
NEXORA Set-of-Mark (SoM) Annotator
==================================
Draws high-contrast numbered tags on detected UI elements for visual grounding.
Target: <100ms annotation latency.
"""

import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class SoMAnnotator:
    """
    Annotates images with numbered bounding boxes for Set-of-Mark grounding.
    """

    def __init__(self, font_scale: float = 0.5, thickness: int = 1):
        self.font_scale = font_scale
        self.thickness = thickness
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def annotate(self, image: np.ndarray, elements: list[dict]) -> np.ndarray:
        """
        Draw bounding boxes and ID tags on the image.

        Args:
            image: BGR numpy array
            elements: List of fused elements (must contain 'bbox' and 'center')

        Returns:
            Annotated BGR image
        """
        annotated_img = image.copy()

        for i, elem in enumerate(elements, start=1):
            bbox = elem["bbox"]  # [x1, y1, x2, y2]
            x1, y1, x2, y2 = bbox

            # 1. Draw Bounding Box (Cyan)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (255, 255, 0), 2)

            # 2. Draw ID Tag (Emerald background, white text)
            tag = f"[{i}]"

            # Text size for background box
            (text_width, text_height), baseline = cv2.getTextSize(tag, self.font, self.font_scale, self.thickness)

            # Draw filled rectangle for text background
            cv2.rectangle(
                annotated_img,
                (x1, y1 - text_height - 5),
                (x1 + text_width, y1),
                (0, 200, 100),
                -1
            )

            # Put text
            cv2.putText(
                annotated_img,
                tag,
                (x1, y1 - 5),
                self.font,
                self.font_scale,
                (255, 255, 255),
                self.thickness,
                cv2.LINE_AA
            )

        return annotated_img
