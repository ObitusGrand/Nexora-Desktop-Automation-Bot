"""
NEXORA Perception Pipeline
==========================
Complete perception pipeline integrating:
- Screen capture (mss, <50ms)
- UIA tree extraction (pywinauto, <50ms)
- OmniParser vision (YOLO + PaddleOCR, <500ms)
- VLM analysis (GPT-4o/Claude, cloud or local)
- SoM annotation (numbered tags, <100ms)
- Fusion (UIA + Vision, IoU dedup)

Target: <1000ms full perception cycle.
"""

import ctypes
import logging
import sys
import time
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field

import numpy as np

from backend.perception.screen_capture import ScreenCapture, DPIAwareness
from backend.perception.uia_tree import UIATreeExtractor
from backend.perception.omniparser_engine import OmniParserEngine
from backend.perception.som_annotator import SoMAnnotator
from backend.perception.fusion import fuse_perceptions

logger = logging.getLogger(__name__)


def get_foreground_window_title() -> str:
    """Return the active foreground window title on Windows (<1ms), or empty string."""
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value.strip()
    except Exception:
        return ""


@dataclass
class PerceptionResult:
    """Result of a perception cycle."""
    image: np.ndarray  # BGR screenshot
    annotated_image: Optional[np.ndarray] = None  # SoM annotated
    uia_elements: List[Dict[str, Any]] = field(default_factory=list)
    vision_elements: List[Dict[str, Any]] = field(default_factory=list)
    fused_elements: List[Dict[str, Any]] = field(default_factory=list)
    vlm_response: Optional[str] = None
    capture_time_ms: float = 0.0
    uia_time_ms: float = 0.0
    vision_time_ms: float = 0.0
    fusion_time_ms: float = 0.0
    total_time_ms: float = 0.0
    monitor_info: Optional[Dict[str, Any]] = None
    window_title: str = ""


class PerceptionPipeline:
    """
    Complete perception pipeline for screen understanding.
    
    Orchestrates all perception components:
    1. Screen capture (mss)
    2. UIA tree extraction (pywinauto)
    3. OmniParser vision (YOLO + PaddleOCR)
    4. Fusion (UIA + Vision, IoU dedup)
    5. SoM annotation
    6. VLM analysis (optional)
    """
    
    def __init__(
        self,
        use_vision: bool = True,
        use_uia: bool = True,
        use_vlm: bool = False,
        monitor_index: int = 1,
        icon_model_path: str = "weights/icon_detect_v3/model.pt",
        ocr_lang: str = "en",
        vlm_provider: str = "gemini",
        vlm_api_key: Optional[str] = None,
        use_gpu: bool = False,
    ):
        """
        Initialize the perception pipeline.
        
        Args:
            use_vision: Enable OmniParser vision parsing
            use_uia: Enable UIA tree extraction
            use_vlm: Enable VLM analysis (requires API key)
            monitor_index: Monitor to capture (1-based)
            icon_model_path: Path to YOLO icon detection model
            ocr_lang: OCR language
            vlm_provider: VLM provider (gemini, claude, ollama)
            vlm_api_key: VLM API key
        """
        self.use_vision = use_vision
        self.use_uia = use_uia
        self.use_vlm = use_vlm
        self.monitor_index = monitor_index
        self._last_result: Optional[PerceptionResult] = None
        
        # Initialize components
        self.screen_capture = ScreenCapture()
        self.uia_extractor = UIATreeExtractor() if use_uia else None
        
        self.omniparser = None
        if use_vision:
            self.omniparser = OmniParserEngine(
                icon_model_path=icon_model_path,
                ocr_lang=ocr_lang,
                use_gpu=use_gpu,
            )
        
        self.som_annotator = SoMAnnotator()
        
        self.vlm_client = None
        if use_vlm:
            try:
                from backend.vlm_client import VLMClient, VLMProvider
                self.vlm_client = VLMClient(
                    provider=vlm_provider,
                    api_key=vlm_api_key,
                )
            except Exception as e:
                logger.warning(f"VLM client init failed: {e}")
        
        logger.info(f"PerceptionPipeline initialized: vision={use_vision}, uia={use_uia}, vlm={use_vlm}")
    
    def perceive(
        self,
        prompt: Optional[str] = None,
        region: Optional[tuple] = None,
        include_icons: bool = True,
    ) -> PerceptionResult:
        """
        Run a full perception cycle.
        
        Args:
            prompt: Optional VLM prompt for analysis
            region: Optional capture region (left, top, width, height)
            include_icons: Whether to run YOLO/TorchScript icon detection
        
        Returns:
            PerceptionResult with all perception data
        """
        start_time = time.perf_counter()
        result = PerceptionResult(image=None, window_title=get_foreground_window_title())
        
        try:
            # 1. Screen capture
            capture_start = time.perf_counter()
            capture_result = self.screen_capture.capture(
                monitor_index=self.monitor_index,
                region=region,
            )
            result.image = capture_result.image
            result.capture_time_ms = (time.perf_counter() - capture_start) * 1000
            result.monitor_info = {
                "index": capture_result.monitor.index,
                "width": capture_result.monitor.width,
                "height": capture_result.monitor.height,
                "dpi_scale": capture_result.monitor.dpi_scale,
            }
            
            # 2. UIA tree extraction
            uia_elements = []
            if self.use_uia and self.uia_extractor:
                uia_start = time.perf_counter()
                try:
                    uia_elements = self.uia_extractor.extract_foreground_window()
                    # Convert UIA elements to dict format
                    uia_elements = [
                        {
                            "source": "uia",
                            "type": elem.control_type,
                            "label": elem.name or elem.automation_id,
                            "bbox": list(elem.rect),
                            "center": list(elem.center),
                            "automation_id": elem.automation_id,
                            "is_enabled": elem.is_enabled,
                            "is_visible": elem.is_visible,
                        }
                        for elem in uia_elements
                    ]
                except Exception as e:
                    logger.warning(f"UIA extraction failed: {e}")
                result.uia_time_ms = (time.perf_counter() - uia_start) * 1000
            
            result.uia_elements = uia_elements
            
            # 3. OmniParser vision parsing
            vision_elements = []
            if self.use_vision and self.omniparser:
                vision_start = time.perf_counter()
                try:
                    vision_elements = self.omniparser.parse(result.image, include_icons=include_icons)
                except Exception as e:
                    logger.warning(f"Vision parsing failed: {e}")
                result.vision_time_ms = (time.perf_counter() - vision_start) * 1000
            
            result.vision_elements = vision_elements
            
            # 4. Fusion (UIA + Vision)
            fusion_start = time.perf_counter()
            try:
                # Convert to format expected by fuse_perceptions
                uia_for_fusion = uia_elements
                vision_for_fusion = vision_elements
                result.fused_elements = fuse_perceptions(
                    uia_for_fusion, vision_for_fusion, iou_threshold=0.7
                )
            except Exception as e:
                logger.warning(f"Fusion failed: {e}")
                # Fallback: just concatenate
                result.fused_elements = uia_elements + vision_elements
            result.fusion_time_ms = (time.perf_counter() - fusion_start) * 1000
            
            # Assign Set-of-Mark IDs onto fused elements
            for idx, elem in enumerate(result.fused_elements, start=1):
                if isinstance(elem, dict):
                    elem["som_id"] = idx

            # 5. SoM annotation
            try:
                result.annotated_image = self.som_annotator.annotate(
                    result.image,
                    result.fused_elements,
                )
            except Exception as e:
                logger.warning(f"SoM annotation failed: {e}")
                result.annotated_image = result.image
            
            # 6. VLM analysis (optional)
            if self.use_vlm and self.vlm_client and prompt:
                try:
                    image_for_vlm = result.annotated_image if result.annotated_image is not None else result.image
                    vlm_response = self.vlm_client.analyze(image_for_vlm, prompt)
                    if vlm_response.success:
                        result.vlm_response = vlm_response.text
                except Exception as e:
                    logger.warning(f"VLM analysis failed: {e}")
            
            result.total_time_ms = (time.perf_counter() - start_time) * 1000
            self._last_result = result
            
            logger.info(
                f"Perception cycle complete: {len(result.fused_elements)} elements, "
                f"{result.total_time_ms:.1f}ms total "
                f"(capture={result.capture_time_ms:.1f}, uia={result.uia_time_ms:.1f}, "
                f"vision={result.vision_time_ms:.1f}, fusion={result.fusion_time_ms:.1f})"
            )
            
        except Exception as e:
            logger.error(f"Perception cycle failed: {e}")
            result.total_time_ms = (time.perf_counter() - start_time) * 1000
            self._last_result = result
        
        return result
    
    def perceive_quick(self) -> PerceptionResult:
        """Quick perception cycle without VLM analysis."""
        return self.perceive(prompt=None)
    
    def perceive_with_vlm(self, prompt: str) -> PerceptionResult:
        """Perception cycle with VLM analysis."""
        return self.perceive(prompt=prompt)
    
    def get_element_by_id(self, element_id: int) -> Optional[Dict[str, Any]]:
        """Get a fused element by its SoM ID."""
        if self._last_result is None:
            return None
        for elem in self._last_result.fused_elements:
            if elem.get("som_id") == element_id:
                return elem
        return None
    
    def close(self):
        """Clean up resources."""
        if self.screen_capture:
            self.screen_capture.close()
        logger.info("PerceptionPipeline closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Convenience function for quick perception
def quick_perceive(
    use_vision: bool = True,
    use_uia: bool = True,
    monitor_index: int = 1,
) -> PerceptionResult:
    """Quick one-off perception cycle."""
    with PerceptionPipeline(
        use_vision=use_vision,
        use_uia=use_uia,
        monitor_index=monitor_index,
    ) as pipeline:
        return pipeline.perceive()


if __name__ == "__main__":
    print("Perception Pipeline - Quick Test")
    
    # Initialize DPI awareness
    DPIAwareness.initialize()
    
    pipeline = PerceptionPipeline(
        use_vision=True,
        use_uia=True,
        use_vlm=False,
    )
    
    result = pipeline.perceive()
    print(f"Captured: {result.image.shape}")
    print(f"Fused elements: {len(result.fused_elements)}")
    print(f"Total time: {result.total_time_ms:.1f}ms")
    
    pipeline.close()
    print("Done!")
