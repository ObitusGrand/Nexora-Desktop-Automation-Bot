"""
NEXORA Screen Capture Module
============================
Ultra-fast mss capture with multi-monitor support and DPI coordinate normalization.
Target: <50ms capture-to-numpy-array latency.
"""

import ctypes
try:
    import ctypes.wintypes
except Exception:
    pass
import logging
import time
from dataclasses import dataclass
from typing import Optional

try:
    import mss
    import mss.windows
    MSS_AVAILABLE = True
except ImportError:
    mss = None
    MSS_AVAILABLE = False

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MonitorInfo:
    """Information about a monitor."""
    index: int
    left: int
    top: int
    width: int
    height: int
    dpi_scale: float
    is_primary: bool


@dataclass
class CaptureResult:
    """Result of a screen capture operation."""
    image: np.ndarray  # BGR format (OpenCV compatible)
    monitor: MonitorInfo
    capture_time_ms: float
    timestamp: float


class DPIAwareness:
    """DPI awareness context manager for Windows."""

    # DPI Awareness Constants
    PROCESS_DPI_UNAWARE = 0
    PROCESS_SYSTEM_DPI_AWARE = 1
    PROCESS_PER_MONITOR_DPI_AWARE = 2
    PROCESS_PER_MONITOR_DPI_AWARE_V2 = 3  # Windows 10 1703+

    # DPI_AWARENESS_CONTEXT values (for SetProcessDpiAwarenessContext)
    DPI_AWARENESS_CONTEXT_UNAWARE = ctypes.c_void_p(-1)
    DPI_AWARENESS_CONTEXT_SYSTEM_AWARE = ctypes.c_void_p(-2)
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE = ctypes.c_void_p(-3)
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)

    _initialized = False
    _original_context = None

    @classmethod
    def initialize(cls, per_monitor_v2: bool = True) -> bool:
        """
        Initialize DPI awareness for the process.

        Must be called BEFORE any GUI operations (mss, pyautogui, etc.).

        Args:
            per_monitor_v2: Use PER_MONITOR_DPI_AWARE_V2 (recommended for Win10 1703+)

        Returns:
            True if successful, False otherwise
        """
        if cls._initialized:
            logger.debug("DPI awareness already initialized")
            return True

        if not hasattr(ctypes, 'windll'):
            logger.warning("Not on Windows, skipping DPI awareness setup")
            return False

        try:
            shcore = ctypes.windll.shcore
            user32 = ctypes.windll.user32

            # Try SetProcessDpiAwarenessContext first (user32.dll, Win10 1703+)
            if per_monitor_v2 and hasattr(user32, 'SetProcessDpiAwarenessContext'):
                result = user32.SetProcessDpiAwarenessContext(
                    cls.DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
                )
                if result:
                    logger.info("[DPI] SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2) success")
                    cls._initialized = True
                    return True
                else:
                    logger.warning("[DPI] SetProcessDpiAwarenessContext failed, trying fallback")

            # Fallback: SetProcessDpiAwareness (Win8.1+)
            if hasattr(shcore, 'SetProcessDpiAwareness'):
                result = shcore.SetProcessDpiAwareness(cls.PROCESS_PER_MONITOR_DPI_AWARE)
                if result == 0:  # S_OK
                    logger.info("[DPI] SetProcessDpiAwareness(PER_MONITOR_DPI_AWARE) success")
                    cls._initialized = True
                    return True
                else:
                    logger.warning(f"[DPI] SetProcessDpiAwareness returned {result}")

            # Last resort: SetProcessDPIAware (Vista+)
            if hasattr(user32, 'SetProcessDPIAware'):
                user32.SetProcessDPIAware()
                logger.info("[DPI] SetProcessDPIAware() fallback success")
                cls._initialized = True
                return True

        except Exception as e:
            logger.error(f"[DPI] Failed to set DPI awareness: {e}")

        return False

    @classmethod
    def get_system_dpi(cls) -> tuple[int, int]:
        """Get system DPI (horizontal, vertical)."""
        if not hasattr(ctypes, 'windll'):
            return (96, 96)

        try:
            user32 = ctypes.windll.user32
            hdc = user32.GetDC(0)
            dpi_x = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
            dpi_y = ctypes.windll.gdi32.GetDeviceCaps(hdc, 90)  # LOGPIXELSY
            user32.ReleaseDC(0, hdc)
            return (dpi_x, dpi_y)
        except Exception:
            return (96, 96)

    @classmethod
    def get_monitor_dpi(cls, monitor_handle: int) -> tuple[int, int]:
        """Get DPI for a specific monitor."""
        if not hasattr(ctypes, 'windll'):
            return (96, 96)

        try:
            shcore = ctypes.windll.shcore
            dpi_x = ctypes.c_uint()
            dpi_y = ctypes.c_uint()
            # MDT_EFFECTIVE_DPI = 0
            result = shcore.GetDpiForMonitor(monitor_handle, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
            if result == 0:  # S_OK
                return (dpi_x.value, dpi_y.value)
        except Exception:
            pass
        return cls.get_system_dpi()


class ScreenCapture:
    """
    High-performance screen capture using mss.

    Features:
    - Multi-monitor support with DPI scaling normalization
    - Sub-50ms capture latency target
    - NumPy array output (BGR format for OpenCV)
    - Coordinate mapping between logical and physical pixels
    """

    def __init__(self, target_fps: int = 60):
        """
        Initialize screen capture.

        Args:
            target_fps: Target frames per second for capture rate limiting
        """
        self.target_fps = target_fps
        self.min_frame_interval = 1.0 / target_fps
        self._last_capture_time = 0.0

        # Initialize MSS (or fallback to screen dimensions via PIL/ctypes)
        if MSS_AVAILABLE:
            self._sct = mss.mss()
            self._monitors = self._sct.monitors  # List of monitor dicts
            self._monitor_infos = self._build_monitor_infos()
        else:
            self._sct = None
            width, height = 1920, 1080
            try:
                if hasattr(ctypes, 'windll'):
                    width = ctypes.windll.user32.GetSystemMetrics(0) or 1920
                    height = ctypes.windll.user32.GetSystemMetrics(1) or 1080
            except Exception:
                pass
            mon = {"left": 0, "top": 0, "width": width, "height": height}
            self._monitors = [mon, mon]
            self._monitor_infos = self._build_monitor_infos()

        logger.info(f"ScreenCapture initialized: {len(self._monitor_infos)} monitor(s) detected")
        for mi in self._monitor_infos:
            logger.info(f"  Monitor {mi.index}: {mi.width}x{mi.height} @ {mi.dpi_scale:.2f}x DPI "
                        f"({'Primary' if mi.is_primary else 'Secondary'})")

    def _build_monitor_infos(self) -> list[MonitorInfo]:
        """Build MonitorInfo objects from mss monitor data."""
        infos = []
        system_dpi_x, system_dpi_y = DPIAwareness.get_system_dpi()

        # mss.monitors[0] is the "all monitors combined" virtual monitor
        # mss.monitors[1:] are physical monitors
        for i, mon in enumerate(self._monitors[1:], start=1):
            # Get monitor handle for DPI query
            monitor_handle = self._get_monitor_handle(mon)
            dpi_x, dpi_y = DPIAwareness.get_monitor_dpi(monitor_handle)

            dpi_scale = dpi_x / 96.0  # 96 DPI = 100% scaling

            info = MonitorInfo(
                index=i,
                left=mon["left"],
                top=mon["top"],
                width=mon["width"],
                height=mon["height"],
                dpi_scale=dpi_scale,
                is_primary=(i == 1),  # mss typically lists primary first
            )
            infos.append(info)

        return infos

    def _get_monitor_handle(self, monitor_dict: dict) -> int:
        """Get Windows monitor handle (HMONITOR) from mss monitor dict."""
        if not hasattr(ctypes, 'windll'):
            return 0

        try:
            user32 = ctypes.windll.user32
            # MonitorFromRect to get handle from monitor coordinates
            rect = ctypes.wintypes.RECT(
                monitor_dict["left"],
                monitor_dict["top"],
                monitor_dict["left"] + monitor_dict["width"],
                monitor_dict["top"] + monitor_dict["height"]
            )
            # MONITOR_DEFAULTTONEAREST = 0x00000002
            handle = user32.MonitorFromRect(ctypes.byref(rect), 2)
            return handle
        except Exception:
            return 0

    def get_monitor_info(self, monitor_index: int = 1) -> Optional[MonitorInfo]:
        """Get monitor info by index (1-based)."""
        for mi in self._monitor_infos:
            if mi.index == monitor_index:
                return mi
        return None

    def get_primary_monitor(self) -> MonitorInfo:
        """Get primary monitor info."""
        for mi in self._monitor_infos:
            if mi.is_primary:
                return mi
        return self._monitor_infos[0] if self._monitor_infos else None

    def logical_to_physical(self, x: int, y: int, monitor_index: int = 1) -> tuple[int, int]:
        """
        Convert logical (DPI-scaled) coordinates to physical pixel coordinates.

        Args:
            x, y: Logical coordinates
            monitor_index: Target monitor (1-based)

        Returns:
            Physical pixel coordinates (x, y)
        """
        mi = self.get_monitor_info(monitor_index)
        if mi is None:
            mi = self.get_primary_monitor()

        # Logical coordinates are already DPI-scaled by the OS
        # Physical pixels = logical * DPI scale
        phys_x = int(x * mi.dpi_scale)
        phys_y = int(y * mi.dpi_scale)
        return (phys_x, phys_y)

    def physical_to_logical(self, x: int, y: int, monitor_index: int = 1) -> tuple[int, int]:
        """
        Convert physical pixel coordinates to logical (DPI-scaled) coordinates.

        Args:
            x, y: Physical pixel coordinates
            monitor_index: Target monitor (1-based)

        Returns:
            Logical coordinates (x, y)
        """
        mi = self.get_monitor_info(monitor_index)
        if mi is None:
            mi = self.get_primary_monitor()

        log_x = int(x / mi.dpi_scale)
        log_y = int(y / mi.dpi_scale)
        return (log_x, log_y)

    def capture(self, monitor_index: int = 1, region: Optional[tuple[int, int, int, int]] = None) -> CaptureResult:
        """
        Capture a screenshot.

        Args:
            monitor_index: Monitor to capture (1-based, 0 = all monitors)
            region: Optional (left, top, width, height) in LOGICAL coordinates relative to monitor

        Returns:
            CaptureResult with BGR numpy array and metadata
        """
        # Rate limiting
        now = time.time()
        elapsed = now - self._last_capture_time
        if elapsed < self.min_frame_interval:
            time.sleep(self.min_frame_interval - elapsed)

        capture_start = time.perf_counter()

        try:
            if monitor_index == 0:
                # Capture all monitors (virtual screen)
                monitor = self._monitors[0]
            else:
                if monitor_index >= len(self._monitors):
                    raise ValueError(f"Monitor index {monitor_index} out of range (max {len(self._monitors)-1})")
                monitor = self._monitors[monitor_index]

            # Apply region if specified (convert logical to physical for mss)
            if region is not None:
                left, top, width, height = region
                mi = self.get_monitor_info(monitor_index) or self.get_primary_monitor()

                # mss expects physical coordinates
                phys_left, phys_top = self.logical_to_physical(left, top, monitor_index)
                phys_right, phys_bottom = self.logical_to_physical(left + width, top + height, monitor_index)

                capture_region = {
                    "left": monitor["left"] + phys_left,
                    "top": monitor["top"] + phys_top,
                    "width": phys_right - phys_left,
                    "height": phys_bottom - phys_top,
                }
            else:
                capture_region = monitor

            # Capture using mss (or PIL.ImageGrab fallback)
            if self._sct is not None:
                screenshot = self._sct.grab(capture_region)
                img = np.array(screenshot)
                img_bgr = img[:, :, :3]  # Drop alpha channel
            else:
                from PIL import ImageGrab
                bbox = (
                    capture_region["left"],
                    capture_region["top"],
                    capture_region["left"] + capture_region["width"],
                    capture_region["top"] + capture_region["height"],
                )
                pil_img = ImageGrab.grab(bbox=bbox)
                img_rgb = np.array(pil_img)
                img_bgr = img_rgb[:, :, ::-1].copy()

            capture_time_ms = (time.perf_counter() - capture_start) * 1000
            self._last_capture_time = time.time()

            mi = self.get_monitor_info(monitor_index) or self.get_primary_monitor()

            return CaptureResult(
                image=img_bgr,
                monitor=mi,
                capture_time_ms=capture_time_ms,
                timestamp=self._last_capture_time,
            )

        except Exception as e:
            logger.error(f"Capture failed: {e}")
            raise

    def capture_async(self, monitor_index: int = 1, region: Optional[tuple[int, int, int, int]] = None):
        """
        Capture screenshot asynchronously (runs in thread pool).

        Returns:
            Awaitable that resolves to CaptureResult
        """
        import asyncio
        loop = asyncio.get_event_loop()
        return loop.run_in_executor(None, self.capture, monitor_index, region)

    def close(self):
        """Clean up resources."""
        if self._sct:
            self._sct.close()
            self._sct = None
            logger.debug("ScreenCapture closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Convenience function for quick captures
def quick_capture(monitor_index: int = 1) -> np.ndarray:
    """
    Quick one-off screenshot capture.

    Args:
        monitor_index: Monitor to capture (1-based)

    Returns:
        BGR numpy array
    """
    with ScreenCapture() as cap:
        result = cap.capture(monitor_index)
        return result.image


if __name__ == "__main__":
    # Quick test
    import sys

    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)

    # Initialize DPI awareness FIRST
    DPIAwareness.initialize()

    print("Testing ScreenCapture...")
    with ScreenCapture() as cap:
        # Test primary monitor capture
        result = cap.capture(1)
        print(f"Captured: {result.image.shape} in {result.capture_time_ms:.2f}ms")
        print(f"Monitor: {result.monitor.width}x{result.monitor.height} @ {result.monitor.dpi_scale:.2f}x")

        # Test coordinate conversion
        log_x, log_y = 100, 100
        phys_x, phys_y = cap.logical_to_physical(log_x, log_y)
        back_x, back_y = cap.physical_to_logical(phys_x, phys_y)
        print(f"Logical ({log_x},{log_y}) -> Physical ({phys_x},{phys_y}) -> Logical ({back_x},{back_y})")

    print("Test complete!")