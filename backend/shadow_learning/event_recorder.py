"""
NEXORA Shadow Learning Event Recorder (Subphase 4.1)
====================================================
Low-overhead pynput mouse/keyboard hook capturing event-driven snapshots:
- Triggers on mouse-down clicks and Enter/Tab keystrokes
- Buffers printable typing preceding Enter/Tab for parameter abstraction
- Captures timestamp, active window title, process name, UIA node metadata,
  and a lightweight 300x300 pixel crop centered on the cursor
"""

import ctypes
import inspect
import logging
import secrets
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from pynput import keyboard as pynput_keyboard
    from pynput import mouse as pynput_mouse
    PYNPUT_AVAILABLE = True
except ImportError:
    pynput_keyboard = None
    pynput_mouse = None
    PYNPUT_AVAILABLE = False

try:
    import pygetwindow as gw
    PYGETWINDOW_AVAILABLE = True
except ImportError:
    gw = None
    PYGETWINDOW_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None
    PSUTIL_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class RecordedEvent:
    """Single captured user interaction event in Shadow Mode."""
    event_id: str
    timestamp: float
    action_type: str  # "click" | "type" | "key_enter" | "key_tab"
    process_name: str
    window_title: str
    element_role: str
    element_label: str
    automation_id: str = ""
    cursor_pos: Tuple[int, int] = (0, 0)
    value: Optional[str] = None
    crop_path: Optional[str] = None
    crop_shape: Optional[Tuple[int, int, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["cursor_pos"] = list(self.cursor_pos)
        if self.crop_shape is not None:
            data["crop_shape"] = list(self.crop_shape)
        return data


class EventRecorder:
    """
    Event-driven demonstration recorder (300x300 cursor crops + UIA metadata).
    """

    CROP_SIZE = 300

    def __init__(
        self,
        recordings_dir: Optional[str] = None,
        crop_size: int = 300,
        save_crops: bool = True,
        on_event: Optional[Callable[[RecordedEvent], Any]] = None,
        screen_capture: Any = None,
        uia_extractor: Any = None,
    ):
        self.recordings_dir = Path(recordings_dir or "./data/recordings")
        self.crop_size = crop_size
        self.save_crops = save_crops
        self.on_event = on_event
        self._screen_capture = screen_capture
        self._uia_extractor = uia_extractor

        self._running = False
        self._session_id: str = f"sess_{secrets.token_hex(4)}"
        self._events: List[RecordedEvent] = []
        self._typed_buffer: List[str] = []
        self._last_cursor: Tuple[int, int] = (0, 0)
        self._lock = threading.Lock()
        self._mouse_listener: Optional[Any] = None
        self._keyboard_listener: Optional[Any] = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def session_id(self) -> str:
        return self._session_id

    def start(self, session_id: Optional[str] = None) -> bool:
        """Start background pynput mouse & keyboard listeners."""
        if self._running:
            return True
        if session_id:
            self._session_id = session_id

        if self.save_crops:
            (self.recordings_dir / self._session_id).mkdir(parents=True, exist_ok=True)

        if not PYNPUT_AVAILABLE:
            self._running = True
            logger.warning("pynput unavailable; EventRecorder started in synthetic-only mode")
            return False

        self._mouse_listener = pynput_mouse.Listener(on_click=self._handle_mouse_click)
        self._keyboard_listener = pynput_keyboard.Listener(on_press=self._handle_key_press)
        self._mouse_listener.start()
        self._keyboard_listener.start()
        self._running = True
        logger.info(f"EventRecorder started (session={self._session_id})")
        return True

    def stop(self) -> None:
        """Stop pynput listeners cleanly."""
        self._running = False
        for listener in (self._mouse_listener, self._keyboard_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        self._mouse_listener = None
        self._keyboard_listener = None
        self._typed_buffer.clear()
        logger.info("EventRecorder stopped")

    def _get_active_window_metadata(self) -> Tuple[str, str]:
        """Return (process_name, window_title) for the foreground window."""
        title = ""
        process_name = "unknown"

        if sys.platform == "win32" and hasattr(ctypes, "windll"):
            try:
                user32 = ctypes.windll.user32
                hwnd = user32.GetForegroundWindow()
                if hwnd:
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length > 0:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        user32.GetWindowTextW(hwnd, buf, length + 1)
                        title = buf.value

                    pid = ctypes.c_ulong()
                    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                    if pid.value and PSUTIL_AVAILABLE:
                        process_name = psutil.Process(pid.value).name()
            except Exception:
                pass

        if not title and PYGETWINDOW_AVAILABLE:
            try:
                win = gw.getActiveWindow()
                if win and getattr(win, "title", None):
                    title = str(win.title)
            except Exception:
                pass

        return process_name, title

    def _get_uia_metadata_at(self, x: int, y: int) -> Tuple[str, str, str]:
        """Return (element_role, element_label, automation_id) near (x, y)."""
        if self._uia_extractor is None:
            try:
                from backend.perception.uia_tree import UIATreeExtractor
                self._uia_extractor = UIATreeExtractor()
            except Exception:
                return ("Unknown", "", "")

        try:
            elements = self._uia_extractor.extract_foreground_window(max_depth=6)
            best = None
            best_area = float("inf")
            for el in elements:
                l, t, r, b = el.rect
                if l <= x <= r and t <= y <= b:
                    area = max(1, (r - l) * (b - t))
                    if area < best_area:
                        best_area = area
                        best = el
            if best is not None:
                return (best.control_type or "Unknown", best.name or "", best.automation_id or "")
        except Exception:
            pass
        return ("Unknown", "", "")

    def capture_cursor_crop(
        self,
        x: int,
        y: int,
        event_id: str,
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """
        Capture a lightweight 300x300 pixel crop centered on (x, y).
        """
        half = self.crop_size // 2
        left = max(0, int(x) - half)
        top = max(0, int(y) - half)
        region = (left, top, self.crop_size, self.crop_size)

        crop_img: Optional[np.ndarray] = None
        if self._screen_capture is not None:
            try:
                res = self._screen_capture.capture(monitor_index=1, region=region)
                crop_img = res.image
            except Exception:
                crop_img = None
        else:
            try:
                from backend.perception.screen_capture import ScreenCapture
                with ScreenCapture() as cap:
                    res = cap.capture(monitor_index=1, region=region)
                    crop_img = res.image
            except Exception:
                crop_img = None

        crop_path: Optional[str] = None
        if crop_img is not None and self.save_crops:
            session_dir = self.recordings_dir / self._session_id
            session_dir.mkdir(parents=True, exist_ok=True)
            out_file = session_dir / f"{event_id}.jpg"
            try:
                from PIL import Image
                rgb = crop_img[:, :, ::-1] if crop_img.ndim == 3 and crop_img.shape[2] >= 3 else crop_img
                Image.fromarray(rgb.astype(np.uint8)).save(out_file, format="JPEG", quality=85)
                crop_path = str(out_file)
            except Exception:
                crop_path = None

        return crop_img, crop_path

    def _emit_event(self, event: RecordedEvent) -> None:
        with self._lock:
            self._events.append(event)
        if self.on_event is not None:
            try:
                res = self.on_event(event)
                if inspect.isawaitable(res):
                    pass
            except Exception as e:
                logger.debug(f"EventRecorder callback failed: {e}")

    def _handle_mouse_click(self, x: int, y: int, button: Any, pressed: bool) -> None:
        if not pressed or not self._running:
            return
        self._last_cursor = (int(x), int(y))
        # Flush buffered typing before recording a click if text was accumulated
        if self._typed_buffer:
            self._flush_typed_event()
        self._record_os_event("click", int(x), int(y), value=str(button))

    def _handle_key_press(self, key: Any) -> None:
        if not self._running:
            return
        key_name = getattr(key, "name", None)
        char = getattr(key, "char", None)

        if key_name in ("enter", "tab"):
            if self._typed_buffer:
                self._flush_typed_event()
            action_type = "key_enter" if key_name == "enter" else "key_tab"
            x, y = self._last_cursor
            self._record_os_event(action_type, x, y, value=key_name)
        elif key_name == "backspace":
            if self._typed_buffer:
                self._typed_buffer.pop()
        elif key_name == "space":
            self._typed_buffer.append(" ")
        elif char and char.isprintable():
            self._typed_buffer.append(char)

    def _flush_typed_event(self) -> None:
        text = "".join(self._typed_buffer)
        self._typed_buffer.clear()
        if not text:
            return
        x, y = self._last_cursor
        self._record_os_event("type", x, y, value=text, capture_crop=False)

    def _record_os_event(
        self,
        action_type: str,
        x: int,
        y: int,
        value: Optional[str] = None,
        capture_crop: bool = True,
    ) -> RecordedEvent:
        event_id = f"ev_{secrets.token_hex(5)}"
        proc, title = self._get_active_window_metadata()
        role, label, auto_id = self._get_uia_metadata_at(x, y)

        crop_img: Optional[np.ndarray] = None
        crop_path: Optional[str] = None
        if capture_crop:
            crop_img, crop_path = self.capture_cursor_crop(x, y, event_id)

        event = RecordedEvent(
            event_id=event_id,
            timestamp=time.time(),
            action_type=action_type,
            process_name=proc,
            window_title=title,
            element_role=role,
            element_label=label,
            automation_id=auto_id,
            cursor_pos=(x, y),
            value=value,
            crop_path=crop_path,
            crop_shape=tuple(crop_img.shape) if crop_img is not None else None,
        )
        self._emit_event(event)
        return event

    def record_synthetic_event(
        self,
        action_type: str,
        process_name: str,
        element_role: str,
        element_label: str = "",
        window_title: str = "",
        cursor_pos: Tuple[int, int] = (0, 0),
        value: Optional[str] = None,
        capture_crop: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RecordedEvent:
        """
        Record an event directly without OS hooks (for programmatic capture and testing).
        """
        event_id = f"ev_{secrets.token_hex(5)}"
        crop_img = None
        crop_path = None
        if capture_crop:
            crop_img, crop_path = self.capture_cursor_crop(cursor_pos[0], cursor_pos[1], event_id)

        event = RecordedEvent(
            event_id=event_id,
            timestamp=time.time(),
            action_type=action_type,
            process_name=process_name,
            window_title=window_title,
            element_role=element_role,
            element_label=element_label,
            cursor_pos=cursor_pos,
            value=value,
            crop_path=crop_path,
            crop_shape=tuple(crop_img.shape) if crop_img is not None else None,
            metadata=metadata or {},
        )
        self._emit_event(event)
        return event

    def get_events(self) -> List[RecordedEvent]:
        with self._lock:
            return list(self._events)

    def clear_events(self) -> None:
        with self._lock:
            self._events.clear()
