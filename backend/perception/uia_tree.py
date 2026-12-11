"""
NEXORA UIA Tree Extractor
=========================
Windows UI Automation tree extraction using pywinauto.
Target: <50ms extraction latency.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

try:
    from pywinauto import Desktop
    from pywinauto.uia_element_info import UIAElementInfo
    PYWINAUTO_AVAILABLE = True
except ImportError:
    Desktop = None
    UIAElementInfo = Any
    PYWINAUTO_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class UIAElement:
    """Represents a UI Automation element."""
    element_id: int
    control_type: str
    name: str
    class_name: str
    automation_id: str
    rect: tuple[int, int, int, int]  # left, top, right, bottom
    center: tuple[int, int]
    is_enabled: bool
    is_visible: bool
    is_offscreen: bool
    parent_id: Optional[int] = None
    children: list["UIAElement"] = field(default_factory=list)
    bounding_box: tuple[int, int, int, int] = field(init=False)  # x, y, width, height

    def __post_init__(self):
        left, top, right, bottom = self.rect
        self.bounding_box = (left, top, right - left, bottom - top)


class UIATreeExtractor:
    """
    Extracts UI Automation tree for the foreground window or full desktop.

    Features:
    - Filters to interactive elements only (buttons, inputs, links, etc.)
    - Sub-50ms extraction target
    - Returns flat list with hierarchy preserved via parent_id
    """

    # Control types we care about for interaction
    INTERACTIVE_CONTROL_TYPES = {
        "Button",
        "CheckBox",
        "ComboBox",
        "Edit",
        "Hyperlink",
        "ListItem",
        "MenuItem",
        "RadioButton",
        "Slider",
        "Spinner",
        "SplitButton",
        "TabItem",
        "Text",  # For labels that might be clickable
        "TreeItem",
        "Window",  # Top-level windows
        "Pane",    # Containers that might be clickable
        "Group",   # Group boxes
        "Document",  # Document content
        "Custom",  # Custom controls
        "Image",   # Clickable images
        "List",
        "Menu",
        "MenuBar",
        "ProgressBar",
        "ScrollBar",
        "Separator",
        "StatusBar",
        "Tab",
        "Table",
        "Thumb",
        "TitleBar",
        "ToolBar",
        "ToolTip",
    }

    # Control types to exclude (decorative/non-interactive)
    EXCLUDED_CONTROL_TYPES = {
        "DataItem",
        "Header",
        "HeaderItem",
    }

    def __init__(self, target_fps: int = 60):
        """
        Initialize UIA tree extractor.

        Args:
            target_fps: Target extraction rate for rate limiting
        """
        self.target_fps = target_fps
        self.min_interval = 1.0 / target_fps
        self._last_extraction_time = 0.0
        self._element_counter = 0

    def extract_foreground_window(self, max_depth: int = 10, max_elements: int = 250) -> list[UIAElement]:
        """
        Extract UIA tree for the foreground window only.

        Args:
            max_depth: Maximum tree depth to traverse
            max_elements: Maximum number of elements to collect before stopping

        Returns:
            Flat list of UIAElement objects
        """
        # Rate limiting
        now = time.time()
        elapsed = now - self._last_extraction_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

        if not PYWINAUTO_AVAILABLE:
            logger.debug("pywinauto not available; returning empty UIA list")
            return []

        start_time = time.perf_counter()

        try:
            desktop = Desktop(backend="uia")
            foreground = desktop.window(active_only=True)

            if not foreground.exists():
                logger.warning("No foreground window found")
                return []

            elements = self._extract_from_window(foreground, max_depth, max_elements=max_elements)

            extraction_time_ms = (time.perf_counter() - start_time) * 1000
            self._last_extraction_time = time.time()

            logger.debug(f"UIA extraction: {len(elements)} elements in {extraction_time_ms:.2f}ms")
            return elements

        except Exception as e:
            logger.error(f"UIA extraction failed: {e}")
            return []

    def extract_all_windows(self, max_depth: int = 10) -> list[UIAElement]:
        """
        Extract UIA tree for all visible top-level windows.

        Args:
            max_depth: Maximum tree depth to traverse

        Returns:
            Flat list of UIAElement objects
        """
        now = time.time()
        elapsed = now - self._last_extraction_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

        if not PYWINAUTO_AVAILABLE:
            logger.debug("pywinauto not available; returning empty UIA list")
            return []

        start_time = time.perf_counter()

        try:
            desktop = Desktop(backend="uia")
            all_elements = []

            for window in desktop.windows():
                if window.is_visible() and not window.is_minimized():
                    elements = self._extract_from_window(window, max_depth)
                    all_elements.extend(elements)

            extraction_time_ms = (time.perf_counter() - start_time) * 1000
            self._last_extraction_time = time.time()

            logger.debug(f"UIA full extraction: {len(all_elements)} elements in {extraction_time_ms:.2f}ms")
            return all_elements

        except Exception as e:
            logger.error(f"UIA full extraction failed: {e}")
            return []

    def _extract_from_window(self, window, max_depth: int, max_elements: int = 250) -> list[UIAElement]:
        """Extract elements from a window recursively."""
        self._element_counter = 0
        elements = []

        try:
            # Get the root element using element_info
            root_info = window.element_info
            self._traverse_element_info(
                root_info,
                elements,
                depth=0,
                max_depth=max_depth,
                parent_id=None,
                max_elements=max_elements,
            )
        except Exception as e:
            logger.error(f"Failed to traverse window: {e}")

        return elements

    def _traverse_element_info(
        self,
        element_info: UIAElementInfo,
        elements: list[UIAElement],
        depth: int,
        max_depth: int,
        parent_id: Optional[int],
        max_elements: int = 250,
    ) -> Optional[int]:
        """Recursively traverse UIA element tree using UIAElementInfo."""
        if depth > max_depth or len(elements) >= max_elements:
            return None

        try:
            # Get element properties
            control_type = element_info.control_type
            name = element_info.name or ""
            class_name = element_info.class_name or ""
            automation_id = element_info.automation_id or ""

            # Filter: only include interactive elements
            if not self._is_interesting_element(control_type, name, automation_id):
                # Still traverse children but don't add this element
                child_id = None
            else:
                # Get rectangle
                try:
                    rect = element_info.rectangle
                    left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
                except Exception:
                    left = top = right = bottom = 0

                # Calculate center
                center_x = (left + right) // 2
                center_y = (top + bottom) // 2

                # Check visibility/enabled state
                is_enabled = True
                is_visible = True
                is_offscreen = False
                try:
                    is_enabled = element_info.is_enabled()
                    is_visible = element_info.is_visible()
                    # Check if offscreen
                    is_offscreen = left < -1000 or top < -1000  # Heuristic
                except Exception:
                    pass

                # Create element
                self._element_counter += 1
                element_id = self._element_counter

                uia_element = UIAElement(
                    element_id=element_id,
                    control_type=control_type,
                    name=name[:200],  # Truncate long names
                    class_name=class_name,
                    automation_id=automation_id,
                    rect=(left, top, right, bottom),
                    center=(center_x, center_y),
                    is_enabled=is_enabled,
                    is_visible=is_visible,
                    is_offscreen=is_offscreen,
                    parent_id=parent_id,
                )

                elements.append(uia_element)
                child_id = element_id

            # Traverse children
            if len(elements) < max_elements:
                try:
                    children = element_info.children()
                    for child in children:
                        if len(elements) >= max_elements:
                            break
                        self._traverse_element_info(
                            child, elements, depth + 1, max_depth, child_id, max_elements=max_elements
                        )
                except Exception:
                    pass

            return child_id

        except Exception as e:
            logger.debug(f"Error traversing element: {e}")
            return None

    def _is_interesting_element(self, control_type: str, name: str, automation_id: str) -> bool:
        """Determine if an element is interesting for interaction."""
        # Skip excluded types
        if control_type in self.EXCLUDED_CONTROL_TYPES:
            return False

        # Include interactive types
        if control_type in self.INTERACTIVE_CONTROL_TYPES:
            # Additional filtering: skip empty decorative/non-interactive containers
            if control_type in {"Pane", "Group", "Custom", "Image", "Text", "Document"}:
                # Only include if it has a name or automation_id (likely interactive)
                if not name and not automation_id:
                    return False
            return True

        return False

    def filter_by_bounds(
        self,
        elements: list[UIAElement],
        left: int,
        top: int,
        right: int,
        bottom: int,
    ) -> list[UIAElement]:
        """Filter elements to those within a bounding box."""
        return [
            e for e in elements
            if e.center[0] >= left and e.center[0] <= right
            and e.center[1] >= top and e.center[1] <= bottom
        ]

    def get_clickable_elements(self, elements: list[UIAElement]) -> list[UIAElement]:
        """Filter to elements that are typically clickable."""
        clickable_types = {"Button", "CheckBox", "ComboBox", "Hyperlink", "ListItem",
                          "MenuItem", "RadioButton", "SplitButton", "TabItem", "TreeItem",
                          "Image", "Custom", "Pane", "Group"}
        return [e for e in elements if e.control_type in clickable_types and e.is_enabled and e.is_visible and not e.is_offscreen]

    def get_text_fields(self, elements: list[UIAElement]) -> list[UIAElement]:
        """Filter to text input fields."""
        text_types = {"Edit", "ComboBox", "Spinner"}
        return [e for e in elements if e.control_type in text_types and e.is_enabled and e.is_visible]


# Convenience function for quick extraction
def quick_extract_foreground(max_depth: int = 10) -> list[UIAElement]:
    """Quick one-off UIA extraction for foreground window."""
    extractor = UIATreeExtractor()
    return extractor.extract_foreground_window(max_depth)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    print("Testing UIATreeExtractor...")
    extractor = UIATreeExtractor()

    # Test foreground window extraction
    elements = extractor.extract_foreground_window()
    print(f"\nExtracted {len(elements)} elements from foreground window")

    # Show first 10 elements
    for elem in elements[:10]:
        print(f"  [{elem.element_id}] {elem.control_type}: '{elem.name}' @ {elem.center} ({elem.rect})")

    # Test clickable filter
    clickable = extractor.get_clickable_elements(elements)
    print(f"\nClickable elements: {len(clickable)}")

    # Test text field filter
    text_fields = extractor.get_text_fields(elements)
    print(f"Text fields: {len(text_fields)}")

    print("\nTest complete!")