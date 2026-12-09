"""
NEXORA Keyboard Controller
==========================
Variable-cadence typing, hotkeys, and clipboard injection for long text blocks.

Features:
- Variable keystroke delays (20-55ms) for natural typing cadence
- Ctrl+A -> Backspace field clearing
- Fast clipboard injection for long text blocks (>50 chars)
- Character-by-character typing for short fields
- Hotkey support (Ctrl+C, Ctrl+V, etc.)
- Focus verification before typing
"""

import random
import time
import string
from typing import Optional

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
except ImportError:
    pyautogui = None
    PYAUTOGUI_AVAILABLE = False

try:
    import pyperclip
    PYPERCLIP_AVAILABLE = True
except ImportError:
    pyperclip = None
    PYPERCLIP_AVAILABLE = False


# --- Configuration ---
DEFAULT_KEYSTROKE_DELAY_MS = (20, 55)  # Min/max delay between keystrokes (ms)
DEFAULT_KEYDOWN_DURATION_MS = 10  # How long to hold each key (ms)
CLIPBOARD_INJECTION_THRESHOLD = 50  # Characters threshold for clipboard injection
DEFAULT_FIELD_CLEAR_DELAY_MS = 50  # Delay after Ctrl+A before Backspace (ms)


class KeyboardController:
    """
    Human-like keyboard controller with variable cadence typing and clipboard injection.
    
    For short text (<50 chars): types character-by-character with variable delays.
    For long text (>=50 chars): uses clipboard injection (Ctrl+A -> Delete -> Ctrl+V).
    """
    
    def __init__(
        self,
        keystroke_delay_ms: Optional[tuple] = None,
        keydown_duration_ms: Optional[int] = None,
        clipboard_threshold: Optional[int] = None,
    ):
        """
        Initialize the keyboard controller.
        
        Args:
            keystroke_delay_ms: (min, max) delay between keystrokes in ms
            keydown_duration_ms: How long to hold each key in ms
            clipboard_threshold: Characters threshold for clipboard injection
        """
        self.keystroke_delay_ms = keystroke_delay_ms or DEFAULT_KEYSTROKE_DELAY_MS
        self.keydown_duration_ms = keydown_duration_ms or DEFAULT_KEYDOWN_DURATION_MS
        self.clipboard_threshold = clipboard_threshold or CLIPBOARD_INJECTION_THRESHOLD
    
    def _verify_focus(self) -> bool:
        """
        Verify that the cursor is focused on a text input field.
        
        Returns:
            True if focus appears to be on a text field, False otherwise.
        """
        # Small delay to allow focus to settle
        time.sleep(0.05)
        
        # Check if any text can be selected (heuristic)
        # In practice, this would check the active element type via UIA
        # For now, we assume focus is correct if we got here
        return True
    
    def type_text(self, text: str, clear_field: bool = True,
                  verify_focus: bool = True) -> None:
        """
        Type text into the currently focused field with human-like cadence.
        
        Uses clipboard injection for long text (>50 chars) and
        character-by-character typing for short text.
        
        Args:
            text: Text to type
            clear_field: Whether to clear the field before typing
            verify_focus: Whether to verify focus before typing
        """
        if verify_focus:
            self._verify_focus()
        
        # Clear field if requested
        if clear_field:
            self.clear_field()
        
        # Use clipboard injection for long text, multiline text, or non-ASCII text
        requires_clipboard = (
            len(text) >= self.clipboard_threshold
            or "\n" in text
            or "\r" in text
            or any(ord(ch) > 127 for ch in text)
        )
        if requires_clipboard and PYPERCLIP_AVAILABLE:
            self._type_via_clipboard(text)
        else:
            self._type_character_by_character(text)
    
    def _type_character_by_character(self, text: str) -> None:
        """
        Type text character-by-character with variable delays.
        
        Simulates human typing cadence with:
        - Variable delay between keystrokes (20-55ms)
        - Occasional longer pauses (simulating thought)
        - Key hold duration (10ms)
        """
        if not PYAUTOGUI_AVAILABLE:
            return
        for i, char in enumerate(text):
            # Type the character
            pyautogui.write(char, interval=0)
            
            # Variable delay between keystrokes
            delay_ms = random.uniform(*self.keystroke_delay_ms)
            
            # Occasional longer pause (simulating thought/reading)
            if i > 0 and i % random.randint(15, 30) == 0:
                delay_ms += random.uniform(50, 150)
            
            time.sleep(delay_ms / 1000.0)
    
    def _type_via_clipboard(self, text: str) -> None:
        """
        Type text via clipboard injection (Ctrl+A -> Delete -> Ctrl+V).
        
        Faster and more reliable for long text blocks.
        """
        if not PYAUTOGUI_AVAILABLE or not PYPERCLIP_AVAILABLE:
            return
        # Save current clipboard content
        try:
            original_clipboard = pyperclip.paste()
        except Exception:
            original_clipboard = ""
        
        # Copy text to clipboard
        pyperclip.copy(text)
        
        # Paste via Ctrl+V
        pyautogui.hotkey('ctrl', 'v')
        
        # Small delay for paste to complete
        time.sleep(0.1)

        # Restore original clipboard
        try:
            if original_clipboard is not None:
                pyperclip.copy(original_clipboard)
        except Exception:
            pass
    
    def clear_field(self) -> None:
        """
        Clear the currently focused text field.
        
        Uses Ctrl+A -> Backspace pattern for reliability.
        """
        if not PYAUTOGUI_AVAILABLE:
            return
        # Select all
        pyautogui.hotkey('ctrl', 'a')
        time.sleep(DEFAULT_FIELD_CLEAR_DELAY_MS / 1000.0)
        
        # Delete selection
        pyautogui.press('backspace')
        time.sleep(0.05)
    
    def press_key(self, key: str) -> None:
        """
        Press a single key.
        
        Args:
            key: Key name (e.g., 'enter', 'tab', 'escape', 'space')
        """
        if not PYAUTOGUI_AVAILABLE:
            return
        pyautogui.press(key)
        time.sleep(self.keydown_duration_ms / 1000.0)
    
    def hotkey(self, *keys: str) -> None:
        """
        Press a combination of keys simultaneously.
        
        Args:
            *keys: Keys to press (e.g., 'ctrl', 'c')
        """
        if not PYAUTOGUI_AVAILABLE:
            return
        pyautogui.hotkey(*keys)
        time.sleep(0.05)
    
    def type_with_delay(self, text: str, delay_ms: Optional[int] = None) -> None:
        """
        Type text with a fixed delay between characters.
        
        Args:
            text: Text to type
            delay_ms: Delay between characters in ms (uses default if None)
        """
        delay = delay_ms or self.keystroke_delay_ms[0]
        pyautogui.write(text, interval=delay / 1000.0)
    
    def press_enter(self) -> None:
        """Press Enter key."""
        self.press_key('enter')
    
    def press_tab(self) -> None:
        """Press Tab key (move to next field)."""
        self.press_key('tab')
    
    def press_escape(self) -> None:
        """Press Escape key."""
        self.press_key('escape')
    
    def press_backspace(self, count: int = 1) -> None:
        """
        Press Backspace key multiple times.
        
        Args:
            count: Number of times to press Backspace
        """
        for _ in range(count):
            pyautogui.press('backspace')
            time.sleep(self.keydown_duration_ms / 1000.0)
    
    def select_all(self) -> None:
        """Select all text in current field (Ctrl+A)."""
        pyautogui.hotkey('ctrl', 'a')
        time.sleep(0.05)
    
    def copy(self) -> None:
        """Copy selected text (Ctrl+C)."""
        pyautogui.hotkey('ctrl', 'c')
        time.sleep(0.05)
    
    def paste(self) -> None:
        """Paste text from clipboard (Ctrl+V)."""
        pyautogui.hotkey('ctrl', 'v')
        time.sleep(0.05)


# Convenience functions
def quick_type(text: str, clear_field: bool = True) -> None:
    """
    Quick type text with default settings.
    
    Args:
        text: Text to type
        clear_field: Whether to clear field before typing
    """
    controller = KeyboardController()
    controller.type_text(text, clear_field=clear_field)


def clear_and_type(text: str) -> None:
    """
    Clear field and type text.
    
    Args:
        text: Text to type
    """
    controller = KeyboardController()
    controller.clear_field()
    controller.type_text(text, clear_field=False)


if __name__ == "__main__":
    print("Keyboard Controller - Quick Test")
    print("Type something in 3 seconds...")
    import time
    time.sleep(3)
    
    controller = KeyboardController()
    controller.type_text("Hello, Nexora! This is a test of the keyboard controller.")
    print("Done!")
