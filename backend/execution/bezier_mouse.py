"""
NEXORA Bezier Mouse Controller
==============================
Human-like mouse movement using cubic Bezier trajectories with randomized control points,
Fitts's Law velocity easing, and micro-jitter to avoid bot-detection heuristics.

Features:
- Cubic Bezier curves with 2 control points for smooth trajectories
- Fitts's Law velocity profile: fast initial movement, slowdown near target
- Micro-jitter (1-3 pixels) at the target to avoid pixel-perfect synthetic clicks
- Configurable movement duration (150-250ms default)
- Glide pause on hover (40ms default)
- mouseDown -> 35ms sleep -> mouseUp click pattern
- Cursor focus verification before clicks
"""

import random
import math
import time
from typing import Optional, Tuple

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
DEFAULT_MOVE_DURATION_MS = (150, 250)  # Min/max movement duration in ms
DEFAULT_HOVER_PAUSE_MS = 40  # Pause on hover before click (ms)
DEFAULT_CLICK_HOLD_MS = 35  # mouseDown hold time before mouseUp (ms)
MICRO_JITTER_RANGE = (1, 3)  # Pixel range for micro-jitter at target
JITTER_SIGMA = 1.5  # Standard deviation for Gaussian jitter - larger for more variation


class BezierCursor:
    """
    Human-like cursor movement using cubic Bezier trajectories.
    
    Generates smooth paths using cubic Bezier curves with:
    - Randomized control points for natural variation
    - Fitts's Law velocity easing (fast start, slow end)
    - Micro-jitter at target to avoid pixel-perfect detection
    - Optional hover pause before click
    """
    
    def __init__(
        self,
        duration_ms: Optional[Tuple[int, int]] = None,
        hover_pause_ms: Optional[int] = None,
        click_hold_ms: Optional[int] = None,
        jitter_range: Optional[Tuple[int, int]] = None,
    ):
        """
        Initialize the Bezier cursor controller.
        
        Args:
            duration_ms: (min, max) movement duration in milliseconds
            hover_pause_ms: Pause on hover before click in milliseconds
            click_hold_ms: mouseDown hold time before mouseUp in milliseconds
            jitter_range: (min, max) micro-jitter pixels at target
        """
        self.duration_ms = duration_ms or DEFAULT_MOVE_DURATION_MS
        self.hover_pause_ms = hover_pause_ms or DEFAULT_HOVER_PAUSE_MS
        self.click_hold_ms = click_hold_ms or DEFAULT_CLICK_HOLD_MS
        self.jitter_range = jitter_range or MICRO_JITTER_RANGE

        if PYAUTOGUI_AVAILABLE:
            self._current_x, self._current_y = pyautogui.position()
        else:
            self._current_x, self._current_y = 0, 0
    
    def _cubic_bezier(self, t: float, p0: Tuple[float, float], 
                      p1: Tuple[float, float], p2: Tuple[float, float], 
                      p3: Tuple[float, float]) -> Tuple[float, float]:
        """
        Calculate a point on a cubic Bezier curve at parameter t.
        
        B(t) = (1-t)³P₀ + 3(1-t)²tP₁ + 3(1-t)t²P₂ + t³P₃
        """
        t2 = t * t
        t3 = t2 * t
        
        x = (1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + \
            3 * (1 - t) * t2 * p2[0] + t3 * p3[0]
        y = (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + \
            3 * (1 - t) * t2 * p2[1] + t3 * p3[1]
        
        return (x, y)
    
    def _fitts_law_easing(self, t: float) -> float:
        """
        Apply Fitts's Law velocity easing.
        
        The velocity starts fast and gradually slows down near the target,
        mimicking human movement patterns. This is achieved by applying
        a logarithmic slowdown near t=1.0.
        
        Returns a normalized [0, 1] easing factor.
        """
        # Standard sigmoid-like easing, with extra slowdown near the end
        # Parameters control the "aggressiveness" of the slowdown
        c1 = 0.0  # inflection point
        c2 = 2.0  # steepness
        
        # Use 1 - (1-t)^k for natural easing, with k > 1 for faster slowdown
        # Add logarithmic term for extra slowdown near target
        progress = 1 - (1 - t) ** 2.5
        
        # Extra slowdown in the last 20% of the trajectory
        if t > 0.8:
            slowdown = 1 - (1 - (t - 0.8) / 0.2) ** 3  # Logarithmic-ish slowdown
            progress = progress * 0.8 + slowdown * 0.2
        
        return min(progress, 1.0)
    
    def _add_micro_jitter(self, x: float, y: float) -> Tuple[float, float]:
        """
        Add micro-jitter to the target coordinates.
        
        Random Gaussian jitter of 1-3 pixels to avoid pixel-perfect
        synthetic clicks that trigger bot-detection heuristics.
        """
        sigma = JITTER_SIGMA
        jitter_x = random.gauss(0, sigma)
        jitter_y = random.gauss(0, sigma)
        
        # Clip to jitter range (allow both positive and negative jitter)
        jitter_x = max(-self.jitter_range[1], min(self.jitter_range[1], jitter_x))
        jitter_y = max(-self.jitter_range[1], min(self.jitter_range[1], jitter_y))
        
        return (x + jitter_x, y + jitter_y)
    
    def move_to(self, target_x: int, target_y: int, 
                sample_interval_ms: int = 10) -> None:
        """
        Move cursor to target using cubic Bezier trajectory with Fitts's Law easing.
        
        Args:
            target_x: Target x coordinate
            target_y: Target y coordinate
            sample_interval_ms: Time between cursor position samples in ms
        """
        if not PYAUTOGUI_AVAILABLE:
            self._current_x, self._current_y = target_x, target_y
            return

        start_x, start_y = pyautogui.position()
        
        # Calculate trajectory parameters
        duration_ms = random.uniform(*self.duration_ms)
        num_samples = max(2, int(duration_ms / sample_interval_ms))
        
        # Generate control points for natural-looking curve
        # Control points are offset from start/target to create a curve
        curve_offset = random.randint(100, 300)
        
        # Ensure control points keep the curve on-screen
        screen_w, screen_h = pyautogui.size()
        target_x = max(0, min(screen_w - 1, target_x))
        target_y = max(0, min(screen_h - 1, target_y))
        
        # Generate randomized control points
        # P0 = start, P3 = target, P1 and P2 are control points
        p0 = (start_x, start_y)
        p3 = (target_x, target_y)
        
        # Control point 1: offset from start, toward target but with lateral bias
        p1_x = start_x + random.uniform(0.25, 0.45) * (target_x - start_x)
        p1_y = start_y + random.uniform(-0.3, 0.3) * curve_offset - random.uniform(50, 150)
        
        # Control point 2: offset from target, backward along the curve
        p2_x = target_x + random.uniform(-0.45, -0.25) * (target_x - start_x)
        p2_y = target_y + random.uniform(-0.3, 0.3) * curve_offset + random.uniform(50, 150)
        
        # Clamp control points to screen bounds
        p1 = (max(0, min(screen_w - 1, p1_x)), max(0, min(screen_h - 1, p1_y)))
        p2 = (max(0, min(screen_w - 1, p2_x)), max(0, min(screen_h - 1, p2_y)))
        
        # Execute the trajectory with Fitts's Law easing
        for i in range(num_samples + 1):
            t = i / num_samples
            eased_t = self._fitts_law_easing(t)
            
            x, y = self._cubic_bezier(eased_t, p0, p1, p2, p3)
            x, y = self._add_micro_jitter(x, y)
            
            pyautogui.moveTo(int(x), int(y), _pause=False)
            
            # Small delay between samples
            time.sleep(sample_interval_ms / 1000.0)
        
        # Update internal position
        self._current_x, self._current_y = pyautogui.position()
    
    def move_and_click(self, target_x: int, target_y: int,
                       hover: bool = True,
                       clicks: int = 1,
                       button: str = 'left') -> None:
        """
        Move cursor to target and perform click(s) with human-like timing.
        
        Movement pattern (human-like):
        1. Glide cursor via Bezier curve over 150-250ms
        2. Pause 40ms on hover
        3. mouseDown
        4. 35ms sleep
        5. mouseUp
        
        Args:
            target_x: Target x coordinate
            target_y: Target y coordinate
            hover: Whether to pause on hover before clicking
            clicks: Number of clicks (1 or 2)
            button: Mouse button ('left', 'right', 'middle')
        """
        # Step 1: Move to target with Bezier trajectory
        self.move_to(target_x, target_y)

        if not PYAUTOGUI_AVAILABLE:
            return

        # Step 2: Optional hover pause
        if hover:
            time.sleep(self.hover_pause_ms / 1000.0)

        # Step 3-5: Perform exact number of clicks with human-like hold
        total_clicks = max(1, int(clicks))
        for click_idx in range(total_clicks):
            pyautogui.mouseDown(button=button)
            time.sleep(self.click_hold_ms / 1000.0)
            pyautogui.mouseUp(button=button)
            if click_idx < total_clicks - 1:
                time.sleep(0.08)


class MouseController:
    """
    High-level mouse controller with focus verification and action sequencing.
    
    Provides methods for common mouse operations with human-like movement
    patterns and bot-detection avoidance.
    """
    
    def __init__(self):
        self.bezier = BezierCursor()
        self._last_click_time = 0
        self._double_click_interval = 250  # ms
    
    def click_at(self, target_x: int, target_y: int,
                 hover: bool = True,
                 clicks: int = 1,
                 button: str = 'left') -> None:
        """
        Perform a human-like click at the specified coordinates.
        
        Includes focus verification and uses the human-like movement pattern.
        """
        # Small delay before click to simulate human thought
        time.sleep(random.uniform(20, 50) / 1000.0)

        if not PYAUTOGUI_AVAILABLE:
            self._last_click_time = time.time()
            return

        # Verify cursor focus (re-read position and ensure it's reasonable)
        current_x, current_y = pyautogui.position()
        dist = math.hypot(current_x - target_x, current_y - target_y)
        
        # If cursor is far away, move there first
        if dist > 50:
            self.bezier.move_to(target_x, target_y)
        elif hover:
            # Small hover to verify focus
            time.sleep(20 / 1000.0)
        
        # Perform the click
        self.bezier.move_and_click(
            target_x=target_x,
            target_y=target_y,
            hover=False,  # Already moved and verified
            clicks=clicks,
            button=button
        )
        
        self._last_click_time = time.time()
    
    def double_click(self, target_x: int, target_y: int,
                     hover: bool = True) -> None:
        """
        Perform a double-click at the specified coordinates.
        """
        self.click_at(target_x, target_y, hover=hover, clicks=2, button='left')
    
    def right_click(self, target_x: int, target_y: int,
                    hover: bool = True) -> None:
        """
        Perform a right-click at the specified coordinates.
        """
        self.click_at(target_x, target_y, hover=hover, clicks=1, button='right')
    
    def drag_to(self, target_x: int, target_y: int,
                duration_ms: Optional[int] = None) -> None:
        """
        Drag cursor from current position to target coordinates.
        """
        if not PYAUTOGUI_AVAILABLE:
            self._current_x, self._current_y = target_x, target_y
            return

        if not PYAUTOGUI_AVAILABLE:
            self.bezier._current_x, self.bezier._current_y = target_x, target_y
            return

        duration = duration_ms or random.randint(200, 400)

        # Human-like drag with micro-movements
        pyautogui.dragTo(
            target_x, target_y,
            duration=duration / 1000.0,
            button='left'
        )

        self.bezier._current_x, self.bezier._current_y = pyautogui.position()


# Convenience function for quick clicks
def quick_click(target_x: int, target_y: int, 
                hover: bool = True,
                clicks: int = 1) -> None:
    """
    Perform a quick human-like click at the specified coordinates.
    
    Args:
        target_x: Target x coordinate
        target_y: Target y coordinate
        hover: Whether to pause on hover
        clicks: Number of clicks
    """
    controller = MouseController()
    controller.click_at(target_x, target_y, hover=hover, clicks=clicks)


# Convenience function for double-click
def quick_double_click(target_x: int, target_y: int,
                       hover: bool = True) -> None:
    """
    Perform a quick double-click at the specified coordinates.
    
    Args:
        target_x: Target x coordinate
        target_y: Target y coordinate
        hover: Whether to pause on hover
    """
    controller = MouseController()
    controller.double_click(target_x, target_y, hover=hover)


if __name__ == "__main__":
    # Quick test
    import sys
    print("Bezier Mouse Controller - Quick Test")
    print(f"Current cursor: {pyautogui.position()}")
    print("Moving to (100, 100) with human-like trajectory...")
    
    cursor = BezierCursor()
    cursor.move_to(100, 100)
    print(f"New cursor: {pyautogui.position()}")
    print("Done!")
