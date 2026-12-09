"""
NEXORA Execution Package
========================
Hybrid execution channels: Direct OS, Browser DOM (Playwright CDP), and Visual GUI.
"""

from backend.execution.bezier_mouse import BezierCursor, MouseController
from backend.execution.browser_ghost import BrowserGhost
from backend.execution.keyboard_controller import KeyboardController
from backend.execution.os_commands import OSCommandExecutor
from backend.execution.router import ExecutionChannel, ExecutionRouter, RoutingDecision

__all__ = [
    "BezierCursor",
    "BrowserGhost",
    "ExecutionChannel",
    "ExecutionRouter",
    "KeyboardController",
    "MouseController",
    "OSCommandExecutor",
    "RoutingDecision",
]
