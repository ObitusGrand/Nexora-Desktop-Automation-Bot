"""
NEXORA Interrupt Bus
====================
Global asyncio.Event bus for Panic Switch and Voice Barge-in.
Provides thread-safe interrupt propagation with <20ms latency target.
"""

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

try:
    from pynput import keyboard
    PYNPUT_AVAILABLE = True
except ImportError:
    keyboard = None
    PYNPUT_AVAILABLE = False

logger = logging.getLogger(__name__)


class InterruptSource(Enum):
    """Source of the interrupt signal."""
    PANIC_HOTKEY = "panic_hotkey"           # Ctrl+Shift+Space
    VOICE_BARGEIN = "voice_bargein"         # User speech during TTS
    GUARDRAIL = "guardrail"                 # High-risk action confirmation
    SHUTDOWN = "shutdown"                   # Graceful shutdown request
    ERROR = "error"                         # Unrecoverable error


class AgentState(Enum):
    """Agent state for WebSocket broadcasting."""
    IDLE = "idle"
    OBSERVING = "observing"
    THINKING = "thinking"
    ACTING = "acting"
    INTERRUPTED = "interrupted"
    SHUTTING_DOWN = "shutting_down"


@dataclass
class InterruptEvent:
    """Interrupt event payload."""
    source: InterruptSource
    timestamp: float = field(default_factory=time.time)
    message: str = ""
    metadata: dict = field(default_factory=dict)


class InterruptBus:
    """
    Thread-safe global interrupt bus.

    Manages a single asyncio.Event (halt_event) that can be triggered from
    any thread (including pynput's keyboard listener thread) and awaited
    in async tasks. Provides <20ms interrupt propagation latency.

    Usage:
        bus = InterruptBus()
        bus.start()  # Registers global hotkey

        async def my_task():
            try:
                await bus.wait_for_interrupt()
            except asyncio.CancelledError:
                pass
            finally:
                bus.stop()
    """

    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None):
        self._halt_event = asyncio.Event()
        self._state = AgentState.IDLE
        self._state_lock = asyncio.Lock()
        if loop is not None:
            self._loop = loop
        else:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None
        self._listener: Optional[Any] = None
        self._listener_thread: Optional[threading.Thread] = None
        self._subscribers: list[Callable[[InterruptEvent], None]] = []
        self._last_interrupt: Optional[InterruptEvent] = None
        self._interrupt_count = 0
        self._hotkey_enabled = True

        # Panic hotkey combination
        self.PANIC_HOTKEY = "<ctrl>+<shift>+<space>"

    def _ensure_loop(self) -> Optional[asyncio.AbstractEventLoop]:
        """Capture the running event loop if not yet set."""
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
        return self._loop

    @property
    def halt_event(self) -> asyncio.Event:
        """The asyncio event that signals an interrupt."""
        return self._halt_event

    @property
    def state(self) -> AgentState:
        """Current agent state."""
        return self._state

    @property
    def is_halted(self) -> bool:
        """Check if halt event is set."""
        return self._halt_event.is_set()

    @property
    def is_interrupted(self) -> bool:
        """Alias for is_halted for state machine compatibility."""
        return self._halt_event.is_set()

    @property
    def last_interrupt(self) -> Optional[InterruptEvent]:
        """Get the last interrupt event."""
        return self._last_interrupt

    @property
    def interrupt_count(self) -> int:
        """Total number of interrupts triggered."""
        return self._interrupt_count

    def start(self) -> None:
        """Start the global hotkey listener in a background thread."""
        self._ensure_loop()
        if not PYNPUT_AVAILABLE:
            logger.warning("pynput not installed; global panic hotkey listener disabled")
            return

        if self._listener is not None:
            logger.warning("InterruptBus already started")
            return

        # Define hotkey callback (runs in pynput's listener thread)
        def on_panic_hotkey():
            if self._hotkey_enabled:
                self._trigger_from_thread(InterruptSource.PANIC_HOTKEY, "Panic hotkey pressed")

        # Create and start the listener thread
        self._listener = keyboard.GlobalHotKeys({
            self.PANIC_HOTKEY: on_panic_hotkey,
        })

        self._listener_thread = threading.Thread(
            target=self._listener.__enter__,
            daemon=True,
            name="Nexora-HotkeyListener"
        )
        self._listener_thread.start()

        logger.info(f"InterruptBus started. Panic hotkey: {self.PANIC_HOTKEY}")

    def stop(self) -> None:
        """Stop the global hotkey listener."""
        if self._listener is not None:
            try:
                self._listener.__exit__(None, None, None)
            except Exception as e:
                logger.error(f"Error stopping hotkey listener: {e}")
            finally:
                self._listener = None
                self._listener_thread = None
                logger.info("InterruptBus stopped")

    def set_hotkey_enabled(self, enabled: bool) -> None:
        """Enable/disable the panic hotkey (e.g., during calibration)."""
        self._hotkey_enabled = enabled
        logger.debug(f"Panic hotkey {'enabled' if enabled else 'disabled'}")

    def _trigger_from_thread(self, source: InterruptSource, message: str = "", **metadata) -> None:
        """Thread-safe interrupt trigger from non-async threads."""
        event = InterruptEvent(source=source, message=message, metadata=metadata)
        self._last_interrupt = event
        self._interrupt_count += 1

        # Set the asyncio event from the listener thread
        loop = self._ensure_loop()
        if loop is not None:
            try:
                loop.call_soon_threadsafe(self._halt_event.set)
            except RuntimeError:
                logger.error("Failed to set halt event: event loop not running")
        else:
            self._halt_event.set()

        # Notify subscribers
        for callback in self._subscribers:
            try:
                if loop is not None:
                    loop.call_soon_threadsafe(callback, event)
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Subscriber callback failed: {e}")

        logger.warning(f"INTERRUPT [{source.value}]: {message}")

    def trigger(self, source: InterruptSource, message: str = "", **metadata) -> None:
        """Trigger an interrupt from the async context."""
        event = InterruptEvent(source=source, message=message, metadata=metadata)
        self._last_interrupt = event
        self._interrupt_count += 1

        self._halt_event.set()

        # Notify subscribers
        for callback in self._subscribers:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Subscriber callback failed: {e}")

        logger.warning(f"INTERRUPT [{source.value}]: {message}")

    def clear(self) -> None:
        """Clear the halt event (call after handling interrupt)."""
        self._halt_event.clear()

    def subscribe(self, callback: Callable[[InterruptEvent], None]) -> Callable[[], None]:
        """
        Subscribe to interrupt events.

        Returns an unsubscribe function.
        """
        self._subscribers.append(callback)

        def unsubscribe():
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    async def wait_for_interrupt(self) -> InterruptEvent:
        """
        Wait for an interrupt signal.

        Returns the interrupt event that triggered the wake-up.
        """
        await self._halt_event.wait()
        return self._last_interrupt or InterruptEvent(source=InterruptSource.ERROR, message="Unknown interrupt")

    @asynccontextmanager
    async def state_context(self, new_state: AgentState):
        """
        Context manager for temporarily setting agent state.

        Automatically restores previous state on exit (even if interrupted).
        """
        async with self._state_lock:
            old_state = self._state
            self._state = new_state
            logger.debug(f"State transition: {old_state.value} -> {new_state.value}")

        try:
            yield
        except asyncio.CancelledError:
            # Task was cancelled (likely due to interrupt)
            self._state = AgentState.INTERRUPTED
            raise
        finally:
            async with self._state_lock:
                if self._state == new_state:
                    self._state = old_state
                    logger.debug(f"State restored: {new_state.value} -> {old_state.value}")

    async def set_state(self, new_state: AgentState) -> None:
        """Set agent state explicitly."""
        async with self._state_lock:
            old_state = self._state
            self._state = new_state
            logger.debug(f"State transition: {old_state.value} -> {new_state.value}")


# Global interrupt bus instance
_interrupt_bus: Optional[InterruptBus] = None


def get_interrupt_bus(loop: Optional[asyncio.AbstractEventLoop] = None) -> InterruptBus:
    """Get or create the global interrupt bus instance."""
    global _interrupt_bus
    if _interrupt_bus is None:
        _interrupt_bus = InterruptBus(loop)
    return _interrupt_bus


def create_interrupt_bus(loop: Optional[asyncio.AbstractEventLoop] = None) -> InterruptBus:
    """Create a new interrupt bus instance (for testing)."""
    return InterruptBus(loop)


# Convenience functions for common interrupt sources
async def trigger_panic(message: str = "Panic switch activated") -> None:
    """Trigger panic interrupt."""
    bus = get_interrupt_bus()
    bus.trigger(InterruptSource.PANIC_HOTKEY, message)


async def trigger_voice_bargein(message: str = "Voice barge-in detected") -> None:
    """Trigger voice barge-in interrupt."""
    bus = get_interrupt_bus()
    bus.trigger(InterruptSource.VOICE_BARGEIN, message)


async def trigger_guardrail(message: str = "Guardrail confirmation required") -> None:
    """Trigger guardrail interrupt."""
    bus = get_interrupt_bus()
    bus.trigger(InterruptSource.GUARDRAIL, message)


async def trigger_shutdown(message: str = "Shutdown requested") -> None:
    """Trigger shutdown interrupt."""
    bus = get_interrupt_bus()
    bus.trigger(InterruptSource.SHUTDOWN, message)


if __name__ == "__main__":
    # Quick test
    import sys

    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)

    async def test():
        bus = create_interrupt_bus()
        bus.start()

        print("InterruptBus test - Press Ctrl+Shift+Space to trigger panic")
        print("Waiting for interrupt...")

        try:
            event = await asyncio.wait_for(bus.wait_for_interrupt(), timeout=10.0)
            print(f"Interrupt received: {event.source.value} - {event.message}")
        except asyncio.TimeoutError:
            print("Timeout - no interrupt received")
        finally:
            bus.stop()

    asyncio.run(test())