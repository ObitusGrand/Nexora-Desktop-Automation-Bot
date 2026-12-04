"""
NEXORA Main Entry Point
=======================
FastAPI + WebSocket orchestrator entry point.
Binds strictly to 127.0.0.1:8765 with session token authentication.
"""

# CRITICAL: Set DPI awareness BEFORE importing any GUI libraries
# This must be the very first thing in the file
import ctypes
import sys

if sys.platform == "win32":
    try:
        # SetProcessDpiAwarenessContext: DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        # Value -4 = DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 (Windows 10 1703+)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        print("[DPI] SetProcessDpiAwareness(2) - Per-monitor DPI awareness enabled")
    except Exception as e:
        print(f"[DPI] Warning: Failed to set DPI awareness: {e}")

import asyncio
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from loguru import logger
from pydantic import BaseModel, Field

from backend.config import settings, print_startup_banner, validate_environment
from backend.core.interrupt_bus import (
    InterruptBus,
    InterruptSource,
    AgentState,
    get_interrupt_bus,
    create_interrupt_bus,
)


# ============================================================
# Logging Configuration
# ============================================================
logger.remove()
logger.add(
    sys.stdout,
    level=settings.log_level,
    format="<green>{time:HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    colorize=True,
)

# Also add file logging
settings.data_path.joinpath("logs").mkdir(exist_ok=True)
logger.add(
    settings.data_path / "logs" / "nexora_{time:YYYY-MM-DD}.log",
    level="DEBUG",
    rotation="1 day",
    retention="7 days",
    compression="zip",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
)


# ============================================================
# WebSocket Connection Manager
# ============================================================
class ConnectionManager:
    """Manages active WebSocket connections."""

    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}
        self.connection_metadata: dict[str, dict] = {}

    async def connect(self, websocket: WebSocket, client_id: str) -> None:
        await websocket.accept()
        self.active_connections[client_id] = websocket
        self.connection_metadata[client_id] = {
            "connected_at": time.time(),
            "last_ping": time.time(),
            "state": AgentState.IDLE.value,
        }
        logger.info(f"Client connected: {client_id} (total: {len(self.active_connections)})")

    def disconnect(self, client_id: str) -> None:
        self.active_connections.pop(client_id, None)
        self.connection_metadata.pop(client_id, None)
        logger.info(f"Client disconnected: {client_id} (total: {len(self.active_connections)})")

    async def send_personal_message(self, client_id: str, message: dict) -> bool:
        """Send message to specific client. Returns True if successful."""
        websocket = self.active_connections.get(client_id)
        if websocket:
            try:
                await websocket.send_json(message)
                return True
            except Exception as e:
                logger.error(f"Failed to send to {client_id}: {e}")
                self.disconnect(client_id)
        return False

    async def broadcast(self, message: dict) -> None:
        """Broadcast message to all connected clients."""
        disconnected = []
        for client_id, websocket in self.active_connections.items():
            try:
                await websocket.send_json(message)
            except Exception as e:
                logger.error(f"Broadcast failed for {client_id}: {e}")
                disconnected.append(client_id)

        for client_id in disconnected:
            self.disconnect(client_id)

    def get_connection_count(self) -> int:
        return len(self.active_connections)


manager = ConnectionManager()


# ============================================================
# Authentication
# ============================================================
security = HTTPBearer(auto_error=False)


async def verify_session_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    """Verify session token from Authorization header."""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if credentials.credentials != settings.session_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid session token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return credentials.credentials


async def verify_ws_token(websocket: WebSocket) -> bool:
    """Verify session token from WebSocket query parameter or first message."""
    # Check query parameter first
    token = websocket.query_params.get("token")
    if token and token == settings.session_token:
        return True

    # Otherwise wait for first message with auth
    try:
        # Wait for auth message with timeout
        data = await asyncio.wait_for(websocket.receive_json(), timeout=5.0)
        if data.get("type") == "auth" and data.get("token") == settings.session_token:
            return True
    except asyncio.TimeoutError:
        pass
    except Exception:
        pass

    return False


# ============================================================
# Pydantic Models
# ============================================================
class AgentStateMessage(BaseModel):
    """Agent state transition message."""
    type: str = "state"
    state: str
    timestamp: float = Field(default_factory=time.time)
    metadata: dict = Field(default_factory=dict)


class InterruptMessage(BaseModel):
    """Interrupt event message."""
    type: str = "interrupt"
    source: str
    message: str
    timestamp: float = Field(default_factory=time.time)
    metadata: dict = Field(default_factory=dict)


class PingMessage(BaseModel):
    """Ping/pong message."""
    type: str = "ping"
    timestamp: float = Field(default_factory=time.time)


class PongMessage(BaseModel):
    """Pong response message."""
    type: str = "pong"
    timestamp: float = Field(default_factory=time.time)
    server_time: float = Field(default_factory=time.time)


class CommandMessage(BaseModel):
    """Incoming command message."""
    type: str = "command"
    command: str
    payload: dict = Field(default_factory=dict)
    request_id: str = Field(default_factory=lambda: secrets.token_hex(8))


class ResponseMessage(BaseModel):
    """Response to command."""
    type: str = "response"
    request_id: str
    success: bool
    data: dict | None = None
    error: str | None = None


# ============================================================
# Global Interrupt Bus Integration
# ============================================================
_interrupt_bus: InterruptBus | None = None


def get_bus() -> InterruptBus:
    global _interrupt_bus
    if _interrupt_bus is None:
        _interrupt_bus = create_interrupt_bus()
    return _interrupt_bus


# Subscribe to interrupt bus for WebSocket broadcasting
def setup_interrupt_subscription():
    """Set up interrupt bus subscription for broadcasting."""
    bus = get_bus()

    def on_interrupt(event):
        # Broadcast interrupt to all connected clients
        msg = InterruptMessage(
            source=event.source.value,
            message=event.message,
            timestamp=event.timestamp,
            metadata=event.metadata,
        )
        asyncio.create_task(manager.broadcast(msg.model_dump()))

    bus.subscribe(on_interrupt)

    # Also subscribe to state changes
    async def broadcast_state(state: AgentState):
        msg = AgentStateMessage(state=state.value)
        await manager.broadcast(msg.model_dump())

    original_set_state = bus.set_state

    async def wrapped_set_state(new_state: AgentState):
        await original_set_state(new_state)
        await broadcast_state(new_state)

    bus.set_state = wrapped_set_state


# ============================================================
# FastAPI Lifespan
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global _interrupt_bus

    # Startup
    logger.info("Starting NEXORA daemon...")

    # Print startup banner
    print_startup_banner()

    # Validate environment
    issues = validate_environment()
    if issues:
        for issue in issues:
            logger.warning(f"Startup issue: {issue}")

    # Create and start interrupt bus
    _interrupt_bus = create_interrupt_bus()
    _interrupt_bus.start()
    setup_interrupt_subscription()

    # Set initial state
    await _interrupt_bus.set_state(AgentState.IDLE)

    logger.info(f"NEXORA daemon started on {settings.host}:{settings.port}")
    logger.info(f"WebSocket endpoint: ws://{settings.host}:{settings.port}/ws/agent")

    yield

    # Shutdown
    logger.info("Shutting down NEXORA daemon...")
    await _interrupt_bus.set_state(AgentState.SHUTTING_DOWN)
    _interrupt_bus.trigger(InterruptSource.SHUTDOWN, "Server shutting down")
    await asyncio.sleep(0.1)  # Allow broadcasts to send
    _interrupt_bus.stop()
    logger.info("NEXORA daemon stopped")


# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(
    title="NEXORA Desktop Automation Agent",
    description="Autonomous multimodal desktop automation with voice, vision, and local memory",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS - restricted to localhost only for security
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8765", "http://localhost:8765"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REST Endpoints
# ============================================================
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    bus = get_bus()
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "version": "0.1.0",
        "state": bus.state.value,
        "connections": manager.get_connection_count(),
        "interrupts": bus.interrupt_count,
        "cuda_available": settings.cuda_available,
    }


@app.get("/config")
async def get_config(token: str = Depends(verify_session_token)):
    """Get current configuration (sanitized)."""
    return {
        "host": settings.host,
        "port": settings.port,
        "vlm_provider": settings.vlm_provider,
        "whisper_model": settings.whisper_model_size,
        "cuda_available": settings.cuda_available,
        "vram_budget_gb": settings.vram_budget_gb,
        "estimated_vram_usage_gb": settings.estimated_vram_usage_gb,
    }


@app.post("/interrupt/panic")
async def trigger_panic_endpoint(token: str = Depends(verify_session_token)):
    """Trigger panic interrupt via REST."""
    bus = get_bus()
    bus.trigger(InterruptSource.PANIC_HOTKEY, "REST API panic trigger")
    return {"success": True, "message": "Panic interrupt triggered"}


@app.post("/interrupt/clear")
async def clear_interrupt_endpoint(token: str = Depends(verify_session_token)):
    """Clear the halt event."""
    bus = get_bus()
    bus.clear()
    return {"success": True, "message": "Interrupt cleared"}


# ============================================================
# WebSocket Endpoint
# ============================================================
@app.websocket("/ws/agent")
async def websocket_agent(websocket: WebSocket):
    """
    Main WebSocket endpoint for agent communication.

    Protocol:
    - Client connects with ?token=<session_token> or sends {"type": "auth", "token": "..."} first
    - Server broadcasts state changes and interrupts
    - Client sends commands, receives responses
    - Ping/pong for keepalive
    """
    # Verify authentication
    if not await verify_ws_token(websocket):
        await websocket.close(code=4001, reason="Authentication failed")
        return

    # Generate client ID
    client_id = secrets.token_hex(8)
    await manager.connect(websocket, client_id)

    # Send welcome message
    bus = get_bus()
    welcome = {
        "type": "welcome",
        "client_id": client_id,
        "server_time": time.time(),
        "state": bus.state.value,
        "protocol_version": "1.0",
    }
    await websocket.send_json(welcome)

    try:
        while True:
            # Receive message
            try:
                data = await websocket.receive_json()
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"WebSocket receive error: {e}")
                break

            # Handle message
            msg_type = data.get("type")

            if msg_type == "ping":
                # Respond with pong
                pong = PongMessage(server_time=time.time())
                await websocket.send_json(pong.model_dump())

            elif msg_type == "command":
                # Process command (placeholder for Phase 2+)
                cmd = CommandMessage(**data)
                response = ResponseMessage(
                    request_id=cmd.request_id,
                    success=True,
                    data={"echo": cmd.command, "payload": cmd.payload},
                )
                await websocket.send_json(response.model_dump())

            elif msg_type == "state_request":
                # Request current state
                state_msg = AgentStateMessage(state=bus.state.value)
                await websocket.send_json(state_msg.model_dump())

            elif msg_type == "interrupt_clear":
                # Clear interrupt
                bus.clear()
                await websocket.send_json({"type": "interrupt_cleared", "timestamp": time.time()})

            else:
                logger.warning(f"Unknown message type: {msg_type}")

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}")
    finally:
        manager.disconnect(client_id)


# ============================================================
# Main Entry Point
# ============================================================
def main():
    """Run the FastAPI server with Uvicorn."""
    import uvicorn

    # Configure uvicorn logging
    log_config = uvicorn.config.LOGGING_CONFIG
    log_config["formatters"]["access"]["fmt"] = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_config["formatters"]["default"]["fmt"] = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        log_config=log_config,
        log_level=settings.log_level.lower(),
        reload=False,  # Disable reload for production
        workers=1,     # Single worker for WebSocket state consistency
    )


if __name__ == "__main__":
    main()