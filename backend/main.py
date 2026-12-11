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
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        print("[DPI] SetProcessDpiAwareness(2) - Per-monitor DPI awareness enabled")
    except Exception as e:
        print(f"[DPI] Warning: Failed to set DPI awareness: {e}")

import asyncio
import logging
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from backend.config import print_startup_banner, settings, validate_environment
from backend.core.interrupt_bus import AgentState, InterruptBus, InterruptSource
from backend.core.orchestrator import NexoraOrchestrator, get_orchestrator

try:
    from loguru import logger
    LOGURU_AVAILABLE = True
except ImportError:
    LOGURU_AVAILABLE = False
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
    )
    logger = logging.getLogger("nexora")


# ============================================================
# Logging Configuration & Live Ring Buffer
# ============================================================
_server_logs: deque = deque(maxlen=500)
_log_lock = threading.Lock()
_log_seq = 0
_main_loop: Optional[asyncio.AbstractEventLoop] = None
_log_sink_tls = threading.local()


def _record_log_entry(
    ts: float,
    time_str: str,
    level: str,
    module: str,
    function: str,
    line: int,
    message_text: str,
) -> None:
    """Append a structured log record to the ring buffer and schedule WS broadcast."""
    global _log_seq
    if getattr(_log_sink_tls, "active", False):
        return
    _log_sink_tls.active = True
    try:
        with _log_lock:
            _log_seq += 1
            entry = {
                "id": _log_seq,
                "ts": ts,
                "time": time_str,
                "level": level,
                "module": module,
                "function": function,
                "line": line,
                "message": message_text,
            }
            _server_logs.append(entry)

        loop = _main_loop
        if loop is not None and not loop.is_closed() and manager.has_log_subscribers():
            payload = {"type": "server_log", "entry": entry}
            try:
                running = asyncio.get_running_loop()
                if running is loop:
                    loop.create_task(manager.broadcast(payload))
                else:
                    loop.call_soon_threadsafe(lambda p=payload: loop.create_task(manager.broadcast(p)))
            except RuntimeError:
                try:
                    loop.call_soon_threadsafe(lambda p=payload: loop.create_task(manager.broadcast(p)))
                except Exception:
                    pass
    finally:
        _log_sink_tls.active = False


settings.data_path.joinpath("logs").mkdir(exist_ok=True)
if LOGURU_AVAILABLE:
    class _InterceptHandler(logging.Handler):
        """Route stdlib logging (orchestrator, state_machine, perception, etc.) into Loguru."""
        def emit(self, record: logging.LogRecord) -> None:
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno
            frame, depth = logging.currentframe(), 2
            while frame and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back
                depth += 1
            logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())

    def _ws_log_sink(message) -> None:
        rec = message.record
        _record_log_entry(
            ts=rec["time"].timestamp(),
            time_str=rec["time"].strftime("%H:%M:%S.%f")[:-3],
            level=rec["level"].name,
            module=rec["name"] or "",
            function=rec["function"] or "",
            line=int(rec["line"] or 0),
            message_text=rec["message"],
        )

    logger.remove()
    logger.add(
        sys.stdout,
        level=settings.log_level,
        format="<green>{time:HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True,
    )
    logger.add(
        settings.data_path / "logs" / "nexora_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="1 day",
        retention="7 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    )
    logger.add(_ws_log_sink, level="DEBUG")
    logging.basicConfig(handlers=[_InterceptHandler()], level=getattr(logging, settings.log_level, logging.INFO), force=True)
else:
    class _StdlibRingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            _record_log_entry(
                ts=record.created,
                time_str=time.strftime("%H:%M:%S", time.localtime(record.created)) + f".{int((record.created % 1) * 1000):03d}",
                level=record.levelname,
                module=record.name,
                function=record.funcName,
                line=record.lineno,
                message_text=record.getMessage(),
            )
    logging.getLogger().addHandler(_StdlibRingHandler())


# ============================================================
# WebSocket Connection Manager
# ============================================================
class ConnectionManager:
    """Manages active WebSocket connections."""

    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}
        self.connection_metadata: dict[str, dict] = {}

    async def connect(self, websocket: WebSocket, client_id: str, accept: bool = True) -> None:
        if accept:
            await websocket.accept()
        self.active_connections[client_id] = websocket
        self.connection_metadata[client_id] = {
            "connected_at": time.time(),
            "last_ping": time.time(),
            "state": AgentState.IDLE.value,
            "logs_subscribed": False,
            "ui_subscribed": False,
        }
        logger.info(f"Client connected: {client_id} (total: {len(self.active_connections)})")

    def set_subscription(
        self,
        client_id: str,
        logs: Optional[bool] = None,
        ui_events: Optional[bool] = None,
    ) -> None:
        meta = self.connection_metadata.get(client_id)
        if meta is None:
            return
        if logs is not None:
            meta["logs_subscribed"] = bool(logs)
        if ui_events is not None:
            meta["ui_subscribed"] = bool(ui_events)

    def has_ui_subscribers(self) -> bool:
        return any(m.get("ui_subscribed") for m in self.connection_metadata.values())

    def has_log_subscribers(self) -> bool:
        return any(m.get("logs_subscribed") for m in self.connection_metadata.values())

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
        """Broadcast message to matching connected clients."""
        disconnected = []
        msg_type = message.get("type")
        is_log = msg_type == "server_log"
        is_ui_only = msg_type in {"observe_start", "observe_end", "thought_ready", "voice_tts_audio"}
        for client_id, websocket in list(self.active_connections.items()):
            meta = self.connection_metadata.get(client_id, {})
            if is_log and not meta.get("logs_subscribed"):
                continue
            if is_ui_only and not meta.get("ui_subscribed"):
                continue
            try:
                await websocket.send_json(message)
            except Exception as e:
                if not is_log:
                    logger.error(f"Broadcast failed for {client_id}: {e}")
                disconnected.append(client_id)

        for client_id in disconnected:
            if is_log:
                self.active_connections.pop(client_id, None)
                self.connection_metadata.pop(client_id, None)
            else:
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


async def verify_ws_token(websocket: WebSocket) -> tuple[bool, bool]:
    """
    Verify session token from WebSocket query parameter or first auth message.

    Returns:
        Tuple (authorized, already_accepted)
    """
    token = websocket.query_params.get("token")
    if token and token == settings.session_token:
        return True, False

    await websocket.accept()
    try:
        data = await asyncio.wait_for(websocket.receive_json(), timeout=5.0)
        if data.get("type") == "auth" and data.get("token") == settings.session_token:
            return True, True
    except asyncio.TimeoutError:
        pass
    except Exception:
        pass

    return False, True


# ============================================================
# Pydantic Models
# ============================================================
class AgentStateMessage(BaseModel):
    type: str = "state"
    state: str
    timestamp: float = Field(default_factory=time.time)
    metadata: dict = Field(default_factory=dict)


class InterruptMessage(BaseModel):
    type: str = "interrupt"
    source: str
    message: str
    timestamp: float = Field(default_factory=time.time)
    metadata: dict = Field(default_factory=dict)


class PingMessage(BaseModel):
    type: str = "ping"
    timestamp: float = Field(default_factory=time.time)


class PongMessage(BaseModel):
    type: str = "pong"
    timestamp: float = Field(default_factory=time.time)
    server_time: float = Field(default_factory=time.time)


class CommandMessage(BaseModel):
    type: str = "command"
    command: str
    payload: dict = Field(default_factory=dict)
    request_id: str = Field(default_factory=lambda: secrets.token_hex(8))


class ResponseMessage(BaseModel):
    type: str = "response"
    request_id: str
    success: bool
    data: dict | None = None
    error: str | None = None


class TaskExecuteRequest(BaseModel):
    command: str
    payload: dict = Field(default_factory=dict)
    async_mode: bool = False


class ConfirmationDecisionRequest(BaseModel):
    approved: bool


class VaultFieldRequest(BaseModel):
    field_name: str
    value: str
    field_type: str = "text"
    metadata: Optional[Dict[str, Any]] = None


class VectorMemoryRequest(BaseModel):
    text: str
    metadata: Optional[Dict[str, Any]] = None


class MemoryProposalDecisionRequest(BaseModel):
    accepted: bool


class ShadowCaptureRequest(BaseModel):
    label: str
    value: str
    source: str = "manual_fill"


class FormAutofillRequest(BaseModel):
    fields: Optional[List[Dict[str, Any]]] = None
    auto_submit: bool = False


class ScheduleTaskRequest(BaseModel):
    task_id: str
    command: str
    trigger: str = "interval"
    trigger_kwargs: Dict[str, Any] = Field(default_factory=dict)


class VoiceTranscriptRequest(BaseModel):
    text: str
    duration_ms: float = 1000.0


class VoiceSpeakRequest(BaseModel):
    text: str
    play_local: bool = True
    return_audio: bool = False


class VoiceAudioRequest(BaseModel):
    audio_b64: str
    sample_rate: int = 16000
    format: str = "pcm_f32"


class VoiceConfigRequest(BaseModel):
    voice: Optional[str] = None
    speed: Optional[float] = None


class VLMConfigRequest(BaseModel):
    provider: str
    model: Optional[str] = None
    api_key: Optional[str] = None


class RuntimeConfigRequest(BaseModel):
    log_level: Optional[str] = None
    silero_vad_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mouse_move_min_ms: Optional[int] = Field(default=None, ge=50, le=2000)
    mouse_move_max_ms: Optional[int] = Field(default=None, ge=50, le=3000)
    click_hold_ms: Optional[int] = Field(default=None, ge=10, le=500)
    ollama_base_url: Optional[str] = None
    whisper_model_size: Optional[str] = None


class DemoEventRequest(BaseModel):
    action_type: str
    process_name: str
    element_role: str
    element_label: str = ""
    window_title: str = ""
    cursor_pos: List[int] = Field(default_factory=lambda: [0, 0])
    value: Optional[str] = None
    capture_crop: bool = False


class CompileSkillRequest(BaseModel):
    skill_name: Optional[str] = None
    use_llm: bool = False
    save: bool = True


class ReplaySkillRequest(BaseModel):
    params: Dict[str, str] = Field(default_factory=dict)


class SkillProposalDecisionRequest(BaseModel):
    accepted: bool


# ============================================================
# Global Orchestrator & Interrupt Bus Wiring
# ============================================================
_orchestrator_unsubscribe = None


def get_bus() -> InterruptBus:
    return get_orchestrator().interrupt_bus


def setup_orchestrator_subscriptions(orchestrator: NexoraOrchestrator) -> None:
    """Wire orchestrator events and bus state changes to WebSocket broadcasts."""
    global _orchestrator_unsubscribe
    if _orchestrator_unsubscribe is not None:
        _orchestrator_unsubscribe()

    async def on_orch_event(event: Dict[str, Any]) -> None:
        await manager.broadcast(event)

    _orchestrator_unsubscribe = orchestrator.subscribe(on_orch_event)

    async def _pre_observe_overlay_wait() -> None:
        if manager.has_ui_subscribers():
            await asyncio.sleep(0.15)

    orchestrator.set_pre_observe_hook(_pre_observe_overlay_wait)
    orchestrator.set_tts_hooks(
        has_ui_subscribers=manager.has_ui_subscribers,
        tts_broadcaster=manager.broadcast,
    )

    bus = orchestrator.interrupt_bus
    if not getattr(bus, "_nexora_ws_wrapped", False):
        original_set_state = bus.set_state

        async def wrapped_set_state(new_state: AgentState):
            await original_set_state(new_state)
            msg = AgentStateMessage(state=new_state.value)
            await manager.broadcast(msg.model_dump())

        bus.set_state = wrapped_set_state
        bus._nexora_ws_wrapped = True


# ============================================================
# FastAPI Lifespan
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    logger.info("Starting NEXORA daemon...")
    print_startup_banner()

    issues = validate_environment()
    if issues:
        for issue in issues:
            logger.warning(f"Startup issue: {issue}")

    orchestrator = get_orchestrator()
    setup_orchestrator_subscriptions(orchestrator)
    await orchestrator.start()

    logger.info(f"NEXORA daemon started on {settings.host}:{settings.port}")
    logger.info(f"Web console: http://{settings.host}:{settings.port}/")
    logger.info(f"Quick Open:  http://{settings.host}:{settings.port}/#token={settings.session_token}")
    logger.info(f"API docs:    http://{settings.host}:{settings.port}/docs")
    logger.info(f"WebSocket endpoint: ws://{settings.host}:{settings.port}/ws/agent")

    yield

    logger.info("Shutting down NEXORA daemon...")
    await orchestrator.interrupt_bus.set_state(AgentState.SHUTTING_DOWN)
    await orchestrator.shutdown()
    await asyncio.sleep(0.05)
    _main_loop = None
    logger.info("NEXORA daemon stopped")


# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(
    title="NEXORA Desktop Automation Agent",
    description="Autonomous multimodal desktop automation with voice, vision, and local memory",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8765",
        "http://localhost:8765",
        "http://127.0.0.1:1420",
        "http://localhost:1420",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "null",
        "file://",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REST Endpoints
# ============================================================
CONSOLE_HTML_PATH = Path(__file__).resolve().parent / "web" / "console.html"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def web_console():
    """Serve the local interactive NEXORA web console."""
    if not CONSOLE_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="Web console UI not found")
    return HTMLResponse(content=CONSOLE_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    orch = get_orchestrator()
    bus = orch.interrupt_bus
    prov = settings.vlm_provider
    vlm_model = (
        settings.groq_model if prov == "groq"
        else (settings.ollama_vlm_model if prov == "ollama"
              else ("gemini-2.5-flash" if prov == "gemini" else "claude-sonnet-4-20250514"))
    )
    voice_info = orch.voice.tts.engine.get_voice_info()
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "version": "0.2.0",
        "state": bus.state.value,
        "connections": manager.get_connection_count(),
        "interrupts": bus.interrupt_count,
        "cuda_available": settings.cuda_available,
        "active_command": orch._active_command,
        "vault_available": orch.vault is not None,
        "vector_store_available": orch.vector_store is not None,
        "vlm_provider": prov,
        "vlm_model": vlm_model,
        "voice_running": orch.voice.is_running,
        "kokoro_available": voice_info.get("kokoro_available", False),
        "kokoro_onnx_available": voice_info.get("kokoro_onnx_available", False),
        "pyttsx3_available": voice_info.get("pyttsx3_available", False),
        "tts_engine": voice_info.get("engine", "none"),
    }


@app.get("/config")
async def get_config(token: str = Depends(verify_session_token)):
    """Get current configuration (sanitized)."""
    orch = get_orchestrator()
    prov = settings.vlm_provider
    vlm_model = (
        settings.groq_model if prov == "groq"
        else (settings.ollama_vlm_model if prov == "ollama"
              else ("gemini-2.5-flash" if prov == "gemini" else "claude-sonnet-4-20250514"))
    )
    vlm_keys_configured = {
        "groq": bool(settings.groq_api_key and not settings.groq_api_key.startswith("your_")),
        "gemini": bool(settings.gemini_api_key and not settings.gemini_api_key.startswith("your_")),
        "claude": bool(settings.claude_api_key and not settings.claude_api_key.startswith("your_")),
        "ollama": True,
    }
    vlm_configured = vlm_keys_configured.get(prov, False)
    return {
        "host": settings.host,
        "port": settings.port,
        "vlm_provider": prov,
        "vlm_model": vlm_model,
        "vlm_configured": vlm_configured,
        "vlm_keys_configured": vlm_keys_configured,
        "groq_model": settings.groq_model,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_vlm_model": settings.ollama_vlm_model,
        "whisper_model": settings.whisper_model_size,
        "whisper_compute_type": settings.whisper_compute_type,
        "kokoro_voice": settings.kokoro_voice,
        "silero_vad_threshold": settings.silero_vad_threshold,
        "paddle_ocr_lang": settings.paddle_ocr_lang,
        "mouse_move_min_ms": settings.mouse_move_min_ms,
        "mouse_move_max_ms": settings.mouse_move_max_ms,
        "click_hold_ms": settings.click_hold_ms,
        "force_cpu": settings.force_cpu,
        "log_level": settings.log_level,
        "data_dir": settings.data_dir,
        "cuda_available": settings.cuda_available,
        "vram_budget_gb": settings.vram_budget_gb,
        "estimated_vram_usage_gb": settings.estimated_vram_usage_gb,
        "vram_allocations": settings.vram_allocations,
        "voice_running": orch.voice.is_running,
    }


@app.post("/config/vlm")
async def update_vlm_config_endpoint(
    req: VLMConfigRequest,
    token: str = Depends(verify_session_token),
):
    """Update active VLM provider, model, or API key at runtime."""
    try:
        updated = get_orchestrator().configure_vlm(
            provider=req.provider,
            api_key=req.api_key,
            model=req.model,
        )
        return {"success": True, **updated}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/config/runtime")
async def update_runtime_config_endpoint(
    req: RuntimeConfigRequest,
    token: str = Depends(verify_session_token),
):
    """Update runtime logging, execution cadence, and voice threshold parameters."""
    orch = get_orchestrator()
    if req.log_level:
        lvl = req.log_level.upper().strip()
        if lvl not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise HTTPException(status_code=400, detail=f"Unsupported log_level: {req.log_level}")
        settings.log_level = lvl  # type: ignore[assignment]
        logging.getLogger().setLevel(getattr(logging, lvl, logging.INFO))
    if req.silero_vad_threshold is not None:
        settings.silero_vad_threshold = req.silero_vad_threshold
        try:
            if hasattr(orch.voice, "vad") and hasattr(orch.voice.vad, "vad"):
                orch.voice.vad.vad.threshold = req.silero_vad_threshold
        except Exception:
            pass
    if req.mouse_move_min_ms is not None:
        settings.mouse_move_min_ms = req.mouse_move_min_ms
    if req.mouse_move_max_ms is not None:
        settings.mouse_move_max_ms = max(settings.mouse_move_min_ms, req.mouse_move_max_ms)
    if req.click_hold_ms is not None:
        settings.click_hold_ms = req.click_hold_ms
    if req.ollama_base_url:
        settings.ollama_base_url = req.ollama_base_url.strip()
        if orch.vlm_adapter:
            orch.vlm_adapter.ollama_base_url = settings.ollama_base_url
    if req.whisper_model_size:
        allowed_whisper = {"tiny.en", "base.en", "small.en", "medium.en", "large-v3", "distil-large-v3"}
        if req.whisper_model_size not in allowed_whisper:
            raise HTTPException(status_code=400, detail=f"Unsupported whisper_model_size: {req.whisper_model_size}")
        settings.whisper_model_size = req.whisper_model_size  # type: ignore[assignment]
    return {"success": True, "log_level": settings.log_level, "silero_vad_threshold": settings.silero_vad_threshold}


@app.get("/logs/recent")
async def get_recent_logs_endpoint(
    limit: int = Query(default=200, ge=1, le=500),
    level: Optional[str] = Query(default=None),
    token: str = Depends(verify_session_token),
):
    """Return recent buffered backend log entries for the Debug Console."""
    with _log_lock:
        logs = list(_server_logs)
    if level and level.upper() != "ALL":
        lvl = level.upper()
        logs = [entry for entry in logs if entry.get("level") == lvl]
    return {"logs": logs[-limit:], "total": len(_server_logs)}


@app.delete("/logs/recent")
async def clear_recent_logs_endpoint(token: str = Depends(verify_session_token)):
    """Clear the in-memory backend log ring buffer."""
    with _log_lock:
        _server_logs.clear()
    return {"success": True}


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


@app.post("/tasks/execute")
async def execute_task_endpoint(
    req: TaskExecuteRequest,
    token: str = Depends(verify_session_token),
):
    """Execute a natural-language task via NexoraOrchestrator."""
    orch = get_orchestrator()
    if req.async_mode:
        if orch._active_task and not orch._active_task.done():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Task already active: {orch._active_command}",
            )
        asyncio.create_task(orch.execute_command(req.command, payload=req.payload, source="rest"))
        return {"accepted": True, "command": req.command}

    result = await orch.execute_command(req.command, payload=req.payload, source="rest")
    return {"success": result.get("status") not in {"error", "blocked"}, "result": result}


@app.get("/tasks/status")
async def get_task_status_endpoint(token: str = Depends(verify_session_token)):
    """Return full orchestrator status, pending confirmations, and recent history."""
    return get_orchestrator().get_status()


@app.post("/tasks/cancel")
async def cancel_task_endpoint(token: str = Depends(verify_session_token)):
    """Interrupt and cancel the currently running task."""
    cancelled = await get_orchestrator().cancel_active_task("Cancelled via REST API")
    return {"success": True, "cancelled": cancelled}


@app.post("/confirm/{request_id}")
async def confirm_action_endpoint(
    request_id: str,
    decision: ConfirmationDecisionRequest,
    token: str = Depends(verify_session_token),
):
    """Approve or deny a pending guardrail confirmation prompt."""
    resolved = await get_orchestrator().resolve_confirmation(request_id, decision.approved)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Confirmation {request_id} not found or already resolved")
    return {"success": True, "request_id": request_id, "approved": decision.approved}


@app.post("/form/autofill")
async def autofill_form_endpoint(
    req: FormAutofillRequest,
    token: str = Depends(verify_session_token),
):
    """Trigger intelligent form autofill from vault + vector memory."""
    orch = get_orchestrator()
    result = await orch.execute_command(
        "fill out this form",
        payload={"mode": "autofill", "fields": req.fields, "auto_submit": req.auto_submit},
        source="rest",
    )
    return {"success": result.get("status") != "error", "result": result}


@app.post("/perceive")
async def perceive_endpoint(
    prompt: Optional[str] = Query(default=None),
    include_image: bool = Query(default=False),
    token: str = Depends(verify_session_token),
):
    """Run an on-demand perception cycle and return fused SoM elements."""
    perc = await asyncio.to_thread(get_orchestrator().perceive_now, prompt, include_image)
    if manager.get_connection_count() > 0:
        await manager.broadcast({"type": "perceive_result", **perc})
    return perc


@app.get("/vault/fields")
async def get_vault_fields_endpoint(
    include_values: bool = Query(default=False),
    token: str = Depends(verify_session_token),
):
    """List structured vault fields (values masked unless include_values=true)."""
    orch = get_orchestrator()
    if orch.vault is None:
        raise HTTPException(status_code=503, detail="StructuredVault not available")
    all_fields = orch.vault.get_all_fields()
    if include_values:
        return {"fields": all_fields, "stats": orch.vault.get_vault_stats()}
    return {
        "fields": {k: "***" for k in all_fields.keys()},
        "stats": orch.vault.get_vault_stats(),
    }


@app.post("/vault/fields")
async def set_vault_field_endpoint(
    req: VaultFieldRequest,
    token: str = Depends(verify_session_token),
):
    """Store an encrypted field in StructuredVault."""
    orch = get_orchestrator()
    if orch.vault is None:
        raise HTTPException(status_code=503, detail="StructuredVault not available")
    ok = orch.vault.set_field(req.field_name, req.value, field_type=req.field_type, metadata=req.metadata)
    return {"success": ok, "field_name": req.field_name}


@app.delete("/vault/fields/{field_name}")
async def delete_vault_field_endpoint(
    field_name: str,
    token: str = Depends(verify_session_token),
):
    """Delete a field from StructuredVault."""
    orch = get_orchestrator()
    if orch.vault is None:
        raise HTTPException(status_code=503, detail="StructuredVault not available")
    ok = orch.vault.delete_field(field_name)
    return {"success": ok, "field_name": field_name}


@app.post("/vault/memories")
async def add_vector_memory_endpoint(
    req: VectorMemoryRequest,
    token: str = Depends(verify_session_token),
):
    """Store episodic/biographical text in ChromaDB VectorStore."""
    orch = get_orchestrator()
    if orch.vector_store is None:
        raise HTTPException(status_code=503, detail="VectorStore not available")
    memory_id = orch.vector_store.add_memory(req.text, metadata=req.metadata)
    return {"success": True, "memory_id": memory_id}


@app.get("/vault/memories/search")
async def search_vector_memory_endpoint(
    q: str = Query(..., min_length=1),
    n_results: int = Query(default=3, ge=1, le=20),
    token: str = Depends(verify_session_token),
):
    """Semantic search over VectorStore."""
    orch = get_orchestrator()
    if orch.vector_store is None:
        raise HTTPException(status_code=503, detail="VectorStore not available")
    return {"results": orch.vector_store.search(q, n_results=n_results)}


@app.post("/shadow/capture")
async def capture_shadow_fill_endpoint(
    req: ShadowCaptureRequest,
    token: str = Depends(verify_session_token),
):
    """Capture a manual Label -> Typed Value fill event and emit MEMORY_PROPOSAL."""
    orch = get_orchestrator()
    result = orch.record_manual_fill(req.label, req.value, source=req.source)
    return {"captured": result is not None, "details": result}


@app.post("/vault/proposals/{proposal_id}")
async def resolve_memory_proposal_endpoint(
    proposal_id: str,
    decision: MemoryProposalDecisionRequest,
    token: str = Depends(verify_session_token),
):
    """Accept or reject a pending Shadow Learning MEMORY_PROPOSAL."""
    ok = await get_orchestrator().resolve_memory_proposal(proposal_id, decision.accepted)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Memory proposal {proposal_id} not found")
    return {"success": True, "proposal_id": proposal_id, "accepted": decision.accepted}


@app.get("/scheduler/tasks")
async def list_scheduled_tasks_endpoint(token: str = Depends(verify_session_token)):
    """List scheduled background tasks."""
    orch = get_orchestrator()
    return {
        "tasks": [
            {"task_id": tid, "command": orch._scheduled_commands.get(tid)}
            for tid in orch.scheduler.get_registry().list_tasks()
        ]
    }


@app.post("/scheduler/tasks")
async def schedule_task_endpoint(
    req: ScheduleTaskRequest,
    token: str = Depends(verify_session_token),
):
    """Schedule a recurring background command task."""
    orch = get_orchestrator()
    try:
        orch.schedule_command_task(
            task_id=req.task_id,
            command=req.command,
            trigger=req.trigger,
            **req.trigger_kwargs,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"success": True, "task_id": req.task_id, "trigger": req.trigger}


@app.delete("/scheduler/tasks/{task_id}")
async def unschedule_task_endpoint(
    task_id: str,
    token: str = Depends(verify_session_token),
):
    """Remove a scheduled background task."""
    ok = get_orchestrator().unschedule_command_task(task_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Scheduled task {task_id} not found")
    return {"success": True, "task_id": task_id}


@app.post("/voice/transcript")
async def process_voice_transcript_endpoint(
    req: VoiceTranscriptRequest,
    token: str = Depends(verify_session_token),
):
    """Process a voice transcript through filler/backchannel filtering and orchestrator."""
    cleaned = await get_orchestrator().voice.process_transcript(
        req.text, duration_ms=req.duration_ms
    )
    return {"cleaned_text": cleaned, "dispatched": cleaned is not None}


@app.get("/voice/status")
async def get_voice_status_endpoint(token: str = Depends(verify_session_token)):
    """Return voice subsystem status and available TTS voices."""
    orch = get_orchestrator()
    voices = orch.voice.tts.engine.list_voices()
    return {
        **orch.voice.get_status(),
        "voices": voices,
    }


@app.post("/voice/start")
async def start_voice_endpoint(token: str = Depends(verify_session_token)):
    """Start full-duplex local microphone & VAD listening loop."""
    orch = get_orchestrator()
    ok = await orch.voice.start()
    return {"success": ok, "running": orch.voice.is_running, "status": orch.voice.get_status()}


@app.post("/voice/stop")
async def stop_voice_endpoint(token: str = Depends(verify_session_token)):
    """Stop full-duplex local microphone & TTS playback."""
    orch = get_orchestrator()
    await orch.voice.stop()
    return {"success": True, "running": orch.voice.is_running}


@app.post("/voice/speak")
async def speak_voice_endpoint(
    req: VoiceSpeakRequest,
    token: str = Depends(verify_session_token),
):
    """Synthesize speech with Kokoro/pyttsx3 TTS and optionally return WAV audio."""
    orch = get_orchestrator()
    if req.play_local:
        orch.voice.speak(req.text, blocking=False)
    audio_b64 = ""
    if req.return_audio:
        audio_b64 = await orch.voice.synthesize_wav_b64(req.text)
    return {
        "success": True,
        "text": req.text,
        "engine": orch.voice.tts.engine.get_voice_info().get("engine"),
        "audio_wav_b64": audio_b64,
    }


@app.post("/voice/audio")
async def upload_voice_audio_endpoint(
    req: VoiceAudioRequest,
    token: str = Depends(verify_session_token),
):
    """Transcribe browser-captured audio via Faster-Whisper and execute command."""
    res = await get_orchestrator().voice.process_encoded_audio(
        req.audio_b64,
        sample_rate=req.sample_rate,
        audio_format=req.format,
    )
    return {"success": True, **res}


@app.post("/voice/config")
async def configure_voice_endpoint(
    req: VoiceConfigRequest,
    token: str = Depends(verify_session_token),
):
    """Update TTS voice and speech rate."""
    orch = get_orchestrator()
    orch.voice.tts.engine.set_voice(voice=req.voice, speed=req.speed)
    return {"success": True, "voice_info": orch.voice.tts.engine.get_voice_info()}


@app.post("/voice/bargein")
async def bargein_voice_endpoint(token: str = Depends(verify_session_token)):
    """Immediately flush active TTS playback."""
    latency_ms = get_orchestrator().voice.flush_tts("REST manual barge-in")
    return {"success": True, "latency_ms": latency_ms}


@app.post("/shadow/recording/start")
async def start_shadow_recording_endpoint(
    session_id: Optional[str] = Query(default=None),
    token: str = Depends(verify_session_token),
):
    """Start low-overhead Shadow Learning event & crop recording."""
    started_hooks = get_orchestrator().start_shadow_recording(session_id=session_id)
    return {
        "recording": get_orchestrator().event_recorder.is_running,
        "hooks_active": started_hooks,
        "session_id": get_orchestrator().event_recorder.session_id,
    }


@app.post("/shadow/recording/stop")
async def stop_shadow_recording_endpoint(token: str = Depends(verify_session_token)):
    """Stop Shadow Learning event recording and return captured trace."""
    events = get_orchestrator().stop_shadow_recording()
    return {"recording": False, "events_count": len(events), "events": events}


@app.post("/shadow/events")
async def record_shadow_event_endpoint(
    req: DemoEventRequest,
    token: str = Depends(verify_session_token),
):
    """Record a demonstration action event and run repetitive pattern mining."""
    pos = (int(req.cursor_pos[0]), int(req.cursor_pos[1])) if len(req.cursor_pos) >= 2 else (0, 0)
    res = get_orchestrator().record_demonstration_event(
        action_type=req.action_type,
        process_name=req.process_name,
        element_role=req.element_role,
        element_label=req.element_label,
        window_title=req.window_title,
        cursor_pos=pos,
        value=req.value,
        capture_crop=req.capture_crop,
    )
    return res


@app.get("/shadow/skills")
async def list_learned_skills_endpoint(token: str = Depends(verify_session_token)):
    """List accepted/compiled demonstration skills and pending proposals."""
    orch = get_orchestrator()
    return {
        "skills": [s.model_dump() for s in orch.pattern_miner.get_accepted_skills()],
        "pending_proposals": [
            {
                "proposal_id": p.proposal_id,
                "skill_id": p.skill.skill_id,
                "skill_name": p.skill.name,
                "occurrences": p.occurrences,
                "sequence_length": p.sequence_length,
            }
            for p in orch.pattern_miner.get_pending_proposals()
        ],
    }


@app.post("/shadow/skills/compile")
async def compile_shadow_skill_endpoint(
    req: CompileSkillRequest,
    token: str = Depends(verify_session_token),
):
    """Compile the current recorded demonstration trace into a SkillTemplate."""
    try:
        skill = get_orchestrator().compile_trace_to_skill(
            skill_name=req.skill_name, use_llm=req.use_llm, save=req.save
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"success": True, "skill": skill.model_dump()}


@app.post("/shadow/skills/{skill_id}/replay")
async def replay_shadow_skill_endpoint(
    skill_id: str,
    req: ReplaySkillRequest,
    token: str = Depends(verify_session_token),
):
    """Replay a parameterized SkillTemplate with user-supplied arguments."""
    result = await get_orchestrator().replay_skill(skill_id, params=req.params)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error"))
    return result


@app.post("/shadow/skill_proposals/{proposal_id}")
async def resolve_skill_proposal_endpoint(
    proposal_id: str,
    decision: SkillProposalDecisionRequest,
    token: str = Depends(verify_session_token),
):
    """Accept or reject a pending Shadow Learning SKILL_PROPOSAL."""
    orch = get_orchestrator()
    if decision.accepted:
        skill = await orch.resolve_skill_proposal(proposal_id, True)
        if skill is None:
            raise HTTPException(status_code=404, detail=f"Skill proposal {proposal_id} not found")
        return {"success": True, "accepted": True, "skill": skill.model_dump()}
    # Verify rejection against pending proposals
    if proposal_id not in orch.pattern_miner._proposals:
        raise HTTPException(status_code=404, detail=f"Skill proposal {proposal_id} not found")
    await orch.resolve_skill_proposal(proposal_id, False)
    return {"success": True, "accepted": False}


# ============================================================
# WebSocket Endpoint
# ============================================================
@app.websocket("/ws/agent")
async def websocket_agent(websocket: WebSocket):
    """
    Main WebSocket endpoint for agent communication.

    Protocol:
    - Client connects with ?token=<session_token> or sends {"type": "auth", "token": "..."} first
    - Server broadcasts state changes, X-Ray targets, confirmation prompts, memory proposals, and interrupts
    - Client sends commands, confirm_response, memory_proposal_response, voice_transcript, perceive, cancel_task
    - Ping/pong for keepalive
    """
    authorized, already_accepted = await verify_ws_token(websocket)
    if not authorized:
        await websocket.close(code=4001, reason="Authentication failed")
        return

    client_id = secrets.token_hex(8)
    await manager.connect(websocket, client_id, accept=not already_accepted)

    orchestrator = get_orchestrator()
    bus = orchestrator.interrupt_bus
    welcome = {
        "type": "welcome",
        "client_id": client_id,
        "server_time": time.time(),
        "state": bus.state.value,
        "protocol_version": "1.1",
    }
    await websocket.send_json(welcome)

    background_tasks: set[asyncio.Task] = set()

    async def _run_ws_command(cmd: CommandMessage) -> None:
        try:
            result = await orchestrator.execute_command(
                cmd.command, payload=cmd.payload, source="ws"
            )
            response = ResponseMessage(
                request_id=cmd.request_id,
                success=result.get("status") not in {"error", "blocked", "busy"},
                data=result,
                error=result.get("error"),
            )
        except Exception as exc:
            response = ResponseMessage(
                request_id=cmd.request_id,
                success=False,
                error=str(exc),
            )
        await manager.send_personal_message(client_id, response.model_dump())

    try:
        while True:
            try:
                data = await websocket.receive_json()
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"WebSocket receive error: {e}")
                break

            msg_type = data.get("type")

            if msg_type == "auth":
                # Client may still send an initial auth frame even when authenticated via ?token=
                if data.get("token") != settings.session_token:
                    await websocket.close(code=4001, reason="Authentication failed")
                    break

            elif msg_type == "ping":
                pong = PongMessage(server_time=time.time())
                await websocket.send_json(pong.model_dump())

            elif msg_type == "subscribe_telemetry":
                manager.set_subscription(
                    client_id,
                    logs=data.get("logs"),
                    ui_events=data.get("ui_events"),
                )
                meta = manager.connection_metadata.get(client_id, {})
                await websocket.send_json({
                    "type": "telemetry_subscribed",
                    "logs": bool(meta.get("logs_subscribed")),
                    "ui_events": bool(meta.get("ui_subscribed")),
                })

            elif msg_type == "command":
                cmd = CommandMessage(**data)
                task = asyncio.create_task(_run_ws_command(cmd))
                background_tasks.add(task)
                task.add_done_callback(background_tasks.discard)

            elif msg_type == "confirm_response":
                request_id = data.get("request_id", "")
                approved = bool(data.get("approved", False))
                ok = await orchestrator.resolve_confirmation(request_id, approved)
                await websocket.send_json({
                    "type": "confirm_ack",
                    "request_id": request_id,
                    "resolved": ok,
                    "approved": approved,
                })

            elif msg_type == "memory_proposal_response":
                proposal_id = data.get("proposal_id", "")
                accepted = bool(data.get("accepted", False))
                ok = await orchestrator.resolve_memory_proposal(proposal_id, accepted)
                await websocket.send_json({
                    "type": "memory_proposal_ack",
                    "proposal_id": proposal_id,
                    "resolved": ok,
                    "accepted": accepted,
                })

            elif msg_type == "skill_proposal_response":
                proposal_id = data.get("proposal_id", "")
                accepted = bool(data.get("accepted", False))
                skill = await orchestrator.resolve_skill_proposal(proposal_id, accepted)
                await websocket.send_json({
                    "type": "skill_proposal_ack",
                    "proposal_id": proposal_id,
                    "accepted": accepted,
                    "skill_id": skill.skill_id if skill else None,
                })

            elif msg_type == "replay_skill":
                skill_id = data.get("skill_id", "")
                params = data.get("params") or {}
                task = asyncio.create_task(orchestrator.replay_skill(skill_id, params=params))
                background_tasks.add(task)
                task.add_done_callback(background_tasks.discard)

            elif msg_type == "voice_transcript":
                async def _handle_ws_voice_transcript(payload_data: Dict[str, Any]) -> None:
                    cleaned = await orchestrator.voice.process_transcript(
                        payload_data.get("text", ""),
                        duration_ms=float(payload_data.get("duration_ms", 1000.0)),
                    )
                    try:
                        await websocket.send_json({
                            "type": "voice_transcript_ack",
                            "cleaned_text": cleaned,
                            "dispatched": cleaned is not None,
                        })
                    except Exception:
                        pass

                task = asyncio.create_task(_handle_ws_voice_transcript(data))
                background_tasks.add(task)
                task.add_done_callback(background_tasks.discard)

            elif msg_type == "voice_audio":
                async def _handle_ws_voice_audio(payload_data: Dict[str, Any]) -> None:
                    res = await orchestrator.voice.process_encoded_audio(
                        payload_data.get("audio_b64", ""),
                        sample_rate=int(payload_data.get("sample_rate", 16000)),
                        audio_format=str(payload_data.get("format", "pcm_f32")),
                    )
                    try:
                        await websocket.send_json({"type": "voice_audio_ack", **res})
                    except Exception:
                        pass

                task = asyncio.create_task(_handle_ws_voice_audio(data))
                background_tasks.add(task)
                task.add_done_callback(background_tasks.discard)

            elif msg_type == "voice_start":
                ok = await orchestrator.voice.start()
                await websocket.send_json({
                    "type": "voice_status",
                    "status": "listening" if ok else "unavailable",
                    "running": orchestrator.voice.is_running,
                })

            elif msg_type == "voice_stop":
                await orchestrator.voice.stop()
                await websocket.send_json({"type": "voice_status", "status": "stopped", "running": False})

            elif msg_type == "voice_speak":
                text_to_speak = str(data.get("text", ""))
                return_audio = bool(data.get("return_audio", False))
                play_local = data.get("play_local")
                if play_local is None:
                    play_local = not return_audio
                if play_local and text_to_speak:
                    orchestrator.voice.speak(text_to_speak, blocking=False)
                audio_b64 = ""
                if return_audio and text_to_speak:
                    audio_b64 = await orchestrator.voice.synthesize_wav_b64(text_to_speak)
                await websocket.send_json({
                    "type": "voice_tts_audio",
                    "text": text_to_speak,
                    "audio_wav_b64": audio_b64,
                    "audio_base64": audio_b64,
                })

            elif msg_type == "voice_bargein":
                latency_ms = orchestrator.voice.flush_tts("WebSocket barge-in")
                await websocket.send_json({"type": "voice_bargein_ack", "latency_ms": latency_ms})

            elif msg_type == "perceive":
                perc = await asyncio.to_thread(
                    orchestrator.perceive_now,
                    data.get("prompt"),
                    bool(data.get("include_image", False)),
                )
                await websocket.send_json({"type": "perceive_result", **perc})

            elif msg_type == "cancel_task":
                cancelled = await orchestrator.cancel_active_task("WebSocket cancel_task")
                await websocket.send_json({"type": "cancel_ack", "cancelled": cancelled})

            elif msg_type == "state_request":
                state_msg = AgentStateMessage(
                    state=bus.state.value,
                    metadata={"active_command": orchestrator._active_command},
                )
                await websocket.send_json(state_msg.model_dump())

            elif msg_type == "interrupt_clear":
                bus.clear()
                await websocket.send_json({"type": "interrupt_cleared", "timestamp": time.time()})

            else:
                logger.warning(f"Unknown message type: {msg_type}")

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}")
    finally:
        for task in list(background_tasks):
            if not task.done():
                task.cancel()
        manager.disconnect(client_id)


# ============================================================
# Main Entry Point
# ============================================================
def main():
    """Run the FastAPI server with Uvicorn."""
    import uvicorn

    log_config = uvicorn.config.LOGGING_CONFIG
    log_config["formatters"]["access"]["fmt"] = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_config["formatters"]["default"]["fmt"] = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        log_config=log_config,
        log_level=settings.log_level.lower(),
        reload=False,
        workers=1,
    )


if __name__ == "__main__":
    main()
