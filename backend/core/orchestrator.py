"""
NEXORA Master Automation Orchestrator (Phase 7)
===============================================
Integrates all 6 Nexora subsystems into an end-to-end autonomous workflow:
1. Core Safety & Routing: InterruptBus, Guardrails, ExecutionRouter
2. Action Execution & Reasoning: StateMachine, VLMAdapter, Mouse/Keyboard, OSCommands, BrowserGhost
3. Memory Vault & Form Autofill: StructuredVault, VectorStore, FormMapper
4. Full-Duplex Voice Pipeline: VoiceController (AudioStream, SileroVAD, Faster-Whisper, TTSStreamer)
5. Multimodal Perception: PerceptionPipeline (ScreenCapture, UIATree, OmniParser, Fusion, SoM)
6. Shadow Learning & Background Tasks: ShadowLearningPipeline, ShadowLearningScheduler
"""

import asyncio
import inspect
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend.config import settings
from backend.core.guardrails import Guardrails, RiskLevel
from backend.core.interrupt_bus import AgentState as BusAgentState
from backend.core.interrupt_bus import InterruptBus, InterruptEvent, InterruptSource, create_interrupt_bus
from backend.core.state_machine import StateMachine
from backend.core.vlm_adapter import VLMAdapter
from backend.execution.bezier_mouse import MouseController
from backend.execution.browser_ghost import BrowserGhost
from backend.execution.keyboard_controller import KeyboardController
from backend.execution.os_commands import OSCommandExecutor
from backend.execution.router import ExecutionChannel, ExecutionRouter
from backend.memory_vault.form_mapper import FormMapper
from backend.perception.perception_pipeline import PerceptionPipeline
from backend.perception.screen_capture import DPIAwareness
from backend.shadow_learning.event_recorder import EventRecorder, RecordedEvent
from backend.shadow_learning.pattern_miner import PatternMiner, SKILL_PROPOSAL
from backend.shadow_learning.shadow_pipeline import MEMORY_PROPOSAL, ShadowLearningPipeline
from backend.shadow_learning.task_scheduler import ShadowLearningScheduler
from backend.shadow_learning.trace_abstractor import SkillTemplate, TraceAbstractor
from backend.voice.voice_pipeline import VoiceController

logger = logging.getLogger(__name__)


@dataclass
class PendingConfirmation:
    """Tracks an active guardrail confirmation awaiting user Y/N response."""
    request_id: str
    payload: Dict[str, Any]
    future: asyncio.Future
    created_at: float = field(default_factory=time.time)


class NexoraOrchestrator:
    """
    Master orchestrator connecting Perception, Reasoning, Execution,
    Memory Vault, Voice, Shadow Learning, and Safety Guardrails.
    """

    FORM_AUTOFILL_PATTERNS = (
        "fill out this form",
        "fill out the form",
        "fill this form",
        "fill the form",
        "fill out form",
        "fill form",
        "autofill",
        "auto-fill",
        "auto fill",
        "complete this form",
        "complete the form",
    )

    COMPOUND_MARKERS = (" then ", " and then ", ", then ", " after ", ";", " next ", " followed by ", " -> ")
    CHAINED_VERB_RE = re.compile(
        r"(?:,|\band\b|&)\s*(?:open|launch|start|run|close|input|type|write|enter|press|click|tap|select|scroll|navigate|go|search|find|fill|copy|paste|calculate|compute|wait|submit|save|send|check|clear)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        interrupt_bus: Optional[InterruptBus] = None,
        guardrails: Optional[Guardrails] = None,
        router: Optional[ExecutionRouter] = None,
        os_commands: Optional[OSCommandExecutor] = None,
        mouse: Optional[MouseController] = None,
        keyboard: Optional[KeyboardController] = None,
        browser_ghost: Optional[BrowserGhost] = None,
        perception_pipeline: Optional[PerceptionPipeline] = None,
        vlm_adapter: Optional[VLMAdapter] = None,
        vault: Any = None,
        vector_store: Any = None,
        form_mapper: Optional[FormMapper] = None,
        voice_controller: Optional[VoiceController] = None,
        shadow_pipeline: Optional[ShadowLearningPipeline] = None,
        scheduler: Optional[ShadowLearningScheduler] = None,
        event_recorder: Optional[EventRecorder] = None,
        trace_abstractor: Optional[TraceAbstractor] = None,
        pattern_miner: Optional[PatternMiner] = None,
        state_machine: Optional[StateMachine] = None,
        confirmation_timeout_s: float = 120.0,
        pre_observe_hook: Optional[Callable[[], Any]] = None,
    ):
        self.interrupt_bus = interrupt_bus or create_interrupt_bus()
        self.guardrails = guardrails or Guardrails()
        self.router = router or ExecutionRouter()
        self.os_commands = os_commands or OSCommandExecutor()
        self.mouse = mouse or MouseController()
        self.keyboard = keyboard or KeyboardController()
        self.browser_ghost = browser_ghost or BrowserGhost()
        self.confirmation_timeout_s = confirmation_timeout_s

        # Perception pipeline
        if perception_pipeline is not None:
            self.perception = perception_pipeline
        else:
            DPIAwareness.initialize()
            self.perception = PerceptionPipeline(
                use_vision=True,
                use_uia=True,
                use_vlm=False,
                icon_model_path=settings.omniparser_icon_det_model,
                ocr_lang=settings.paddle_ocr_lang,
                vlm_provider=settings.vlm_provider,
                use_gpu=settings.cuda_available,
            )

        # VLM adapter configured from settings
        self.vlm_adapter = vlm_adapter or VLMAdapter(
            provider=settings.vlm_provider,
            groq_model=settings.groq_model,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_vlm_model,
        )

        # Memory Vault (Phase 3)
        self.vault = vault
        if self.vault is None:
            try:
                from backend.memory_vault.structured_db import StructuredVault
                vault_db = settings.data_path / "vault" / "nexora_vault.db"
                self.vault = StructuredVault(db_path=str(vault_db))
            except Exception as e:
                logger.warning(f"StructuredVault unavailable: {e}")

        self.vector_store = vector_store
        if self.vector_store is None:
            try:
                from backend.memory_vault.vector_store import VectorStore
                chroma_dir = settings.data_path / "vault" / "chroma_db"
                self.vector_store = VectorStore(persist_path=str(chroma_dir))
            except Exception as e:
                logger.warning(f"VectorStore unavailable: {e}")

        if form_mapper is not None:
            self.form_mapper = form_mapper
        elif self.vault is not None:
            self.form_mapper = FormMapper(vault=self.vault)
        else:
            self.form_mapper = None

        # Shadow learning & Scheduler (Phase 6)
        if shadow_pipeline is not None:
            self.shadow_pipeline = shadow_pipeline
        elif self.vault is not None and self.form_mapper is not None:
            patterns_path = settings.data_path / "vault" / "shadow_patterns.json"
            self.shadow_pipeline = ShadowLearningPipeline(
                vault=self.vault,
                mapper=self.form_mapper,
                auto_save=False,
                storage_path=str(patterns_path),
            )
        else:
            self.shadow_pipeline = None

        if self.shadow_pipeline is not None:
            self.shadow_pipeline.set_proposal_callback(self._on_memory_proposal)

        self.scheduler = scheduler or ShadowLearningScheduler()

        # Phase 4 Demonstration Learning (EventRecorder + TraceAbstractor + PatternMiner)
        skills_dir = settings.data_path / "skills"
        recordings_dir = settings.data_path / "recordings"
        self.trace_abstractor = trace_abstractor or TraceAbstractor(skills_dir=str(skills_dir))
        self.pattern_miner = pattern_miner or PatternMiner(
            abstractor=self.trace_abstractor,
            on_proposal=self._on_skill_proposal,
        )
        if self.pattern_miner.on_proposal is None:
            self.pattern_miner.set_proposal_callback(self._on_skill_proposal)

        self.event_recorder = event_recorder or EventRecorder(
            recordings_dir=str(recordings_dir),
            screen_capture=getattr(self.perception, "screen_capture", None),
            on_event=self._on_demonstration_event,
        )
        if self.event_recorder.on_event is None:
            self.event_recorder.on_event = self._on_demonstration_event
        self._last_mined_skill_proposal: Optional[SKILL_PROPOSAL] = None

        # Voice Controller (Phase 4)
        self.voice = voice_controller or VoiceController(
            interrupt_bus=self.interrupt_bus,
            on_command=self._on_voice_command,
            on_event=self._emit_event_sync_or_async,
        )

        # State Machine (Phase 2 + integrated pipelines)
        self.state_machine = state_machine or StateMachine(
            vlm_provider=settings.vlm_provider,
            perception_pipeline=self.perception,
            vlm_adapter=self.vlm_adapter,
            guardrails=self.guardrails,
            router=self.router,
            mouse=self.mouse,
            keyboard=self.keyboard,
            os_commands=self.os_commands,
            browser_ghost=self.browser_ghost,
            form_mapper=self.form_mapper,
            vector_store=self.vector_store,
            shadow_pipeline=self.shadow_pipeline,
            interrupt_bus=self.interrupt_bus,
            on_event=self._emit_event,
            confirmation_handler=self._handle_confirmation_request,
            pre_observe_hook=pre_observe_hook,
        )

        # Runtime state
        self._started = False
        self._shutting_down = False
        self._subscribers: List[Callable[[Dict[str, Any]], Any]] = []
        self._pending_confirmations: Dict[str, PendingConfirmation] = {}
        self._pending_submit_actions: Dict[str, Dict[str, Any]] = {}
        self._has_ui_subscribers: Optional[Callable[[], bool]] = None
        self._tts_broadcaster: Optional[Callable[[Dict[str, Any]], Any]] = None
        self._active_task: Optional[asyncio.Task] = None
        self._active_command: Optional[str] = None
        self._task_history: List[Dict[str, Any]] = []
        self._scheduled_commands: Dict[str, str] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._interrupt_unsubscribe: Optional[Callable[[], None]] = None

    def set_pre_observe_hook(self, hook: Optional[Callable[[], Any]]) -> None:
        """Attach a pre-observe hook (e.g., to let desktop overlay hide before capture)."""
        self.state_machine._pre_observe_hook = hook

    def set_tts_hooks(
        self,
        has_ui_subscribers: Optional[Callable[[], bool]] = None,
        tts_broadcaster: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> None:
        """Attach optional UI-subscriber check and async TTS audio broadcaster."""
        self._has_ui_subscribers = has_ui_subscribers
        self._tts_broadcaster = tts_broadcaster

    def subscribe(self, callback: Callable[[Dict[str, Any]], Any]) -> Callable[[], None]:
        """Subscribe to orchestrator lifecycle/UI events."""
        self._subscribers.append(callback)

        def unsubscribe() -> None:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    async def _emit_event(self, event: Dict[str, Any]) -> None:
        """Broadcast an event dictionary to all registered subscribers."""
        for cb in list(self._subscribers):
            try:
                res = cb(event)
                if inspect.isawaitable(res):
                    await res
            except Exception as e:
                logger.debug(f"Orchestrator subscriber error: {e}")

    def _emit_event_sync_or_async(self, event: Dict[str, Any]) -> None:
        """Bridge sync or async event producers onto the event loop thread-safely."""
        try:
            running = asyncio.get_running_loop()
            running.create_task(self._emit_event(event))
        except RuntimeError:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(
                    lambda ev=event: self._loop.create_task(self._emit_event(ev))
                )

    def _on_memory_proposal(self, proposal: MEMORY_PROPOSAL) -> None:
        """Forward ShadowLearningPipeline MEMORY_PROPOSAL events to subscribers."""
        self._emit_event_sync_or_async({
            "type": "memory_proposal",
            "proposal_id": proposal.proposal_id,
            "key": proposal.key,
            "value": proposal.value,
            "confidence": proposal.confidence,
            "source_field": proposal.source_field,
            "status": proposal.status,
            "timestamp": proposal.timestamp,
        })

    def _on_demonstration_event(self, event: RecordedEvent) -> None:
        """Feed captured demonstration events into PatternMiner."""
        proposal = self.pattern_miner.observe_event(event)
        if proposal is not None:
            self._last_mined_skill_proposal = proposal

    def _on_skill_proposal(self, proposal: SKILL_PROPOSAL) -> None:
        """Broadcast mined SKILL_PROPOSAL events to subscribers."""
        self._emit_event_sync_or_async({
            "type": "skill_proposal",
            "proposal_id": proposal.proposal_id,
            "skill_id": proposal.skill.skill_id,
            "skill_name": proposal.skill.name,
            "description": proposal.skill.description,
            "process_name": proposal.process_name,
            "occurrences": proposal.occurrences,
            "sequence_length": proposal.sequence_length,
            "parameters": [p.model_dump() for p in proposal.skill.parameters],
            "timestamp": proposal.timestamp,
        })

    def _on_interrupt(self, event: InterruptEvent) -> None:
        """Handle InterruptBus events: fail pending confirmations and cancel running tasks."""
        for req_id, pending in list(self._pending_confirmations.items()):
            if not pending.future.done():
                pending.future.set_result(False)

        if self._active_task and not self._active_task.done():
            self._active_task.cancel()

        self._emit_event_sync_or_async({
            "type": "interrupt",
            "source": event.source.value,
            "message": event.message,
            "timestamp": event.timestamp,
            "metadata": event.metadata,
        })

    async def start(self) -> None:
        """Start the orchestrator, interrupt bus, and background scheduler."""
        if self._started:
            return
        self._shutting_down = False
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        self.interrupt_bus.start()
        self._interrupt_unsubscribe = self.interrupt_bus.subscribe(self._on_interrupt)
        await self.interrupt_bus.set_state(BusAgentState.IDLE)

        if not self.scheduler._started:
            self.scheduler.start()

        # Preload persisted demonstration skills
        for skill in self.trace_abstractor.load_skills():
            self.pattern_miner._accepted_skills[skill.skill_id] = skill

        self._started = True
        logger.info("NexoraOrchestrator started")

    async def shutdown(self) -> None:
        """Gracefully shut down all subsystems."""
        self._shutting_down = True
        await self.cancel_active_task("Server shutting down")

        for pending in list(self._pending_confirmations.values()):
            if not pending.future.done():
                pending.future.set_result(False)
        self._pending_confirmations.clear()

        await self.voice.stop()

        if self.event_recorder and self.event_recorder.is_running:
            self.event_recorder.stop()

        if self.browser_ghost and self.browser_ghost._connected:
            await self.browser_ghost.disconnect()

        if self.scheduler and self.scheduler._started:
            self.scheduler.stop()

        if self.perception:
            self.perception.close()

        if self._interrupt_unsubscribe:
            self._interrupt_unsubscribe()
            self._interrupt_unsubscribe = None

        self.interrupt_bus.trigger(InterruptSource.SHUTDOWN, "Orchestrator shutting down")
        self.interrupt_bus.stop()
        self._started = False
        logger.info("NexoraOrchestrator stopped")

    async def _on_voice_command(self, clean_text: str, meta: Dict[str, Any]) -> None:
        """Dispatch clean voice transcripts into task execution."""
        await self.execute_command(clean_text, payload={**meta, "speak_result": True}, source="voice")

    async def _handle_confirmation_request(self, payload: Dict[str, Any]) -> bool:
        """Pause task execution until the user approves/denies via UI or API."""
        request_id = payload.get("request_id") or f"conf_{secrets.token_hex(6)}"
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        pending = PendingConfirmation(request_id=request_id, payload=payload, future=future)
        self._pending_confirmations[request_id] = pending

        await self._emit_event({
            "type": "confirm_required",
            "request_id": request_id,
            "risk_level": payload.get("risk_level", "confirm"),
            "guardrail_reason": payload.get("guardrail_reason") or payload.get("reason", ""),
            "timestamp": time.time(),
            **payload,
        })

        try:
            approved = await asyncio.wait_for(future, timeout=self.confirmation_timeout_s)
            return bool(approved)
        except asyncio.TimeoutError:
            logger.warning(f"Confirmation {request_id} timed out")
            await self._emit_event({
                "type": "confirm_resolved",
                "request_id": request_id,
                "approved": False,
                "reason": "timeout",
            })
            return False
        finally:
            self._pending_confirmations.pop(request_id, None)

    async def resolve_confirmation(self, request_id: str, approved: bool) -> bool:
        """Resolve a pending guardrail confirmation request or deferred form submission."""
        pending = self._pending_confirmations.get(request_id)
        if pending and not pending.future.done():
            pending.future.set_result(approved)
            await self._emit_event({
                "type": "confirm_resolved",
                "request_id": request_id,
                "approved": approved,
                "timestamp": time.time(),
            })
            return True

        submit_req = self._pending_submit_actions.pop(request_id, None)
        if submit_req is None:
            return False

        clicked = False
        if approved:
            try:
                selector = submit_req.get("selector")
                center = submit_req.get("center")
                if selector and self.browser_ghost and self.browser_ghost._connected:
                    clicked = bool(await self.browser_ghost.click(selector))
                elif center and len(center) >= 2:
                    self.mouse.click_at(int(center[0]), int(center[1]))
                    clicked = True
            except Exception as e:
                logger.warning(f"Deferred form submit failed: {e}")

        await self._emit_event({
            "type": "confirm_resolved",
            "request_id": request_id,
            "approved": approved,
            "action_type": "submit",
            "target_label": submit_req.get("target_label", "Submit"),
            "executed": clicked,
            "timestamp": time.time(),
        })
        await self._emit_event({
            "type": "step_complete",
            "iteration": 1,
            "action": "submit",
            "success": bool(clicked or not approved),
            "verified": True,
            "details": "Submitted form after user approval." if approved else "Form submission cancelled by user.",
        })
        return True

    def get_pending_confirmations(self) -> List[Dict[str, Any]]:
        """List all open confirmation prompts."""
        items = [
            {
                "request_id": p.request_id,
                "created_at": p.created_at,
                **p.payload,
            }
            for p in self._pending_confirmations.values()
        ]
        for req_id, payload in self._pending_submit_actions.items():
            items.append({
                "request_id": req_id,
                "created_at": payload.get("created_at", time.time()),
                **payload,
            })
        return items

    @staticmethod
    def _clean_command_text(command: str) -> str:
        """Normalize incoming command text by stripping wake prefixes and trailing sentence punctuation."""
        text = re.sub(r"^\s*(?:hey\s+)?nexora[,:\s]+", "", str(command or "").strip(), flags=re.IGNORECASE)
        text = re.sub(r"[.!?]+$", "", text.strip()).strip()
        return text

    def _is_form_autofill_command(self, command: str, payload: Dict[str, Any]) -> bool:
        if payload.get("mode") == "autofill":
            return True
        cleaned = self._clean_command_text(command).lower()
        # Any external navigation ("open url/chrome and ...") goes through StateMachine first
        has_external_nav = bool(
            re.search(r"\b(?:open|launch|go\s+to|navigate\s+to|visit)\b|https?://", cleaned)
        )
        if has_external_nav:
            return False
        if any(pat in cleaned for pat in self.FORM_AUTOFILL_PATTERNS):
            return True
        if re.search(
            r"\b(?:fill(?:\s+out)?|complete|populate|submit)\b.*\b(?:form|fields?)\b",
            cleaned,
        ):
            return True
        return False

    CHAIN_SPLIT_RE = re.compile(
        r"\s*(?:;|->|,\s*then\s+|\s+and\s+then\s+|\s+then\s+|\s+followed\s+by\s+|\s+next\s+"
        r"|(?:,|\band\b|&)\s+(?=(?:open|launch|start|run|input|type|write|enter|press|hit|wait|sleep|go\s+to|navigate|visit)\b))\s*",
        re.IGNORECASE,
    )

    def _is_pure_direct_os_command(self, command: str) -> bool:
        lower = command.lower().strip()
        if any(marker in lower for marker in self.COMPOUND_MARKERS):
            return False
        if self.CHAINED_VERB_RE.search(lower):
            return False
        return True

    def _try_parse_deterministic_chain(self, command: str) -> Optional[List[Dict[str, Any]]]:
        """
        Parse simple chained OS/URL/keyboard commands into deterministic steps
        so they execute with 0 LLM tokens. Returns None if any clause needs visual UI.
        """
        command = self._clean_command_text(command)
        if self._is_pure_direct_os_command(command):
            return None

        raw_clauses = [c.strip() for c in self.CHAIN_SPLIT_RE.split(command.strip()) if c and c.strip()]
        if len(raw_clauses) < 2:
            return None

        steps: List[Dict[str, Any]] = []
        app_patterns = ExecutionRouter.APP_PATTERNS
        folder_patterns = ExecutionRouter.FOLDER_PATTERNS
        site_patterns = ExecutionRouter.SITE_PATTERNS

        for clause in raw_clauses:
            low = clause.lower().strip()
            # Strip trailing tab/browser modifiers like "in new tab" / "in a new tab" / "in browser"
            low_clean = re.sub(r"\s+in\s+(?:a\s+)?(?:new\s+tab|the\s+browser|browser|chrome|edge|firefox)$", "", low).strip()

            # Wait / sleep
            m_wait = re.match(r"^(?:wait|sleep)\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?$", low)
            if m_wait:
                steps.append({"action": "wait", "value": min(10.0, float(m_wait.group(1)))})
                continue

            # Press single key
            m_key = re.match(
                r"^(?:press|hit)\s+(?:the\s+)?(enter|return|tab|escape|esc|backspace|space|delete|up|down|left|right)(?:\s+key)?$",
                low,
            )
            if m_key:
                k = m_key.group(1)
                k = {"return": "enter", "esc": "escape"}.get(k, k)
                steps.append({"action": "press_key", "value": k})
                continue

            # Open URL
            clause_clean = re.sub(r"\s+in\s+(?:a\s+)?(?:new\s+tab|the\s+browser|browser|chrome|edge|firefox)$", "", clause.strip(), flags=re.IGNORECASE).strip()
            m_url = re.match(
                r"^(?:please\s+)?(?:open|go\s+to|navigate\s+to|visit)\s+(https?://\S+|www\.\S+|\S+\.(?:com|org|net|io|edu|gov|dev|ai|co|in|uk|app|xyz)(?:/\S*)?)$",
                clause_clean,
                re.IGNORECASE,
            )
            if m_url:
                steps.append({"action": "open_url", "value": m_url.group(1)})
                continue

            # Open folder / site / app
            m_open = re.match(r"^(?:please\s+)?(?:open|launch|start|run|show)\s+(?:my\s+|the\s+)?(.+?)(?:\s+app|\s+application|\s+folder|\s+website|\s+site)?$", low_clean)
            if m_open:
                target = m_open.group(1).strip()
                if target in folder_patterns:
                    steps.append({"action": "open_folder", "value": folder_patterns[target]})
                    continue
                if target in site_patterns:
                    steps.append({"action": "open_url", "value": site_patterns[target]})
                    continue
                if target in app_patterns:
                    steps.append({"action": "open_app", "value": app_patterns[target]})
                    continue
                return None

            # Type / input directly into currently active app (skip if targeting a specific UI field)
            m_type = re.match(r"^(?:input|type|write|enter)\s+(.+)$", clause.strip(), re.IGNORECASE)
            if m_type:
                if re.search(r"\b(?:in|into|on)\s+(?:the\s+)?[\w\s]{1,25}\b(?:field|box|input|bar|area)\b", low):
                    return None
                val = m_type.group(1).strip()
                if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                    val = val[1:-1]
                steps.append({"action": "type", "value": val})
                continue

            # Unknown / visual clause -> let StateMachine + VLM handle the full command
            return None

        return steps

    async def _emit_guardrail_blocked(
        self,
        command: str,
        action_type: str,
        reason: str,
        task_id: str,
    ) -> None:
        """Broadcast a dedicated guardrail_blocked event for UI alerting."""
        await self._emit_event({
            "type": "guardrail_blocked",
            "task_id": task_id,
            "action_type": action_type,
            "command": command,
            "reason": reason,
            "guardrail_reason": reason,
            "risk_level": "blocked",
            "timestamp": time.time(),
        })

    async def _execute_deterministic_chain(self, task_id: str, command: str, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Execute a validated deterministic multi-step chain with 0 LLM calls."""
        await self.interrupt_bus.set_state(BusAgentState.ACTING)
        executed: List[Dict[str, Any]] = []
        total = len(steps)

        for idx, step in enumerate(steps):
            if self.interrupt_bus.is_halted:
                return {"task_id": task_id, "status": "interrupted", "command": command, "details": executed}

            act = step["action"]
            val = step["value"]
            assessment = self.guardrails.assess_action(action_type=act, value=str(val))
            if assessment.level == RiskLevel.BLOCKED:
                await self._emit_guardrail_blocked(command, act, assessment.reason, task_id)
                return {
                    "task_id": task_id,
                    "status": "blocked",
                    "command": command,
                    "guardrail_reason": assessment.reason,
                    "message": assessment.reason,
                }

            ok = True
            if act == "open_app":
                ok = bool(self.os_commands.launch_app(val))
            elif act == "open_folder":
                ok = bool(self.os_commands.open_folder(val))
            elif act == "open_url":
                ok = bool(self.os_commands.open_url(val))
            elif act == "type":
                self.keyboard.type_text(str(val), clear_field=False)
            elif act == "press_key":
                self.keyboard.press_key(str(val))
            elif act == "wait":
                await asyncio.sleep(float(val))

            executed.append({"step": idx + 1, "action": act, "value": val, "success": ok})
            await self._emit_event({
                "type": "step_complete",
                "iteration": idx + 1,
                "action": act,
                "success": ok,
                "verified": ok,
                "details": f"direct_chain: {act}({val})",
            })
            if not ok:
                return {
                    "task_id": task_id,
                    "status": "error",
                    "command": command,
                    "channel": "direct_chain",
                    "error": f"Step {idx + 1} failed: {act}({val})",
                    "details": executed,
                }

            # Allow newly launched window to focus before subsequent keyboard steps
            if act in {"open_app", "open_folder", "open_url"} and idx + 1 < total:
                if any(s["action"] in {"type", "press_key"} for s in steps[idx + 1:]):
                    await asyncio.sleep(0.65)

        return {
            "task_id": task_id,
            "status": "complete",
            "command": command,
            "channel": "direct_chain",
            "reason": f"Executed {len(executed)}-step deterministic chain (0 LLM tokens)",
            "message": f"Completed {len(executed)} step(s) for '{command}'.",
            "details": executed,
        }

    async def execute_command(
        self,
        command: str,
        payload: Optional[Dict[str, Any]] = None,
        source: str = "api",
    ) -> Dict[str, Any]:
        """
        Execute a natural-language command through the unified pipeline.
        """
        payload = payload or {}
        if self._shutting_down:
            return {"status": "error", "error": "Orchestrator is shutting down", "command": command}

        if self._active_task and not self._active_task.done():
            return {
                "status": "busy",
                "error": f"Another task is already running: {self._active_command}",
                "active_command": self._active_command,
            }

        # Clear any prior non-shutdown interrupt before starting a new explicit command
        if self.interrupt_bus.is_halted:
            self.interrupt_bus.clear()

        self._active_command = command
        task_id = f"task_{secrets.token_hex(6)}"
        started_at = time.time()

        await self._emit_event({
            "type": "task_started",
            "task_id": task_id,
            "command": command,
            "source": source,
            "timestamp": started_at,
        })

        async def _run() -> Dict[str, Any]:
            cleaned_command = self._clean_command_text(command) or command

            # Check guardrails at top-level command string
            top_action = cleaned_command.split()[0] if cleaned_command.split() else "command"
            top_risk = self.guardrails.assess_action(action_type=top_action, value=cleaned_command)
            if top_risk.level == RiskLevel.BLOCKED:
                await self._emit_guardrail_blocked(command, top_action, top_risk.reason, task_id)
                return {
                    "status": "blocked",
                    "task_id": task_id,
                    "command": command,
                    "guardrail_reason": top_risk.reason,
                    "message": top_risk.reason,
                }

            # 1. Intelligent Form Autofill fast-path
            if self._is_form_autofill_command(cleaned_command, payload):
                await self.interrupt_bus.set_state(BusAgentState.ACTING)
                autofill_result = await self.state_machine.execute_form_autofill(
                    custom_fields=payload.get("fields"),
                    auto_submit=bool(payload.get("auto_submit", False)),
                )
                confirm_req = autofill_result.get("confirm_request")
                if isinstance(confirm_req, dict) and confirm_req.get("request_id"):
                    self._pending_submit_actions[confirm_req["request_id"]] = {
                        "created_at": time.time(),
                        **confirm_req,
                    }
                return {
                    "task_id": task_id,
                    "command": command,
                    "channel": "form_autofill",
                    **autofill_result,
                }

            # 2. Direct OS & Direct Web/URL single-step fast-path (<10ms, 0 LLM tokens)
            decision = self.router.classify(cleaned_command, context=payload.get("context"))
            if (
                decision.channel == ExecutionChannel.DIRECT_OS
                and decision.confidence >= 0.85
                and self._is_pure_direct_os_command(cleaned_command)
                and decision.parameters
            ):
                await self.interrupt_bus.set_state(BusAgentState.ACTING)
                action = decision.parameters.get("action")
                ok = False
                details: Dict[str, Any] = {}
                direct_message = decision.reason
                if action == "open" and "folder" in decision.parameters:
                    folder = decision.parameters["folder"]
                    ok = self.os_commands.open_folder(folder)
                    details = {"folder": folder}
                    direct_message = f"Opened {folder} folder."
                elif action == "launch" and "app" in decision.parameters:
                    app = decision.parameters["app"]
                    ok = self.os_commands.launch_app(app)
                    details = {"app": app}
                    direct_message = f"Opened {app}."
                elif action == "search" and "query" in decision.parameters:
                    matches = self.os_commands.search_files(decision.parameters["query"])
                    ok = True
                    details = {"matches": [str(p) for p in matches]}
                    direct_message = f"Found {len(matches)} matching file(s)."
                if ok:
                    return {
                        "task_id": task_id,
                        "status": "complete",
                        "command": command,
                        "channel": ExecutionChannel.DIRECT_OS.value,
                        "reason": decision.reason,
                        "message": direct_message,
                        "details": details,
                    }

            if (
                decision.channel == ExecutionChannel.BROWSER_DOM
                and decision.confidence >= 0.85
                and (self._is_pure_direct_os_command(cleaned_command) or decision.parameters.get("fast_path"))
                and decision.parameters.get("action") == "open_url"
                and decision.parameters.get("url")
            ):
                await self.interrupt_bus.set_state(BusAgentState.ACTING)
                url = decision.parameters["url"]
                ok = False
                if self.browser_ghost and self.browser_ghost._connected and "new tab" not in cleaned_command.lower():
                    ok = await self.browser_ghost.navigate(url)
                if not ok:
                    ok = bool(self.os_commands.open_url(url))
                if ok:
                    await self._emit_event({
                        "type": "step_complete",
                        "iteration": 1,
                        "action": "open_url",
                        "success": True,
                        "verified": True,
                        "details": f"direct_web: {url}",
                    })
                    site = decision.parameters.get("site")
                    query = decision.parameters.get("query")
                    web_msg = (
                        f"Searched {site} for {query}."
                        if site and query
                        else f"Opened {url}."
                    )
                    return {
                        "task_id": task_id,
                        "status": "complete",
                        "command": command,
                        "channel": ExecutionChannel.BROWSER_DOM.value,
                        "reason": decision.reason,
                        "message": web_msg,
                        "details": {"url": url},
                    }

            # 2b. Zero-token deterministic chained fast-path (e.g. "open calc and input 7789")
            chain_steps = self._try_parse_deterministic_chain(cleaned_command)
            if chain_steps:
                return await self._execute_deterministic_chain(task_id, command, chain_steps)

            # 3. Autonomous Observe-Think-Act-Verify loop
            await self.interrupt_bus.set_state(BusAgentState.OBSERVING)
            sm_result = await self.state_machine.execute_task(cleaned_command)
            confirm_req = sm_result.get("confirm_request")
            if isinstance(confirm_req, dict) and confirm_req.get("request_id"):
                self._pending_submit_actions[confirm_req["request_id"]] = {
                    "created_at": time.time(),
                    **confirm_req,
                }
            return {
                "task_id": task_id,
                "command": command,
                "channel": decision.channel.value,
                **sm_result,
            }

        self._active_task = asyncio.create_task(_run())
        try:
            result = await self._active_task
        except asyncio.CancelledError:
            result = {
                "task_id": task_id,
                "status": "interrupted",
                "command": command,
                "message": "Task was cancelled",
            }
        finally:
            self._active_task = None
            self._active_command = None
            await self.interrupt_bus.set_state(BusAgentState.IDLE)

        result["duration_ms"] = (time.time() - started_at) * 1000
        result["source"] = source
        result["speak_result"] = bool(payload.get("speak_result"))
        if not result.get("message"):
            result["message"] = (
                result.get("final_message")
                or result.get("error")
                or result.get("reason")
                or f"Task {result.get('status', 'finished')}."
            )

        wants_voice_reply = bool(payload.get("speak_result") and self.voice is not None)
        ui_active = bool(self._has_ui_subscribers and self._has_ui_subscribers() and self._tts_broadcaster)
        result["tts_dispatched"] = wants_voice_reply

        self._task_history.append(result)
        if len(self._task_history) > 50:
            self._task_history = self._task_history[-50:]

        await self._emit_event({
            "type": "task_finished",
            "timestamp": time.time(),
            **result,
        })

        if wants_voice_reply:
            summary = self._format_spoken_summary(result)
            if ui_active:
                asyncio.create_task(self._broadcast_voice_reply(summary))
            else:
                try:
                    self.voice.speak(summary, blocking=False)
                except Exception:
                    pass

        return result

    @staticmethod
    def _format_spoken_summary(result: Dict[str, Any]) -> str:
        """Build a concise, natural spoken summary from a task result dictionary."""
        raw = (
            result.get("message")
            or result.get("final_message")
            or result.get("error")
            or f"Task {result.get('status', 'finished')}."
        )
        text = re.sub(r"https?://\S+", "the webpage", str(raw))
        text = re.sub(r"[*_`#>\[\]]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 260:
            text = text[:257].rsplit(" ", 1)[0] + "..."
        return text or "Done."

    async def _broadcast_voice_reply(self, summary: str) -> None:
        """Synthesize voice output WAV asynchronously and broadcast it to UI clients."""
        wav_b64 = ""
        try:
            if self.voice is not None and hasattr(self.voice, "synthesize_wav_b64"):
                wav_b64 = await self.voice.synthesize_wav_b64(summary)
        except Exception as e:
            logger.debug(f"Async voice reply synthesis failed: {e}")

        if self._tts_broadcaster is not None:
            try:
                await self._tts_broadcaster({
                    "type": "voice_tts_audio",
                    "text": summary,
                    "audio_wav_b64": wav_b64,
                    "audio_base64": wav_b64,
                    "format": "wav",
                    "source": "voice_reply",
                    "timestamp": time.time(),
                })
                return
            except Exception as e:
                logger.debug(f"TTS broadcast failed, falling back to local speak: {e}")

        try:
            if self.voice is not None:
                self.voice.speak(summary, blocking=False)
        except Exception:
            pass

    async def cancel_active_task(self, reason: str = "User cancelled task") -> bool:
        """Interrupt and cancel the currently running task, if any."""
        cancelled = False
        self.interrupt_bus.trigger(InterruptSource.PANIC_HOTKEY, reason)
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
            cancelled = True
        return cancelled

    def record_manual_fill(self, label: str, value: str, source: str = "manual_fill") -> Optional[Dict[str, Any]]:
        """Capture a manual Label -> Value fill and emit a MEMORY_PROPOSAL if needed."""
        if self.shadow_pipeline is None:
            return None
        pattern = self.shadow_pipeline.capture_label_value(label, value, source=source)
        if not pattern:
            return None
        return {
            "pattern_id": pattern.pattern_id,
            "key": pattern.key,
            "confidence": pattern.confidence,
            "times_seen": pattern.times_seen,
            "pending_proposals": [
                {
                    "proposal_id": p.proposal_id,
                    "key": p.key,
                    "value": p.value,
                    "source_field": p.source_field,
                    "confidence": p.confidence,
                }
                for p in self.shadow_pipeline.get_pending_proposals()
            ],
        }

    async def resolve_memory_proposal(self, proposal_id: str, accepted: bool) -> bool:
        """Accept or reject a pending Shadow Learning MEMORY_PROPOSAL."""
        if self.shadow_pipeline is None:
            return False
        ok = (
            self.shadow_pipeline.accept_proposal(proposal_id)
            if accepted
            else self.shadow_pipeline.reject_proposal(proposal_id)
        )
        if ok:
            await self._emit_event({
                "type": "memory_proposal_resolved",
                "proposal_id": proposal_id,
                "accepted": accepted,
                "timestamp": time.time(),
            })
        return ok

    def start_shadow_recording(self, session_id: Optional[str] = None) -> bool:
        """Start low-overhead demonstration event recording."""
        return self.event_recorder.start(session_id=session_id)

    def stop_shadow_recording(self) -> List[Dict[str, Any]]:
        """Stop demonstration recording and return captured events."""
        self.event_recorder.stop()
        return [ev.to_dict() for ev in self.event_recorder.get_events()]

    def record_demonstration_event(
        self,
        action_type: str,
        process_name: str,
        element_role: str,
        element_label: str = "",
        window_title: str = "",
        cursor_pos: tuple[int, int] = (0, 0),
        value: Optional[str] = None,
        capture_crop: bool = False,
    ) -> Dict[str, Any]:
        """Record a demonstration event and check PatternMiner for repetitive workflows."""
        self._last_mined_skill_proposal = None
        ev = self.event_recorder.record_synthetic_event(
            action_type=action_type,
            process_name=process_name,
            element_role=element_role,
            element_label=element_label,
            window_title=window_title,
            cursor_pos=cursor_pos,
            value=value,
            capture_crop=capture_crop,
        )
        # Ensure miner ran even if custom event_recorder wasn't hooked to _on_demonstration_event
        if self._last_mined_skill_proposal is None and self.event_recorder.on_event != self._on_demonstration_event:
            self._on_demonstration_event(ev)

        prop = self._last_mined_skill_proposal
        return {
            "event": ev.to_dict(),
            "skill_proposal": (
                {
                    "proposal_id": prop.proposal_id,
                    "skill_id": prop.skill.skill_id,
                    "skill_name": prop.skill.name,
                    "occurrences": prop.occurrences,
                    "sequence_length": prop.sequence_length,
                    "parameters": [p.model_dump() for p in prop.skill.parameters],
                }
                if prop
                else None
            ),
        }

    def compile_trace_to_skill(
        self,
        skill_name: Optional[str] = None,
        use_llm: bool = False,
        save: bool = True,
    ) -> SkillTemplate:
        """Compile currently recorded demonstration trace into a reusable SkillTemplate."""
        events = self.event_recorder.get_events()
        skill = self.trace_abstractor.abstract_trace(events, skill_name=skill_name, use_llm=use_llm)
        self.pattern_miner._accepted_skills[skill.skill_id] = skill
        if save:
            self.trace_abstractor.save_skill(skill)
        return skill

    async def resolve_skill_proposal(self, proposal_id: str, accepted: bool) -> Optional[SkillTemplate]:
        """Accept or reject a mined Shadow Learning SKILL_PROPOSAL."""
        if accepted:
            skill = self.pattern_miner.accept_proposal(proposal_id, persist=True)
            if skill is not None:
                await self._emit_event({
                    "type": "skill_proposal_resolved",
                    "proposal_id": proposal_id,
                    "accepted": True,
                    "skill_id": skill.skill_id,
                    "timestamp": time.time(),
                })
            return skill
        ok = self.pattern_miner.reject_proposal(proposal_id)
        if ok:
            await self._emit_event({
                "type": "skill_proposal_resolved",
                "proposal_id": proposal_id,
                "accepted": False,
                "timestamp": time.time(),
            })
        return None

    async def replay_skill(
        self,
        skill_id: str,
        params: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Replay an accepted/compiled parameterized SkillTemplate safely."""
        skill = self.pattern_miner.get_skill(skill_id)
        if skill is None:
            for loaded in self.trace_abstractor.load_skills():
                if loaded.skill_id == skill_id:
                    skill = loaded
                    self.pattern_miner._accepted_skills[skill.skill_id] = skill
                    break
        if skill is None:
            return {"status": "error", "error": f"Skill {skill_id} not found"}

        if self.interrupt_bus.is_halted:
            self.interrupt_bus.clear()

        concrete_steps = skill.instantiate(params)
        executed = []
        await self.interrupt_bus.set_state(BusAgentState.ACTING)
        try:
            for step in concrete_steps:
                if self.interrupt_bus.is_halted:
                    return {"status": "interrupted", "skill_id": skill_id, "executed_steps": executed}

                action_type = step["action_type"]
                label = step.get("target_label", "")
                val = step.get("value")
                assessment = self.guardrails.assess_action(
                    action_type=action_type,
                    target_label=label,
                    context={"skill": skill.name},
                    value=val,
                )
                if assessment.level == RiskLevel.BLOCKED:
                    return {"status": "blocked", "skill_id": skill_id, "message": assessment.reason}
                if assessment.level == RiskLevel.CONFIRM:
                    approved = await self._handle_confirmation_request({
                        "action_type": action_type,
                        "target_label": label,
                        "value": val,
                        "reason": f"Replay skill '{skill.name}' step {step['step_index']}: {assessment.reason}",
                    })
                    if not approved:
                        return {"status": "confirmation_denied", "skill_id": skill_id, "executed_steps": executed}

                coords = step.get("coordinates", [0, 0])
                if action_type == "click":
                    await self._emit_event({
                        "type": "xray_target",
                        "center": coords,
                        "label": label,
                        "action": "click",
                    })
                    self.mouse.click_at(coords[0], coords[1])
                elif action_type == "type":
                    if coords and (coords[0] or coords[1]):
                        self.mouse.click_at(coords[0], coords[1])
                    if val is not None:
                        self.keyboard.type_text(str(val))
                elif action_type == "key_enter":
                    self.keyboard.press_enter()
                elif action_type == "key_tab":
                    self.keyboard.press_tab()
                elif action_type == "open_app" and val:
                    self.os_commands.launch_app(val)
                elif action_type == "navigate" and val:
                    self.os_commands.open_url(val)

                executed.append(step)
            return {
                "status": "complete",
                "skill_id": skill_id,
                "skill_name": skill.name,
                "steps_executed": len(executed),
                "executed_steps": executed,
            }
        finally:
            await self.interrupt_bus.set_state(BusAgentState.IDLE)

    def schedule_command_task(
        self,
        task_id: str,
        command: str,
        trigger: str = "interval",
        **trigger_kwargs: Any,
    ) -> None:
        """Schedule a recurring natural-language automation task on APScheduler."""
        if not self.scheduler._started:
            self.scheduler.start()

        def _job() -> None:
            if self._loop and not self._shutting_down:
                asyncio.run_coroutine_threadsafe(
                    self.execute_command(command, source=f"scheduler:{task_id}"),
                    self._loop,
                )

        self.scheduler.schedule_task(task_id=task_id, func=_job, trigger=trigger, **trigger_kwargs)
        self._scheduled_commands[task_id] = command

    def unschedule_command_task(self, task_id: str) -> bool:
        """Remove a scheduled automation task."""
        self._scheduled_commands.pop(task_id, None)
        return self.scheduler.unschedule_task(task_id)

    def perceive_now(self, prompt: Optional[str] = None, include_image: bool = False) -> Dict[str, Any]:
        """Run a synchronous perception cycle and return JSON-safe element metadata."""
        res = self.perception.perceive(prompt=prompt)
        clean_elements = []
        for elem in res.fused_elements:
            if isinstance(elem, dict):
                clean_elements.append({
                    "som_id": int(elem["som_id"]) if "som_id" in elem else None,
                    "source": str(elem.get("source", "unknown")),
                    "type": str(elem.get("type", "unknown")),
                    "label": str(elem.get("label", "")),
                    "bbox": [int(x) for x in elem.get("bbox", [0, 0, 0, 0])],
                    "center": [int(x) for x in elem.get("center", [0, 0])],
                })
        payload: Dict[str, Any] = {
            "elements_count": len(clean_elements),
            "uia_count": len(res.uia_elements),
            "vision_count": len(res.vision_elements),
            "total_time_ms": float(res.total_time_ms),
            "capture_time_ms": float(res.capture_time_ms),
            "monitor_info": res.monitor_info,
            "elements": clean_elements,
            "vlm_response": res.vlm_response,
        }
        if include_image:
            img = res.annotated_image if res.annotated_image is not None else res.image
            if img is not None:
                try:
                    import base64
                    import cv2
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        payload["annotated_image_b64"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
                except Exception:
                    pass
        return payload

    def configure_vlm(
        self,
        provider: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update active VLM provider/model/API key at runtime."""
        prov = provider.lower().strip()
        if prov not in {"groq", "gemini", "claude", "ollama"}:
            raise ValueError(f"Unsupported VLM provider: {provider}")
        settings.vlm_provider = prov  # type: ignore[assignment]
        if prov == "groq":
            if api_key:
                settings.groq_api_key = api_key
            if model:
                settings.groq_model = model
        elif prov == "gemini" and api_key:
            settings.gemini_api_key = api_key
        elif prov == "claude" and api_key:
            settings.claude_api_key = api_key
        elif prov == "ollama" and model:
            settings.ollama_vlm_model = model

        self.vlm_adapter = VLMAdapter(
            provider=prov,
            api_key=api_key,
            groq_model=settings.groq_model,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_vlm_model,
        )
        self.state_machine.vlm_provider = prov
        self.state_machine._vlm_adapter = self.vlm_adapter
        return {
            "vlm_provider": settings.vlm_provider,
            "vlm_model": settings.groq_model if prov == "groq" else (settings.ollama_vlm_model if prov == "ollama" else ("gemini-2.5-flash" if prov == "gemini" else "claude-sonnet-4-20250514")),
        }

    def get_status(self) -> Dict[str, Any]:
        """Return full orchestrator & subsystem telemetry."""
        return {
            "started": self._started,
            "agent_state": self.interrupt_bus.state.value,
            "state_machine_state": self.state_machine.state.value,
            "active_command": self._active_command,
            "interrupted": self.interrupt_bus.is_halted,
            "pending_confirmations": self.get_pending_confirmations(),
            "pending_memory_proposals": [
                {
                    "proposal_id": p.proposal_id,
                    "key": p.key,
                    "value": p.value,
                    "source_field": p.source_field,
                    "confidence": p.confidence,
                }
                for p in (self.shadow_pipeline.get_pending_proposals() if self.shadow_pipeline else [])
            ],
            "shadow_recording_active": self.event_recorder.is_running,
            "pending_skill_proposals": [
                {
                    "proposal_id": p.proposal_id,
                    "skill_id": p.skill.skill_id,
                    "skill_name": p.skill.name,
                    "occurrences": p.occurrences,
                    "sequence_length": p.sequence_length,
                }
                for p in self.pattern_miner.get_pending_proposals()
            ],
            "learned_skills_count": len(self.pattern_miner.get_accepted_skills()),
            "scheduled_tasks": [
                {"task_id": tid, "command": self._scheduled_commands.get(tid)}
                for tid in self.scheduler.get_registry().list_tasks()
            ],
            "voice": self.voice.get_status(),
            "vault_available": self.vault is not None,
            "vector_store_available": self.vector_store is not None,
            "recent_tasks": self._task_history[-10:],
        }


_orchestrator: Optional[NexoraOrchestrator] = None


def get_orchestrator() -> NexoraOrchestrator:
    """Get or create the global NexoraOrchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = NexoraOrchestrator()
    return _orchestrator


def set_orchestrator(orchestrator: Optional[NexoraOrchestrator]) -> None:
    """Replace the global orchestrator (primarily for testing)."""
    global _orchestrator
    _orchestrator = orchestrator
