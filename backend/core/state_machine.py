"""
NEXORA State Machine
====================
Observe-Think-Act-Verify async loop for autonomous task execution.

Flow:
1. OBSERVE: Capture screen, extract UIA + Vision, fuse, annotate with SoM via PerceptionPipeline
2. THINK: Send SoM image + element JSON + user prompt to VLM, get structured action + Guardrails check
3. ACT: Execute the action via the appropriate channel (OS/GUI/Browser/FormAutofill)
4. VERIFY: Capture post-action screenshot, compute SSIM/OCR diff, verify UI state change

Features:
- Structured Pydantic JSON output from VLM
- Integrated PerceptionPipeline (Phase 5), FormMapper/Vault/VectorStore (Phase 3),
  ShadowLearningPipeline (Phase 6), and InterruptBus/Guardrails (Phase 1-2)
- Interactive Guardrail confirmation pause before risky actions or form submission
- Visual verification via SSIM (with pure-NumPy fallback when OpenCV is absent)
- Self-healing: retry on verification failure
- Event callback hook for live HUD/WebSocket state & X-Ray target updates
"""

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    CV2_AVAILABLE = False

logger = logging.getLogger(__name__)


class ActionType(str, Enum):
    """Types of actions the agent can perform."""
    CLICK = "click"
    TYPE = "type"
    PRESS_KEY = "press_key"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    OPEN_FOLDER = "open_folder"
    OPEN_APP = "open_app"
    NAVIGATE = "navigate"
    FILL_FORM = "fill_form"
    WAIT = "wait"
    FINISH = "finish"
    ASK_USER = "ask_user"


class RiskLevel(str, Enum):
    """Risk level for an action."""
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


class VLMAction(BaseModel):
    """Structured action output from the VLM."""
    thought: str = Field(..., description="Agent's reasoning about the current state")
    action_type: ActionType = Field(..., description="Type of action to perform")
    target_id: Optional[int] = Field(None, description="SoM element ID to target")
    value: Optional[str] = Field(None, description="Value for type/scroll/navigate actions")
    risk_level: RiskLevel = Field(default=RiskLevel.SAFE, description="Risk assessment")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0, description="Confidence in the action")
    guardrail_reason: Optional[str] = Field(default=None, description="Guardrail policy explanation if flagged")


class AgentState(str, Enum):
    """States of the agent execution loop."""
    IDLE = "idle"
    OBSERVING = "observing"
    THINKING = "thinking"
    ACTING = "acting"
    VERIFYING = "verifying"
    COMPLETE = "complete"
    ERROR = "error"
    PAUSED = "paused"


@dataclass
class ExecutionResult:
    """Result of an action execution."""
    success: bool
    action: VLMAction
    error: Optional[str] = None
    duration_ms: float = 0.0
    verification_passed: bool = False
    verification_details: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PerceptionSnapshot:
    """Snapshot of perception data at a point in time."""
    image: np.ndarray
    uia_elements: List[Any]
    vision_elements: List[Dict[str, Any]]
    fused_elements: List[Dict[str, Any]]
    annotated_image: Optional[np.ndarray] = None
    timestamp: float = field(default_factory=time.time)
    capture_time_ms: float = 0.0
    window_title: str = ""


class StateMachine:
    """
    Observe-Think-Act-Verify state machine for autonomous task execution.

    Orchestrates the perception pipeline, VLM reasoning, memory-backed form autofill,
    action execution, guardrails confirmation, and visual verification in a loop
    until the task completes or is interrupted.
    """

    def __init__(
        self,
        vlm_provider: str = "gemini",
        max_iterations: int = 20,
        verification_threshold: float = 0.85,
        perception_pipeline: Any = None,
        vlm_adapter: Any = None,
        guardrails: Any = None,
        router: Any = None,
        mouse: Any = None,
        keyboard: Any = None,
        os_commands: Any = None,
        browser_ghost: Any = None,
        form_mapper: Any = None,
        vector_store: Any = None,
        shadow_pipeline: Any = None,
        interrupt_bus: Any = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        confirmation_handler: Optional[Callable[[Dict[str, Any]], Awaitable[bool]]] = None,
        pre_observe_hook: Optional[Callable[[], Any]] = None,
    ):
        self.vlm_provider = vlm_provider
        self.max_iterations = max_iterations
        self.verification_threshold = verification_threshold

        self.state = AgentState.IDLE
        self.current_task: Optional[str] = None
        self.iteration = 0
        self.history: List[ExecutionResult] = []

        # Integrated subsystem references (injected or lazy-initialized)
        self._perception_pipeline = perception_pipeline
        self._perception = perception_pipeline
        self._screen_capture = getattr(perception_pipeline, "screen_capture", None)
        self._vlm_adapter = vlm_adapter
        self._guardrails = guardrails
        self._router = router
        self._mouse = mouse
        self._keyboard = keyboard
        self._os_commands = os_commands
        self._browser_ghost = browser_ghost
        self._form_mapper = form_mapper
        self._vector_store = vector_store
        self._shadow_pipeline = shadow_pipeline
        self._interrupt_bus = interrupt_bus
        self._on_event = on_event
        self._confirmation_handler = confirmation_handler
        self._pre_observe_hook = pre_observe_hook
        self._last_snapshot: Optional[PerceptionSnapshot] = None

    def _lazy_init(self) -> None:
        """Lazy initialize any uninjected components."""
        if self._perception_pipeline is None:
            from backend.perception.screen_capture import DPIAwareness
            from backend.perception.perception_pipeline import PerceptionPipeline

            DPIAwareness.initialize()
            self._perception_pipeline = PerceptionPipeline(
                use_vision=True,
                use_uia=True,
                use_vlm=False,
            )
            self._perception = self._perception_pipeline
            self._screen_capture = self._perception_pipeline.screen_capture
        elif self._screen_capture is None:
            self._screen_capture = getattr(self._perception_pipeline, "screen_capture", None)

        if self._mouse is None:
            from backend.execution.bezier_mouse import MouseController
            self._mouse = MouseController()

        if self._keyboard is None:
            from backend.execution.keyboard_controller import KeyboardController
            self._keyboard = KeyboardController()

        if self._router is None:
            from backend.execution.router import ExecutionRouter
            self._router = ExecutionRouter()

        if self._os_commands is None:
            from backend.execution.os_commands import OSCommandExecutor
            self._os_commands = OSCommandExecutor()

        if self._guardrails is None:
            from backend.core.guardrails import Guardrails
            self._guardrails = Guardrails()

        if self._vlm_adapter is None:
            from backend.core.vlm_adapter import VLMAdapter
            self._vlm_adapter = VLMAdapter(provider=self.vlm_provider)

        if self._browser_ghost is None:
            from backend.execution.browser_ghost import BrowserGhost
            self._browser_ghost = BrowserGhost()

        if self._form_mapper is None:
            try:
                from backend.memory_vault.form_mapper import FormMapper
                self._form_mapper = FormMapper()
            except Exception as e:
                logger.warning(f"FormMapper unavailable during lazy init: {e}")

        if self._vector_store is None:
            try:
                from backend.memory_vault.vector_store import VectorStore
                self._vector_store = VectorStore()
            except Exception as e:
                logger.warning(f"VectorStore unavailable during lazy init: {e}")

        if self._shadow_pipeline is None and self._form_mapper is not None:
            try:
                from backend.shadow_learning.shadow_pipeline import ShadowLearningPipeline
                self._shadow_pipeline = ShadowLearningPipeline(
                    vault=self._form_mapper.vault,
                    mapper=self._form_mapper,
                    auto_save=False,
                )
            except Exception as e:
                logger.warning(f"ShadowLearningPipeline unavailable during lazy init: {e}")

    async def _emit_event(self, event_type: str, **payload: Any) -> None:
        """Emit an async or sync lifecycle event to observers."""
        if not self._on_event:
            return
        event = {"type": event_type, "timestamp": time.time(), **payload}
        try:
            res = self._on_event(event)
            if inspect.isawaitable(res):
                await res
        except Exception as e:
            logger.debug(f"Event emission failed for {event_type}: {e}")

    async def _set_state(self, new_state: AgentState) -> None:
        """Update local state and emit state transition event."""
        if self.state == new_state:
            return
        self.state = new_state
        await self._emit_event("state", state=new_state.value, task=self.current_task)

    def _is_interrupted(self) -> bool:
        """Check whether the interrupt bus has signaled a halt."""
        if not self._interrupt_bus:
            return False
        return bool(
            getattr(self._interrupt_bus, "is_halted", False)
            or getattr(self._interrupt_bus, "is_interrupted", False)
        )

    async def execute_task(self, task: str) -> Dict[str, Any]:
        """
        Execute a task autonomously.

        Args:
            task: Natural language task description

        Returns:
            Dictionary with execution results and history
        """
        self._lazy_init()
        self.current_task = task
        self.iteration = 0
        self.history = []
        await self._set_state(AgentState.OBSERVING)

        logger.info(f"Starting task: {task}")

        try:
            while self.iteration < self.max_iterations:
                self.iteration += 1
                logger.info(f"Iteration {self.iteration}/{self.max_iterations}")

                if self._is_interrupted():
                    logger.warning("Task interrupted by user")
                    await self._set_state(AgentState.PAUSED)
                    return self._build_result("interrupted", "Task halted by interrupt bus")

                # Step 1: OBSERVE
                await self._set_state(AgentState.OBSERVING)
                snapshot = await self._observe()
                self._last_snapshot = snapshot

                if self._is_interrupted():
                    await self._set_state(AgentState.PAUSED)
                    return self._build_result("interrupted", "Task halted after observation")

                # Step 2: THINK
                await self._set_state(AgentState.THINKING)
                action = await self._think(snapshot, task)

                if action is None:
                    err_detail = getattr(self._vlm_adapter, "last_error", None)
                    msg = err_detail or "VLM failed to produce action"
                    logger.error(f"Failed to get action from VLM: {msg}")
                    await self._set_state(AgentState.ERROR)
                    return self._build_result("error", msg)

                await self._emit_event(
                    "thought_ready",
                    iteration=self.iteration,
                    thought=action.thought,
                    action=action.action_type.value,
                    target_id=action.target_id,
                    value=action.value,
                    risk_level=action.risk_level.value,
                    confidence=action.confidence,
                )

                # Check completion
                if action.action_type == ActionType.FINISH:
                    logger.info(f"Task complete: {action.thought}")
                    await self._set_state(AgentState.COMPLETE)
                    return self._build_result("complete", action.thought)

                # Check user clarification request
                if action.action_type == ActionType.ASK_USER:
                    question = action.value or action.thought
                    await self._emit_event("ask_user", question=question, thought=action.thought)
                    await self._set_state(AgentState.PAUSED)
                    return self._build_result("ask_user", question)

                # Check risk level
                if action.risk_level == RiskLevel.BLOCKED:
                    target_label = self._resolve_target_label(action, snapshot)
                    block_reason = action.guardrail_reason or action.thought
                    logger.warning(f"Action blocked by guardrail: {block_reason}")
                    await self._emit_event(
                        "guardrail_blocked",
                        level="blocked",
                        action_type=action.action_type.value,
                        target_id=action.target_id,
                        target_label=target_label,
                        value=action.value,
                        reason=block_reason,
                    )
                    await self._set_state(AgentState.PAUSED)
                    return self._build_result("blocked", f"Blocked by guardrail: {block_reason}")

                if action.risk_level == RiskLevel.CONFIRM:
                    target_label = self._resolve_target_label(action, snapshot)
                    confirm_payload = {
                        "action_type": action.action_type.value,
                        "target_id": action.target_id,
                        "target_label": target_label,
                        "value": action.value,
                        "reason": action.thought,
                        "guardrail_reason": action.guardrail_reason or "Action requires user confirmation",
                        "risk_level": "confirm",
                    }
                    logger.info(f"Action requires confirmation: {confirm_payload}")
                    if self._confirmation_handler is None:
                        await self._emit_event("confirm_required", **confirm_payload)
                        await self._set_state(AgentState.PAUSED)
                        return self._build_result("confirm_required", action.thought)

                    await self._set_state(AgentState.PAUSED)
                    approved = await self._confirmation_handler(confirm_payload)
                    if not approved or self._is_interrupted():
                        return self._build_result(
                            "interrupted" if self._is_interrupted() else "confirmation_denied",
                            f"User denied or cancelled confirmation for: {action.thought}",
                        )

                # Step 3: ACT
                await self._set_state(AgentState.ACTING)
                result = await self._act(action, snapshot)

                # Step 4: VERIFY
                await self._set_state(AgentState.VERIFYING)
                verified, details = await self._verify(action, snapshot, result)
                result.verification_passed = verified
                result.verification_details = details

                self.history.append(result)

                # Stop immediately after fill_form pauses before Submit so the UI displays Submit Guardrail without looping
                if (
                    action.action_type == ActionType.FILL_FORM
                    and isinstance(result.metadata, dict)
                    and result.metadata.get("status") == "paused_before_submit"
                ):
                    msg = result.metadata.get("message") or "Form filled from memory; awaiting Submit confirmation."
                    await self._set_state(AgentState.PAUSED)
                    out = self._build_result("paused_before_submit", msg)
                    for k in ("filled_count", "filled", "skipped", "submit_target", "confirm_request"):
                        if k in result.metadata:
                            out[k] = result.metadata[k]
                    return out
                step_target_label = self._resolve_target_label(action, snapshot) or ""
                step_parts = []
                if action.target_id is not None:
                    step_parts.append(
                        f"[{action.target_id}]" + (f' "{step_target_label[:40]}"' if step_target_label else "")
                    )
                if action.value:
                    step_parts.append(f'val="{str(action.value)[:60]}"')
                step_desc = " ".join(step_parts)
                step_details = f"{step_desc} | {details}" if step_desc else details
                logger.info(
                    f"Step {self.iteration} {action.action_type.value} {step_desc} -> "
                    f"success={result.success} verified={verified} ({details}) | thought={action.thought}"
                )
                await self._emit_event(
                    "step_complete",
                    iteration=self.iteration,
                    action=action.action_type.value,
                    target_id=action.target_id,
                    target_label=step_target_label,
                    value=action.value,
                    thought=action.thought,
                    success=result.success,
                    verified=verified,
                    details=step_details,
                )

                if not verified:
                    logger.warning(f"Verification failed for action: {action.action_type} ({details})")

                # Break out early if the exact same action fails/makes no progress 3 times consecutively
                if len(self.history) >= 3:
                    last_three = self.history[-3:]
                    same_sig = all(
                        (
                            r.action.action_type == last_three[0].action.action_type
                            and r.action.target_id == last_three[0].action.target_id
                            and r.action.value == last_three[0].action.value
                            and (not r.success or not r.verification_passed)
                        )
                        for r in last_three
                    )
                    if same_sig:
                        msg = f"Aborted repeated stalled action: {action.action_type.value} ({details})"
                        logger.error(msg)
                        await self._set_state(AgentState.ERROR)
                        return self._build_result("error", msg)

                await asyncio.sleep(0.1)

            logger.warning(f"Max iterations ({self.max_iterations}) reached")
            await self._set_state(AgentState.ERROR)
            return self._build_result("max_iterations", "Task did not complete within iteration limit")

        except asyncio.CancelledError:
            await self._set_state(AgentState.PAUSED)
            return self._build_result("interrupted", "Task cancelled")
        except Exception as e:
            logger.error(f"Task execution failed: {e}")
            await self._set_state(AgentState.ERROR)
            return self._build_result("error", str(e))

    def _resolve_target_label(self, action: VLMAction, snapshot: PerceptionSnapshot) -> Optional[str]:
        """Resolve the element label for an action's target_id."""
        if action.target_id is not None and 1 <= action.target_id <= len(snapshot.fused_elements):
            return snapshot.fused_elements[action.target_id - 1].get("label", "")
        return None

    async def _observe(self) -> PerceptionSnapshot:
        """Capture and process the current screen state using PerceptionPipeline."""
        perceive_fn = self._perception_pipeline.perceive
        kwargs: Dict[str, Any] = {}
        try:
            sig = inspect.signature(perceive_fn)
            if "include_icons" in sig.parameters:
                provider = str(getattr(self._vlm_adapter, "provider", "") or "").lower()
                omniparser = getattr(self._perception_pipeline, "omniparser", None)
                use_gpu = bool(getattr(omniparser, "use_gpu", False))
                # Text-only Groq cannot inspect screenshots and generic "icon" boxes add ~10s/frame on CPU
                if provider == "groq" and not use_gpu:
                    kwargs["include_icons"] = False
        except Exception:
            pass

        await self._emit_event("observe_start", iteration=self.iteration)
        if self._pre_observe_hook is not None:
            try:
                res_hook = self._pre_observe_hook()
                if inspect.isawaitable(res_hook):
                    await res_hook
            except Exception as e:
                logger.debug(f"pre_observe_hook error: {e}")

        perc = None
        try:
            perc = await asyncio.to_thread(perceive_fn, **kwargs)
        finally:
            await self._emit_event(
                "observe_end",
                iteration=self.iteration,
                elements_count=len(perc.fused_elements) if perc is not None else 0,
                window_title=(getattr(perc, "window_title", "") or "") if perc is not None else "",
                capture_time_ms=float(perc.capture_time_ms) if perc is not None else 0.0,
            )

        image = perc.image if perc.image is not None else np.zeros((1080, 1920, 3), dtype=np.uint8)
        return PerceptionSnapshot(
            image=image,
            uia_elements=perc.uia_elements,
            vision_elements=perc.vision_elements,
            fused_elements=perc.fused_elements,
            annotated_image=perc.annotated_image,
            capture_time_ms=perc.capture_time_ms,
            window_title=getattr(perc, "window_title", "") or "",
        )

    async def _think(self, snapshot: PerceptionSnapshot, task: str) -> Optional[VLMAction]:
        """Send perception data to VLM and assess risk with Guardrails."""
        element_registry = []
        for i, elem in enumerate(snapshot.fused_elements, start=1):
            bbox = elem.get("bbox", [0, 0, 0, 0])
            entry = {
                "id": elem.get("som_id", i),
                "type": elem.get("type", "unknown"),
                "label": elem.get("label", ""),
                "bbox": bbox,
                "center": elem.get("center", [(bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2]),
                "source": elem.get("source", "unknown"),
            }
            if "is_visible" in elem:
                entry["is_visible"] = elem["is_visible"]
            if "is_offscreen" in elem:
                entry["is_offscreen"] = elem["is_offscreen"]
            element_registry.append(entry)

        history_summary = [
            {
                "action": r.action.action_type.value,
                "thought": r.action.thought,
                "target_id": r.action.target_id,
                "target_label": (r.metadata or {}).get("target_label", ""),
                "value": r.action.value,
                "success": r.success,
                "verification_passed": r.verification_passed,
                "error": r.error or (r.verification_details if not r.verification_passed else ""),
                "details": (
                    f"filled {r.metadata.get('filled_count', 0)} fields ({r.metadata.get('status')})"
                    if r.action.action_type == ActionType.FILL_FORM and isinstance(r.metadata, dict)
                    else ""
                ),
            }
            for r in self.history
        ]

        try:
            vlm_context: Dict[str, Any] = {
                "screen_size": f"{snapshot.image.shape[1]}x{snapshot.image.shape[0]}",
            }
            if snapshot.window_title:
                vlm_context["window_title"] = snapshot.window_title

            # Attach user memory hints whenever the task or visible UI involves forms/details/inputs
            has_form_inputs = any(
                str(e.get("type", "")).lower() in {"edit", "input", "textarea", "combobox", "textbox"}
                for e in element_registry
            )
            task_low = (task or "").lower()
            wants_memory = has_form_inputs or any(
                kw in task_low
                for kw in ("form", "fill", "autofill", "detail", "memory", "vault", "profile", "apply", "register", "contact", "sign up", "signup")
            )
            if wants_memory:
                mem_fields: Dict[str, str] = {}
                if self._form_mapper is not None and getattr(self._form_mapper, "vault", None) is not None:
                    try:
                        raw_fields = self._form_mapper.vault.get_all_fields() or {}
                        for k, v in raw_fields.items():
                            if v is not None and str(v).strip():
                                mem_fields[str(k)] = str(v)
                        # Provide derived first_name / last_name if full_name exists
                        full = mem_fields.get("full_name") or mem_fields.get("name")
                        if full and " " in full.strip():
                            parts = full.strip().split()
                            mem_fields.setdefault("first_name", parts[0])
                            mem_fields.setdefault("last_name", " ".join(parts[1:]))
                    except Exception:
                        pass
                if mem_fields:
                    vlm_context["memory_fields"] = mem_fields

                if self._vector_store is not None:
                    try:
                        vec_hits = self._vector_store.search(task, n_results=3)
                        snippets = []
                        for hit in vec_hits or []:
                            dist = hit.get("distance")
                            if dist is None or dist < 0.88:
                                txt = str(hit.get("text", "")).strip()
                                if txt:
                                    snippets.append(txt)
                        if snippets:
                            vlm_context["vector_memories"] = snippets
                    except Exception:
                        pass

            call_kwargs: Dict[str, Any] = {
                "image": snapshot.annotated_image if snapshot.annotated_image is not None else snapshot.image,
                "elements": element_registry,
                "task": task,
                "history": history_summary,
            }
            try:
                sig = inspect.signature(self._vlm_adapter.get_action)
                if "context" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    call_kwargs["context"] = vlm_context
            except Exception:
                pass

            action = await self._vlm_adapter.get_action(**call_kwargs)

            if action is None:
                logger.warning("VLM returned no action")
                return None

            target_label = self._resolve_target_label(action, snapshot)

            risk_assessment = self._guardrails.assess_action(
                action_type=action.action_type.value,
                target_label=target_label,
                target_id=action.target_id,
                context={"task": task},
                value=action.value,
            )

            if risk_assessment.level.value == "blocked":
                action.risk_level = RiskLevel.BLOCKED
                action.guardrail_reason = risk_assessment.blocked_reason or risk_assessment.reason
            elif risk_assessment.level.value == "confirm":
                action.risk_level = RiskLevel.CONFIRM
                action.guardrail_reason = risk_assessment.reason
            elif action.action_type == ActionType.FILL_FORM:
                # execute_form_autofill enforces mandatory confirmation before Submit
                action.risk_level = RiskLevel.SAFE

            self._guardrails.log_action(action.action_type.value, target_label, risk_assessment)
            return action

        except Exception as e:
            logger.error(f"VLM thinking failed: {e}")
            return None

    async def _act(self, action: VLMAction, snapshot: PerceptionSnapshot) -> ExecutionResult:
        """Execute the action via the appropriate channel."""
        start_time = time.perf_counter()

        try:
            routing_task = action.value or action.thought or ""
            if action.action_type == ActionType.CLICK and action.target_id is not None:
                label = self._resolve_target_label(action, snapshot) or ""
                routing_task = f"click {label}"

            decision = self._router.classify(routing_task, context={"task": self.current_task})
            logger.debug(f"Routing: {decision.channel.value} (confidence: {decision.confidence:.2f})")

            action_meta: Dict[str, Any] = {}
            if action.action_type == ActionType.CLICK:
                if action.target_id is None or action.target_id < 1 or action.target_id > len(snapshot.fused_elements):
                    return ExecutionResult(
                        success=False,
                        action=action,
                        error="Invalid target_id",
                        duration_ms=(time.perf_counter() - start_time) * 1000,
                    )

                elem = snapshot.fused_elements[action.target_id - 1]
                action_meta["target_label"] = elem.get("label", "")
                center = elem["center"]
                await self._emit_event(
                    "xray_target",
                    target_id=action.target_id,
                    bbox=elem.get("bbox"),
                    center=list(center),
                    label=elem.get("label", ""),
                    action="click",
                )

                if decision.channel.value == "browser_dom" and self._browser_ghost and self._browser_ghost._connected:
                    selector = elem.get("selector")
                    if selector and await self._browser_ghost.click_element(selector):
                        pass
                    else:
                        self._mouse.click_at(center[0], center[1])
                else:
                    self._mouse.click_at(center[0], center[1])

            elif action.action_type == ActionType.TYPE:
                if action.value is None:
                    return ExecutionResult(
                        success=False,
                        action=action,
                        error="No value to type",
                        duration_ms=(time.perf_counter() - start_time) * 1000,
                    )

                target_label = ""
                if action.target_id is not None and 1 <= action.target_id <= len(snapshot.fused_elements):
                    elem = snapshot.fused_elements[action.target_id - 1]
                    target_label = elem.get("label", "")
                    action_meta["target_label"] = target_label
                    center = elem["center"]
                    await self._emit_event(
                        "xray_target",
                        target_id=action.target_id,
                        bbox=elem.get("bbox"),
                        center=list(center),
                        label=target_label,
                        action="type",
                    )
                    self._mouse.click_at(center[0], center[1])
                    await asyncio.sleep(0.05)

                if action.target_id is not None:
                    self._keyboard.type_text(action.value)
                else:
                    # Typing directly into an already-focused app (e.g. Calculator): preserve existing input
                    self._keyboard.type_text(action.value, clear_field=False)

                # Proactive shadow capture when typing into a labeled field
                if target_label and self._shadow_pipeline is not None:
                    pattern = self._shadow_pipeline.capture_label_value(
                        target_label, action.value, source="agent_fill"
                    )
                    if pattern:
                        for prop in self._shadow_pipeline.get_pending_proposals():
                            await self._emit_event(
                                "memory_proposal",
                                proposal_id=prop.proposal_id,
                                key=prop.key,
                                value=prop.value,
                                source_field=prop.source_field,
                                confidence=prop.confidence,
                            )

            elif action.action_type == ActionType.PRESS_KEY:
                key_name = (action.value or "enter").strip().lower()
                self._keyboard.press_key(key_name)

            elif action.action_type == ActionType.HOTKEY:
                raw_keys = (action.value or "").strip().lower()
                keys = [k.strip() for k in raw_keys.replace(",", "+").split("+") if k.strip()]
                if keys:
                    self._keyboard.hotkey(*keys)

            elif action.action_type == ActionType.FILL_FORM:
                # Prevent infinite fill_form loops on the same unaltered page
                last_fill_idx = max(
                    (i for i, r in enumerate(self.history) if r.action.action_type == ActionType.FILL_FORM and r.success),
                    default=-1,
                )
                last_scroll_or_nav_idx = max(
                    (i for i, r in enumerate(self.history) if r.action.action_type in {ActionType.SCROLL, ActionType.NAVIGATE} and r.success),
                    default=-1,
                )
                fill_success_count = sum(
                    1 for r in self.history if r.action.action_type == ActionType.FILL_FORM and r.success
                )
                if fill_success_count >= 2 or (last_fill_idx >= 0 and last_scroll_or_nav_idx < last_fill_idx):
                    return ExecutionResult(
                        success=False,
                        action=action,
                        error="Form already autofilled on this view; scroll to check more fields or finish.",
                        duration_ms=(time.perf_counter() - start_time) * 1000,
                    )

                fill_summary = await self.execute_form_autofill(snapshot=snapshot)
                duration_ms = (time.perf_counter() - start_time) * 1000
                return ExecutionResult(
                    success=fill_summary.get("filled_count", 0) > 0 or fill_summary.get("status") in {"complete", "paused_before_submit"},
                    action=action,
                    duration_ms=duration_ms,
                    metadata=fill_summary,
                )

            elif action.action_type == ActionType.SCROLL:
                raw_scroll = (action.value or "3").strip().lower()
                if raw_scroll in {"down", "page_down", "pagedown"}:
                    scroll_amount = 3
                elif raw_scroll in {"up", "page_up", "pageup"}:
                    scroll_amount = -3
                else:
                    try:
                        scroll_amount = int(raw_scroll)
                    except ValueError:
                        scroll_amount = 3
                try:
                    import pyautogui
                    pyautogui.scroll(-scroll_amount * 120 if scroll_amount > 0 else abs(scroll_amount) * 120)
                except Exception:
                    self._keyboard.press_key("pagedown" if scroll_amount > 0 else "pageup")

            elif action.action_type == ActionType.OPEN_FOLDER:
                folder = action.value or "downloads"
                if not self._os_commands.open_folder(folder):
                    raise RuntimeError(f"Failed to open folder: {folder}")

            elif action.action_type == ActionType.OPEN_APP:
                app = action.value or "notepad"
                if not self._os_commands.launch_app(app):
                    raise RuntimeError(f"Failed to launch app: {app}")

            elif action.action_type == ActionType.NAVIGATE:
                if action.value:
                    def _norm_url(u: str) -> str:
                        s = u.strip().rstrip("/").lower()
                        for pref in ("https://www.", "http://www.", "https://", "http://", "www."):
                            if s.startswith(pref):
                                return s[len(pref):]
                        return s

                    norm_url = _norm_url(action.value)
                    already_opened = any(
                        r.success
                        and r.action.action_type == ActionType.NAVIGATE
                        and r.action.value
                        and _norm_url(r.action.value) == norm_url
                        for r in self.history
                    )
                    if already_opened:
                        msg = f"Already opened {action.value}; interact with the open page or finish"
                        logger.warning(msg)
                        return ExecutionResult(
                            success=False,
                            action=action,
                            error=msg,
                            duration_ms=(time.perf_counter() - start_time) * 1000,
                        )
                    nav_ok = False
                    if self._browser_ghost and self._browser_ghost._connected:
                        nav_ok = await self._browser_ghost.navigate(action.value)
                    if not nav_ok:
                        nav_ok = bool(self._os_commands.open_url(action.value))
                    if not nav_ok:
                        raise RuntimeError(f"Failed to open URL: {action.value}")

            elif action.action_type == ActionType.WAIT:
                wait_time = float(action.value) if action.value else 1.0
                await asyncio.sleep(wait_time)

            duration_ms = (time.perf_counter() - start_time) * 1000
            return ExecutionResult(
                success=True,
                action=action,
                duration_ms=duration_ms,
                metadata=action_meta,
            )

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            return ExecutionResult(
                success=False,
                action=action,
                error=str(e),
                duration_ms=duration_ms,
            )

    @staticmethod
    def _is_non_form_chrome_label(label: str) -> bool:
        """Filter out browser address/search/tab toolbar controls from form field detection."""
        low = (label or "").strip().lower()
        if not low:
            return False
        blocked_phrases = (
            "address and search bar",
            "search google or type a url",
            "search or enter web address",
            "search tabs",
            "find in page",
            "talk or chat with nexora",
            "filter ui elements",
            "omnibox",
        )
        return any(p in low for p in blocked_phrases)

    @staticmethod
    def _extract_snapshot_form_fields(
        snapshot: PerceptionSnapshot,
    ) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Extract editable form fields from fused perception elements, pairing adjacent labels."""
        editable_types = {"edit", "input", "textarea", "combobox", "textbox"}
        submit_elem_types = {"button", "splitbutton", "submit", "hyperlink", "link", "custom", ""}
        generic_labels = {
            "", "edit", "input", "textarea", "combobox", "textbox", "text box",
            "text", "search", "untitled", "unknown",
        }
        submit_keywords = ("submit", "send", "apply", "finish", "register")

        fields: List[Dict[str, Any]] = []
        submit_target: Optional[Dict[str, Any]] = None
        static_labels: List[Dict[str, Any]] = []
        raw_inputs: List[Dict[str, Any]] = []

        for idx, elem in enumerate(snapshot.fused_elements, start=1):
            if elem.get("is_visible") is False or elem.get("is_offscreen") is True:
                continue
            elem_type = str(elem.get("type", "") or "").strip().lower()
            label = str(elem.get("label", "") or "").strip()
            if StateMachine._is_non_form_chrome_label(label):
                continue
            bbox = elem.get("bbox")
            center = elem.get("center")

            if (
                submit_target is None
                and elem_type in submit_elem_types
                and 0 < len(label) <= 45
                and any(k in label.lower() for k in submit_keywords)
            ):
                submit_target = {"som_id": idx, **elem}

            if elem_type in editable_types:
                raw_inputs.append({
                    "label": label,
                    "bbox": bbox,
                    "center": center,
                    "som_id": idx,
                    "type": elem_type,
                })
            elif elem_type in {"text", "label", "static", "caption", "heading"} and label and len(label) <= 90:
                static_labels.append({
                    "label": label,
                    "bbox": bbox,
                    "center": center,
                    "som_id": idx,
                })

        for inp in raw_inputs:
            if inp["label"].strip().lower() in generic_labels:
                paired = StateMachine._pair_adjacent_label(inp, static_labels)
                if paired:
                    inp["label"] = paired
            clean_lbl = inp["label"].strip()
            if clean_lbl and not StateMachine._is_non_form_chrome_label(clean_lbl):
                fields.append(inp)

        # Fallback when perception only emitted text/textbox elements without editable controls
        if not fields:
            for idx, elem in enumerate(snapshot.fused_elements, start=1):
                if elem.get("is_visible") is False or elem.get("is_offscreen") is True:
                    continue
                elem_type = str(elem.get("type", "") or "").lower()
                label = str(elem.get("label", "") or "").strip()
                if elem_type in {"text", "textbox"} and label and len(label) <= 90:
                    if not StateMachine._is_non_form_chrome_label(label) and not any(k in label.lower() for k in submit_keywords):
                        fields.append({
                            "label": label,
                            "bbox": elem.get("bbox"),
                            "center": elem.get("center"),
                            "som_id": idx,
                            "type": elem_type,
                        })

        return fields, submit_target

    @staticmethod
    def _pair_adjacent_label(
        inp: Dict[str, Any],
        static_labels: List[Dict[str, Any]],
    ) -> str:
        """Find the nearest static label directly to the left of or above an input control."""
        ic = inp.get("center")
        if not ic or len(ic) < 2:
            return inp.get("label", "")
        ib = inp.get("bbox")
        ix1, iy1, ix2, _ = (
            ib if ib and len(ib) == 4 else [ic[0] - 40, ic[1] - 14, ic[0] + 40, ic[1] + 14]
        )
        iw = max(1, ix2 - ix1)
        ih = max(1, (ib[3] - iy1) if ib and len(ib) == 4 else 28)

        best_label = ""
        best_score = float("inf")
        for st in static_labels:
            sc = st.get("center")
            if not sc or len(sc) < 2:
                continue
            sb = st.get("bbox")
            sx1, _, sx2, sy2 = (
                sb if sb and len(sb) == 4 else [sc[0] - 30, sc[1] - 10, sc[0] + 30, sc[1] + 10]
            )
            # Same row, label positioned to the left of the input
            if abs(sc[1] - ic[1]) <= max(36, ih + 12) and -24 <= (ix1 - sx2) <= 300:
                score = abs(ix1 - sx2) + abs(sc[1] - ic[1]) * 1.5
                if score < best_score:
                    best_score = score
                    best_label = st["label"]
                continue
            # Label positioned directly above the input
            gap_above = iy1 - sy2
            horiz_overlap = min(ix2, sx2) - max(ix1, sx1)
            if -10 <= gap_above <= 68 and (horiz_overlap > -24 or abs(sc[0] - ic[0]) <= max(140, iw)):
                score = 45.0 + abs(gap_above) * 2.0 + abs(sx1 - ix1) * 0.5
                if score < best_score:
                    best_score = score
                    best_label = st["label"]
        return best_label

    @staticmethod
    def _clean_vector_answer(raw_text: str, label: str) -> str:
        """Strip Q:/A: or label prefixes from retrieved vector memory answers."""
        answer = str(raw_text or "").strip()
        if "A:" in answer:
            return answer.split("A:", 1)[1].strip()
        if ":" in answer and not answer.lower().startswith(("http://", "https://")):
            prefix, rest = answer.split(":", 1)
            norm_label = label.lower().rstrip(":* ").strip()
            if rest.strip() and (
                prefix.strip().lower() in norm_label or (norm_label and norm_label in prefix.strip().lower())
            ):
                return rest.strip()
        return answer

    async def execute_form_autofill(
        self,
        snapshot: Optional[PerceptionSnapshot] = None,
        custom_fields: Optional[List[Dict[str, Any]]] = None,
        auto_submit: bool = False,
    ) -> Dict[str, Any]:
        """
        Autofill detected form fields using FormMapper, StructuredVault, and VectorStore.
        Always pauses for Guardrail confirmation before any Submit button click.
        """
        import uuid

        self._lazy_init()

        if self._form_mapper is None:
            return {
                "status": "error",
                "error": "FormMapper not available",
                "message": "Form mapper is unavailable.",
                "filled_count": 0,
            }

        if snapshot is None and custom_fields is None:
            snapshot = await self._observe()

        # Gather fields from DOM if connected, else from custom_fields or fused UI elements
        fields: List[Dict[str, Any]] = []
        submit_target: Optional[Dict[str, Any]] = None
        dom_mode = False

        if custom_fields is not None:
            fields = custom_fields
        elif self._browser_ghost and self._browser_ghost._connected:
            dom_fields = await self._browser_ghost.get_form_fields()
            if dom_fields:
                fields = dom_fields
                dom_mode = True

        if not fields and snapshot is not None:
            fields, submit_target = self._extract_snapshot_form_fields(snapshot)

        matches = self._form_mapper.map_form_fields(fields)
        instructions = self._form_mapper.generate_vault_prefill_instructions(matches)

        filled: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        validation_errors: List[Dict[str, Any]] = []

        # Track duplicate field labels by popping occurrences in order
        label_buckets: Dict[str, List[Dict[str, Any]]] = {}
        field_by_label: Dict[str, Dict[str, Any]] = {}
        for f in fields:
            lbl = f.get("label", "")
            if lbl:
                label_buckets.setdefault(lbl, []).append(f)
                field_by_label.setdefault(lbl, f)

        async def _fill_target(field_meta: Dict[str, Any], label: str, val: str) -> None:
            if dom_mode and field_meta.get("selector"):
                await self._browser_ghost.fill_form({field_meta["selector"]: val})
            elif field_meta.get("center"):
                cx, cy = field_meta["center"]
                await self._emit_event(
                    "xray_target",
                    target_id=field_meta.get("som_id"),
                    bbox=field_meta.get("bbox"),
                    center=[cx, cy],
                    label=label,
                    action="fill_form",
                )
                self._mouse.click_at(cx, cy)
                await asyncio.sleep(0.05)
                self._keyboard.type_text(val)

        for item in instructions.get("pre_fill", []):
            key = item["key"]
            value = item["vault_value"]
            label = item["label"]
            validation = self._form_mapper.validate_value(key, value)
            if not validation["valid"]:
                validation_errors.append({"key": key, "label": label, "errors": validation["errors"]})
                continue

            bucket = label_buckets.get(label)
            field_meta = bucket.pop(0) if bucket else field_by_label.get(label, {})
            await _fill_target(field_meta, label, value)
            filled.append({
                "key": key,
                "label": label,
                "source": "structured_vault",
                "som_id": field_meta.get("som_id"),
            })

        # Check unmatched / missing vault fields against VectorStore for episodic/long-form answers
        filled_som_ids = {f["som_id"] for f in filled if f.get("som_id") is not None}
        filled_labels = {f["label"] for f in filled}
        structured_skip_words = ("phone", "mobile", "email", "mail", "zip", "postal", "date", "birth", "search", "url bar", "address bar")
        for field_meta in fields:
            label = field_meta.get("label", "")
            som_id = field_meta.get("som_id")
            if not label or StateMachine._is_non_form_chrome_label(label):
                continue
            if som_id is not None and som_id in filled_som_ids:
                continue
            if som_id is None and label in filled_labels:
                continue
            if any(w in label.lower() for w in structured_skip_words):
                skipped.append({"label": label, "reason": "No matching structured vault field"})
                continue
            if self._vector_store is not None:
                memories = self._vector_store.search(label, n_results=1)
                if memories and (memories[0].get("distance") is None or memories[0]["distance"] < 0.62):
                    answer = self._clean_vector_answer(memories[0].get("text", ""), label)
                    if answer:
                        await _fill_target(field_meta, label, answer)
                        filled.append({
                            "key": "vector_memory",
                            "label": label,
                            "source": "vector_store",
                            "som_id": som_id,
                        })
                        continue
            skipped.append({"label": label, "reason": "No matching vault or vector memory"})

        # Mandatory GUARDRAIL_CONFIRM pause before clicking Submit
        submit_status = "paused_before_submit" if submit_target else "complete"
        confirm_payload: Optional[Dict[str, Any]] = None
        if submit_target is not None:
            request_id = f"submit_{uuid.uuid4().hex[:8]}"
            confirm_payload = {
                "request_id": request_id,
                "action_type": "submit",
                "target_id": submit_target.get("som_id"),
                "target_label": submit_target.get("label", "Submit"),
                "center": submit_target.get("center"),
                "selector": submit_target.get("selector"),
                "risk_level": "confirm",
                "guardrail_reason": "Form submission requires explicit user approval before clicking Submit.",
                "reason": "Mandatory GUARDRAIL_CONFIRM pause before form submission",
            }
            await self._emit_event("confirm_required", **confirm_payload)
            if auto_submit and self._confirmation_handler is not None:
                approved = await self._confirmation_handler(confirm_payload)
                if approved:
                    cx, cy = submit_target["center"]
                    self._mouse.click_at(cx, cy)
                    submit_status = "submitted"
                else:
                    submit_status = "submit_cancelled"

        if filled:
            labels_preview = ", ".join(item["label"] for item in filled[:4])
            if len(filled) > 4:
                labels_preview += f", +{len(filled) - 4} more"
            message = f"Filled {len(filled)} form field(s) from memory ({labels_preview})."
            if submit_status == "paused_before_submit":
                message += " Paused before Submit — approve the guardrail card to submit."
            elif submit_status == "submitted":
                message += " Form submitted."
        elif fields:
            message = (
                f"Detected {len(fields)} form field(s), but found no matching values in your Memory Vault or Vector Memory. "
                "Add your details in Settings -> Memory Vault."
            )
        else:
            message = "No editable form fields were detected on the current screen."

        return {
            "status": submit_status,
            "message": message,
            "filled_count": len(filled),
            "filled": filled,
            "skipped": skipped,
            "validation_errors": validation_errors,
            "guardrail_confirm_needed": instructions.get("guardrail_confirm", []),
            "submit_target": submit_target,
            "confirm_request": confirm_payload,
        }

    async def _verify(
        self,
        action: VLMAction,
        pre_snapshot: PerceptionSnapshot,
        result: Optional[ExecutionResult] = None,
    ) -> tuple[bool, str]:
        """Verify that the action produced the expected UI state change."""
        if result is not None and not result.success:
            return False, result.error or "Execution failed"

        if action.action_type in {ActionType.OPEN_FOLDER, ActionType.OPEN_APP, ActionType.NAVIGATE}:
            # Allow newly launched OS windows / browser tabs time to appear and gain focus before next OBSERVE
            await asyncio.sleep(1.2)
            return True, f"{action.action_type.value} succeeded"

        if action.action_type in {ActionType.WAIT, ActionType.FILL_FORM, ActionType.PRESS_KEY, ActionType.HOTKEY}:
            return True, f"{action.action_type.value} succeeded"

        await asyncio.sleep(0.25)

        if self._screen_capture is None:
            return True, "No screen capture available for post-action SSIM; trusting execution result"

        post_result = await asyncio.to_thread(self._screen_capture.capture, 1)
        post_image = post_result.image
        ssim_score = self._compute_ssim(pre_snapshot.image, post_image)

        if ssim_score > 0.99:
            logger.warning(f"Verification: SSIM={ssim_score:.4f} (no visible change detected)")
            return False, f"SSIM={ssim_score:.4f} (no visible UI change)"
        logger.info(f"Verification: SSIM={ssim_score:.4f} (UI state changed)")
        return True, f"SSIM={ssim_score:.4f} (state changed)"

    def _compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute Structural Similarity Index (SSIM) between two images."""
        if img1.shape != img2.shape:
            if CV2_AVAILABLE:
                img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
            else:
                from PIL import Image
                pil_img = Image.fromarray(img2.astype(np.uint8)).resize((img1.shape[1], img1.shape[0]))
                img2 = np.array(pil_img)

        if CV2_AVAILABLE:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
            C1 = (0.01 * 255) ** 2
            C2 = (0.03 * 255) ** 2

            mu1 = cv2.GaussianBlur(gray1, (11, 11), 1.5)
            mu2 = cv2.GaussianBlur(gray2, (11, 11), 1.5)
            mu1_sq = mu1 ** 2
            mu2_sq = mu2 ** 2
            mu1_mu2 = mu1 * mu2

            sigma1_sq = cv2.GaussianBlur(gray1 ** 2, (11, 11), 1.5) - mu1_sq
            sigma2_sq = cv2.GaussianBlur(gray2 ** 2, (11, 11), 1.5) - mu2_sq
            sigma12 = cv2.GaussianBlur(gray1 * gray2, (11, 11), 1.5) - mu1_mu2

            ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
                (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
            )
            return float(np.mean(ssim_map))

        # Pure-NumPy fallback SSIM when cv2 is absent
        g1 = np.mean(img1.astype(np.float64), axis=2) if img1.ndim == 3 else img1.astype(np.float64)
        g2 = np.mean(img2.astype(np.float64), axis=2) if img2.ndim == 3 else img2.astype(np.float64)
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        mu1 = float(np.mean(g1))
        mu2 = float(np.mean(g2))
        var1 = float(np.var(g1))
        var2 = float(np.var(g2))
        cov = float(np.mean((g1 - mu1) * (g2 - mu2)))
        return float(((2 * mu1 * mu2 + C1) * (2 * cov + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (var1 + var2 + C2)))

    def _build_result(self, status: str, message: str = "") -> Dict[str, Any]:
        """Build the final result dictionary."""
        return {
            "status": status,
            "message": message,
            "task": self.current_task,
            "iterations": self.iteration,
            "state": self.state.value,
            "history": [
                {
                    "action": r.action.action_type.value,
                    "target_id": r.action.target_id,
                    "value": r.action.value,
                    "success": r.success,
                    "verification_passed": r.verification_passed,
                    "verification_details": r.verification_details,
                    "duration_ms": r.duration_ms,
                    "error": r.error,
                    "metadata": r.metadata,
                }
                for r in self.history
            ],
        }

    def set_interrupt_bus(self, bus: Any) -> None:
        """Set the interrupt bus for pause/resume support."""
        self._interrupt_bus = bus


async def run_task(task: str, vlm_provider: str = "gemini") -> Dict[str, Any]:
    """Run a task autonomously."""
    sm = StateMachine(vlm_provider=vlm_provider)
    return await sm.execute_task(task)
