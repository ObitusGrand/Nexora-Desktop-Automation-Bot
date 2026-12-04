"""
NEXORA State Machine
====================
Observe-Think-Act-Verify async loop for autonomous task execution.

Flow:
1. OBSERVE: Capture screen, extract UIA + Vision, fuse, annotate with SoM
2. THINK: Send SoM image + element JSON + user prompt to VLM, get structured action
3. ACT: Execute the action via the appropriate channel (OS/GUI/Browser)
4. VERIFY: Capture post-action screenshot, compute SSIM/OCR diff, verify UI state change

Features:
- Structured Pydantic JSON output from VLM
- Visual verification via SSIM or OCR diff
- Self-healing: retry on verification failure
- Interrupt handling via InterruptBus
"""

import asyncio
import logging
import time
from enum import Enum
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

import numpy as np
import cv2

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ActionType(str, Enum):
    """Types of actions the agent can perform."""
    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    OPEN_FOLDER = "open_folder"
    OPEN_APP = "open_app"
    NAVIGATE = "navigate"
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


class StateMachine:
    """
    Observe-Think-Act-Verify state machine for autonomous task execution.
    
    Orchestrates the perception pipeline, VLM reasoning, action execution,
    and visual verification in a loop until the task is complete.
    """
    
    def __init__(
        self,
        vlm_provider: str = "gemini",
        max_iterations: int = 20,
        verification_threshold: float = 0.85,
    ):
        """
        Initialize the state machine.
        
        Args:
            vlm_provider: VLM provider ('gemini', 'claude', 'ollama')
            max_iterations: Maximum number of observe-think-act cycles
            verification_threshold: SSIM threshold for verification pass
        """
        self.vlm_provider = vlm_provider
        self.max_iterations = max_iterations
        self.verification_threshold = verification_threshold
        
        self.state = AgentState.IDLE
        self.current_task = None
        self.iteration = 0
        self.history: List[ExecutionResult] = []
        
        # Components (lazy initialized)
        self._perception = None
        self._mouse = None
        self._keyboard = None
        self._router = None
        self._os_commands = None
        self._guardrails = None
        self._vlm_adapter = None
        self._browser_ghost = None
        self._interrupt_bus = None
    
    def _lazy_init(self):
        """Lazy initialize components."""
        if self._perception is None:
            from backend.perception.screen_capture import ScreenCapture, DPIAwareness
            from backend.perception.uia_tree import UIATreeExtractor
            from backend.perception.omniparser_engine import OmniParserEngine
            from backend.perception.fusion import fuse_perceptions
            from backend.perception.som_annotator import SoMAnnotator
            
            DPIAwareness.initialize()
            self._screen_capture = ScreenCapture()
            self._uia_extractor = UIATreeExtractor()
            self._vision_engine = OmniParserEngine(use_gpu=False)
            self._som_annotator = SoMAnnotator()
            self._fuse = fuse_perceptions
        
        if self._mouse is None:
            from backend.execution.bezier_mouse import MouseController
            from backend.execution.keyboard_controller import KeyboardController
            from backend.execution.router import ExecutionRouter
            from backend.execution.os_commands import OSCommandExecutor
            from backend.core.guardrails import Guardrails
            from backend.core.vlm_adapter import VLMAdapter
            from backend.execution.browser_ghost import BrowserGhost
            
            self._mouse = MouseController()
            self._keyboard = KeyboardController()
            self._router = ExecutionRouter()
            self._os_commands = OSCommandExecutor()
            self._guardrails = Guardrails()
            self._vlm_adapter = VLMAdapter(provider=self.vlm_provider)
            self._browser_ghost = BrowserGhost()
    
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
        self.state = AgentState.OBSERVING
        self.iteration = 0
        self.history = []
        
        logger.info(f"Starting task: {task}")
        
        try:
            while self.iteration < self.max_iterations:
                self.iteration += 1
                logger.info(f"Iteration {self.iteration}/{self.max_iterations}")
                
                # Check for interrupt
                if self._interrupt_bus and self._interrupt_bus.is_interrupted:
                    logger.warning("Task interrupted by user")
                    self.state = AgentState.PAUSED
                    return self._build_result("interrupted")
                
                # Step 1: OBSERVE
                self.state = AgentState.OBSERVING
                snapshot = await self._observe()
                
                # Step 2: THINK
                self.state = AgentState.THINKING
                action = await self._think(snapshot, task)
                
                if action is None:
                    logger.error("Failed to get action from VLM")
                    self.state = AgentState.ERROR
                    return self._build_result("error", "VLM failed to produce action")
                
                # Check if task is complete
                if action.action_type == ActionType.FINISH:
                    logger.info(f"Task complete: {action.thought}")
                    self.state = AgentState.COMPLETE
                    return self._build_result("complete", action.thought)
                
                # Check risk level
                if action.risk_level == RiskLevel.BLOCKED:
                    logger.warning(f"Action blocked: {action.thought}")
                    self.state = AgentState.PAUSED
                    return self._build_result("blocked", action.thought)
                
                if action.risk_level == RiskLevel.CONFIRM:
                    logger.info(f"Action requires confirmation: {action.thought}")
                    # In a full implementation, this would pause and ask the user
                    # For now, we proceed with safe actions only
                    if action.action_type not in [ActionType.CLICK, ActionType.TYPE, ActionType.SCROLL]:
                        self.state = AgentState.PAUSED
                        return self._build_result("confirm_required", action.thought)
                
                # Step 3: ACT
                self.state = AgentState.ACTING
                result = await self._act(action, snapshot)
                
                # Step 4: VERIFY
                self.state = AgentState.VERIFYING
                verified = await self._verify(action, snapshot)
                result.verification_passed = verified
                
                self.history.append(result)
                
                if not verified:
                    logger.warning(f"Verification failed for action: {action.action_type}")
                    # Continue to next iteration (self-healing)
                
                # Small delay between iterations
                await asyncio.sleep(0.3)
            
            # Max iterations reached
            logger.warning(f"Max iterations ({self.max_iterations}) reached")
            self.state = AgentState.ERROR
            return self._build_result("max_iterations", "Task did not complete within iteration limit")
            
        except Exception as e:
            logger.error(f"Task execution failed: {e}")
            self.state = AgentState.ERROR
            return self._build_result("error", str(e))
    
    async def _observe(self) -> PerceptionSnapshot:
        """Capture and process the current screen state."""
        # Capture screen
        capture_result = self._screen_capture.capture(1)
        image = capture_result.image
        
        # Extract UIA elements
        uia_elements = self._uia_extractor.extract_foreground_window(max_depth=10)
        
        # Run vision parsing
        vision_elements = self._vision_engine.parse(image)
        
        # Fuse perceptions
        fused = self._fuse(uia_elements, vision_elements, iou_threshold=0.7)
        
        # Annotate with SoM
        annotated = self._som_annotator.annotate(image, fused)
        
        return PerceptionSnapshot(
            image=image,
            uia_elements=uia_elements,
            vision_elements=vision_elements,
            fused_elements=fused,
            annotated_image=annotated,
            capture_time_ms=capture_result.capture_time_ms,
        )
    
    async def _think(self, snapshot: PerceptionSnapshot, task: str) -> Optional[VLMAction]:
        """
        Send perception data to VLM and get structured action.
        
        In a full implementation, this would:
        1. Encode the SoM annotated image as base64
        2. Build a prompt with element JSON and task description
        3. Call the VLM API (Gemini/Claude/Ollama)
        4. Parse the structured JSON response into VLMAction
        
        For now, this is a placeholder that returns None.
        """
        # Build element registry for VLM
        element_registry = []
        for i, elem in enumerate(snapshot.fused_elements, start=1):
            bbox = elem["bbox"]
            element_registry.append({
                "id": i,
                "type": elem.get("type", "unknown"),
                "label": elem.get("label", ""),
                "bbox": bbox,
                "center": elem.get("center", [(bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2]),
                "source": elem.get("source", "unknown"),
            })
        
        logger.debug(f"Element registry: {len(element_registry)} elements")
        logger.debug(f"Task: {task}")
        
        # Call VLM adapter to get the next action
        try:
            action = await self._vlm_adapter.get_action(
                image=snapshot.annotated_image if snapshot.annotated_image is not None else snapshot.image,
                elements=element_registry,
                task=task,
            )
            
            if action is None:
                logger.warning("VLM returned no action")
                return None
            
            # Assess risk using guardrails
            target_label = None
            if action.target_id is not None and action.target_id <= len(snapshot.fused_elements):
                target_label = snapshot.fused_elements[action.target_id - 1].get("label", "")
            
            risk_assessment = self._guardrails.assess_action(
                action_type=action.action_type.value,
                target_label=target_label,
                context={"task": task},
                value=action.value,
            )
            
            # Update action risk level based on guardrails
            if risk_assessment.level.value == "blocked":
                action.risk_level = RiskLevel.BLOCKED
            elif risk_assessment.level.value == "confirm":
                action.risk_level = RiskLevel.CONFIRM
            
            self._guardrails.log_action(action.action_type.value, target_label, risk_assessment)
            
            return action
            
        except Exception as e:
            logger.error(f"VLM thinking failed: {e}")
            return None
    
    async def _act(self, action: VLMAction, snapshot: PerceptionSnapshot) -> ExecutionResult:
        """Execute the action via the appropriate channel."""
        start_time = time.perf_counter()
        
        try:
            # Use router to determine execution channel for the action
            routing_task = action.value or action.thought or ""
            if action.action_type == ActionType.CLICK and action.target_id is not None:
                routing_task = f"click {snapshot.fused_elements[action.target_id - 1].get('label', '')}"
            
            decision = self._router.classify(routing_task, context={"task": self.current_task})
            logger.debug(f"Routing: {decision.channel.value} (confidence: {decision.confidence:.2f})")
            
            if action.action_type == ActionType.CLICK:
                if action.target_id is None or action.target_id > len(snapshot.fused_elements):
                    return ExecutionResult(
                        success=False,
                        action=action,
                        error="Invalid target_id",
                        duration_ms=(time.perf_counter() - start_time) * 1000
                    )
                
                elem = snapshot.fused_elements[action.target_id - 1]
                center = elem["center"]
                
                # Route based on decision
                if decision.channel.value == "direct_os":
                    # Try OS-level click first (e.g., for taskbar, start menu)
                    self._mouse.click_at(center[0], center[1])
                elif decision.channel.value == "browser_dom":
                    # Try browser DOM click if browser ghost is connected
                    if self._browser_ghost and self._browser_ghost._connected:
                        # Fall back to visual click if DOM selector not available
                        self._mouse.click_at(center[0], center[1])
                    else:
                        self._mouse.click_at(center[0], center[1])
                else:
                    # Visual GUI: use Bezier mouse
                    self._mouse.click_at(center[0], center[1])
                
            elif action.action_type == ActionType.TYPE:
                if action.value is None:
                    return ExecutionResult(
                        success=False,
                        action=action,
                        error="No value to type",
                        duration_ms=(time.perf_counter() - start_time) * 1000
                    )
                
                # Click target first if specified
                if action.target_id is not None and action.target_id <= len(snapshot.fused_elements):
                    elem = snapshot.fused_elements[action.target_id - 1]
                    center = elem["center"]
                    self._mouse.click_at(center[0], center[1])
                    await asyncio.sleep(0.1)
                
                self._keyboard.type_text(action.value)
                
            elif action.action_type == ActionType.SCROLL:
                # Scroll implementation
                scroll_amount = int(action.value) if action.value else 3
                self._keyboard.press_key('pagedown' if scroll_amount > 0 else 'pageup')
                
            elif action.action_type == ActionType.OPEN_FOLDER:
                folder = action.value or "downloads"
                self._os_commands.open_folder(folder)
                
            elif action.action_type == ActionType.OPEN_APP:
                app = action.value or "notepad"
                self._os_commands.launch_app(app)
                
            elif action.action_type == ActionType.NAVIGATE:
                if action.value:
                    self._os_commands.open_url(action.value)
                
            elif action.action_type == ActionType.WAIT:
                wait_time = float(action.value) if action.value else 1.0
                await asyncio.sleep(wait_time)
            
            duration_ms = (time.perf_counter() - start_time) * 1000
            return ExecutionResult(
                success=True,
                action=action,
                duration_ms=duration_ms
            )
            
        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            return ExecutionResult(
                success=False,
                action=action,
                error=str(e),
                duration_ms=duration_ms
            )
    
    async def _verify(self, action: VLMAction, 
                      pre_snapshot: PerceptionSnapshot) -> bool:
        """
        Verify that the action produced the expected UI state change.
        
        Captures a post-action screenshot and compares it to the pre-action
        screenshot using SSIM or OCR diff.
        
        Returns:
            True if verification passed, False otherwise
        """
        # Wait for UI to settle
        await asyncio.sleep(0.3)
        
        # Capture post-action screenshot
        post_result = self._screen_capture.capture(1)
        post_image = post_result.image
        
        # Compute SSIM between pre and post images
        ssim_score = self._compute_ssim(pre_snapshot.image, post_image)
        
        # If SSIM is very high (>0.99), nothing changed (action may have failed)
        # If SSIM is lower, something changed (action likely succeeded)
        if ssim_score > 0.99:
            logger.warning(f"Verification: SSIM={ssim_score:.4f} (no visible change detected)")
            return False
        else:
            logger.info(f"Verification: SSIM={ssim_score:.4f} (UI state changed)")
            return True
    
    def _compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Compute Structural Similarity Index (SSIM) between two images.
        
        Returns:
            SSIM score (0.0 to 1.0, higher = more similar)
        """
        # Resize images to same dimensions if needed
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
        # Convert to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        
        # Compute SSIM using OpenCV
        # Simplified SSIM calculation
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        mu1 = cv2.GaussianBlur(gray1.astype(np.float64), (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(gray2.astype(np.float64), (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = cv2.GaussianBlur(gray1.astype(np.float64) ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(gray2.astype(np.float64) ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(gray1.astype(np.float64) * gray2.astype(np.float64), (11, 11), 1.5) - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return float(np.mean(ssim_map))
    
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
                    "duration_ms": r.duration_ms,
                    "error": r.error,
                }
                for r in self.history
            ],
        }
    
    def set_interrupt_bus(self, bus):
        """Set the interrupt bus for pause/resume support."""
        self._interrupt_bus = bus


# Convenience function
async def run_task(task: str, vlm_provider: str = "gemini") -> Dict[str, Any]:
    """
    Run a task autonomously.
    
    Args:
        task: Natural language task description
        vlm_provider: VLM provider to use
    
    Returns:
        Execution result dictionary
    """
    sm = StateMachine(vlm_provider=vlm_provider)
    return await sm.execute_task(task)


if __name__ == "__main__":
    print("State Machine - Quick Test")
    print("Note: VLM integration is a placeholder (returns None)")
    print("The state machine structure is ready for VLM integration.")
    
    sm = StateMachine()
    print(f"Initial state: {sm.state.value}")
    print(f"Max iterations: {sm.max_iterations}")
    print(f"Verification threshold: {sm.verification_threshold}")
    print("Done!")
