"""
Phase 7 End-to-End Orchestration & Cross-Module Integration Tests
=================================================================
Verifies core bug fixes, StateMachine + Perception + MemoryVault + Guardrails +
VoiceController + ShadowLearning + NexoraOrchestrator integration using clean
offline fakes/mocks where external hardware, browsers, or API keys are absent.
"""

import asyncio
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.guardrails import Guardrails, RiskLevel
from backend.core.interrupt_bus import InterruptBus, InterruptSource, create_interrupt_bus
from backend.core.orchestrator import NexoraOrchestrator
from backend.core.state_machine import ActionType, AgentState, StateMachine, VLMAction
from backend.core.vlm_adapter import VLMAdapter
from backend.execution.router import ExecutionChannel, ExecutionRouter
from backend.memory_vault.form_mapper import FormMapper
from backend.memory_vault.structured_db import CRYPTOGRAPHY_AVAILABLE, StructuredVault
from backend.perception.perception_pipeline import PerceptionPipeline, PerceptionResult
from backend.shadow_learning.shadow_pipeline import ShadowLearningPipeline
from backend.shadow_learning.task_scheduler import ShadowLearningScheduler
from backend.voice.stt_engine import STTEngine
from backend.voice.tts_engine import TTSStreamer
from backend.voice.vad_bargein import BargeInController, SileroVAD, VADPipeline, VADResult, VADState
from backend.voice.voice_pipeline import VoiceController


class InMemoryVault:
    """Lightweight in-memory vault stand-in when cryptography isn't installed."""

    STANDARD_FIELDS = StructuredVault.STANDARD_FIELDS if hasattr(StructuredVault, "STANDARD_FIELDS") else {
        "full_name": "Full name",
        "email": "Email address",
        "phone": "Phone number",
        "university": "University/Institution",
        "prn": "PRN/Roll number",
        "github_url": "GitHub URL",
        "linkedin_url": "LinkedIn URL",
        "address": "Physical address",
    }

    def __init__(self):
        self._data = {}

    def set_field(self, field_name, value, field_type="text", metadata=None):
        self._data[field_name] = value
        return True

    def get_field(self, field_name):
        return self._data.get(field_name)

    def get_all_fields(self):
        return dict(self._data)

    def delete_field(self, field_name):
        return self._data.pop(field_name, None) is not None

    def get_vault_stats(self):
        return {
            "total_fields": len(self._data),
            "standard_fields": len(self.STANDARD_FIELDS),
            "filled_fields": len(self._data),
        }


class InMemoryVectorStore:
    """Deterministic vector store stand-in for offline tests."""

    def __init__(self):
        self.memories = []

    def add_memory(self, text, metadata=None, memory_id=None):
        mid = memory_id or f"mem_{len(self.memories) + 1}"
        self.memories.append({"id": mid, "text": text, "metadata": metadata or {}})
        return mid

    def search(self, query, n_results=3, filter_metadata=None):
        q_words = set(query.lower().split())
        scored = []
        for mem in self.memories:
            m_words = set(mem["text"].lower().split())
            overlap = len(q_words & m_words)
            dist = 0.2 if overlap > 0 else 0.9
            scored.append({**mem, "distance": dist})
        scored.sort(key=lambda m: m["distance"])
        return scored[:n_results]


class FakePerception:
    """Offline PerceptionPipeline stub returning deterministic elements and changing frames."""

    def __init__(self):
        self.call_count = 0
        self.screen_capture = self
        self._last_result = None

    def capture(self, monitor_index=1, region=None):
        self.call_count += 1
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        # Change frame brightness across captures so SSIM verification detects UI change
        img[:, :, :] = min(250, self.call_count * 60)
        return SimpleNamespace(
            image=img,
            monitor=SimpleNamespace(index=1, width=300, height=200, dpi_scale=1.0),
            capture_time_ms=2.0,
        )

    def perceive(self, prompt=None, region=None):
        cap = self.capture()
        elements = [
            {
                "som_id": 1,
                "source": "uia",
                "type": "Edit",
                "label": "Enter your Full Name",
                "bbox": [10, 10, 200, 40],
                "center": [105, 25],
            },
            {
                "som_id": 2,
                "source": "uia",
                "type": "Edit",
                "label": "Email Address",
                "bbox": [10, 50, 200, 80],
                "center": [105, 65],
            },
            {
                "som_id": 3,
                "source": "uia",
                "type": "Edit",
                "label": "PRN / Roll Number",
                "bbox": [10, 90, 200, 120],
                "center": [105, 105],
            },
            {
                "som_id": 4,
                "source": "uia",
                "type": "Edit",
                "label": "Describe your experience with AI projects",
                "bbox": [10, 130, 200, 160],
                "center": [105, 145],
            },
            {
                "som_id": 5,
                "source": "uia",
                "type": "Button",
                "label": "Submit",
                "bbox": [10, 170, 90, 195],
                "center": [50, 182],
            },
        ]
        res = PerceptionResult(
            image=cap.image,
            annotated_image=cap.image.copy(),
            uia_elements=elements,
            vision_elements=[],
            fused_elements=elements,
            capture_time_ms=2.0,
            total_time_ms=4.0,
        )
        self._last_result = res
        return res

    def close(self):
        pass


class TestCrossModuleFixes(unittest.TestCase):
    def test_interrupt_bus_instantiates_without_running_loop_and_aliases(self):
        bus = create_interrupt_bus()
        self.assertFalse(bus.is_halted)
        self.assertFalse(bus.is_interrupted)
        bus.trigger(InterruptSource.PANIC_HOTKEY, "test halt")
        self.assertTrue(bus.is_halted)
        self.assertTrue(bus.is_interrupted)
        bus.clear()
        self.assertFalse(bus.is_halted)

    def test_vlm_adapter_prompt_and_parse(self):
        adapter = VLMAdapter(provider="gemini", api_key="test-key")
        elements = [
            {"id": 1, "type": "Button", "label": "Next", "bbox": [10, 10, 50, 30], "center": [30, 20]}
        ]
        prompt = adapter._build_prompt(
            elements,
            "Click Next",
            history=[{"action": "open_folder", "target_id": None, "value": "downloads", "success": True, "verification_passed": True}],
        )
        self.assertIn("PREVIOUS ACTIONS:", prompt)
        self.assertIn("fill_form", prompt)

        action = adapter._parse_response(
            '```json\n{"thought":"click next","action_type":"click","target_id":1,"risk_level":"safe","confidence":0.95}\n```'
        )
        self.assertIsNotNone(action)
        self.assertEqual(action.action_type, ActionType.CLICK)
        self.assertEqual(action.target_id, 1)

    def test_form_mapper_aliases_and_confidence(self):
        vault = InMemoryVault()
        vault.set_field("full_name", "Aarav Patel")
        vault.set_field("email", "aarav@example.com")
        vault.set_field("prn", "202400123")
        vault.set_field("github_url", "https://github.com/aarav")

        mapper = FormMapper(vault=vault)
        matches = mapper.map_form_fields([
            {"label": "Enter your Full Name"},
            {"label": "Email Address"},
            {"label": "Enter your Roll Number / PRN"},
            {"label": "GitHub Profile"},
        ])
        instructions = mapper.generate_vault_prefill_instructions(matches)
        prefilled_keys = {item["key"]: item["vault_value"] for item in instructions["pre_fill"]}
        self.assertEqual(prefilled_keys["name"], "Aarav Patel")
        self.assertEqual(prefilled_keys["email"], "aarav@example.com")
        self.assertEqual(prefilled_keys["prn_roll"], "202400123")
        self.assertEqual(prefilled_keys["github"], "https://github.com/aarav")

    @unittest.skipUnless(CRYPTOGRAPHY_AVAILABLE, "cryptography not installed")
    def test_encrypted_structured_vault_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            from cryptography.fernet import Fernet
            db_path = Path(tmpdir) / "test_vault.db"
            vault = StructuredVault(db_path=str(db_path), master_key=Fernet.generate_key())
            self.assertTrue(vault.set_field("full_name", "Neha Sharma"))
            self.assertEqual(vault.get_field("full_name"), "Neha Sharma")


class TestPhase7Orchestration(unittest.IsolatedAsyncioTestCase):
    def _build_orchestrator(self, vlm_actions=None):
        vault = InMemoryVault()
        vault.set_field("full_name", "Riya Verma")
        vault.set_field("email", "riya@example.com")
        vault.set_field("prn", "12345678")

        vector_store = InMemoryVectorStore()
        vector_store.add_memory(
            "Q: Describe your experience with AI projects\nA: Built Nexora desktop agent with multimodal VLM perception."
        )

        form_mapper = FormMapper(vault=vault)
        shadow = ShadowLearningPipeline(vault=vault, mapper=form_mapper, auto_save=False)
        perception = FakePerception()
        mouse = MagicMock()
        keyboard = MagicMock()
        os_commands = MagicMock()
        os_commands.open_folder.return_value = True
        os_commands.launch_app.return_value = True
        os_commands.open_url.return_value = True
        os_commands.search_files.return_value = []

        vlm_adapter = MagicMock()
        actions = list(vlm_actions or [
            VLMAction(thought="Click Next", action_type=ActionType.CLICK, target_id=5, risk_level=RiskLevel.SAFE),
            VLMAction(thought="All done", action_type=ActionType.FINISH, risk_level=RiskLevel.SAFE),
        ])
        vlm_adapter.get_action = AsyncMock(side_effect=actions)

        bus = create_interrupt_bus()
        scheduler = ShadowLearningScheduler()

        orch = NexoraOrchestrator(
            interrupt_bus=bus,
            os_commands=os_commands,
            mouse=mouse,
            keyboard=keyboard,
            perception_pipeline=perception,
            vlm_adapter=vlm_adapter,
            vault=vault,
            vector_store=vector_store,
            form_mapper=form_mapper,
            shadow_pipeline=shadow,
            scheduler=scheduler,
            confirmation_timeout_s=5.0,
        )
        return orch, mouse, keyboard, os_commands, vault

    async def test_direct_os_fast_path_vs_compound_state_machine(self):
        orch, mouse, _, os_commands, _ = self._build_orchestrator(
            vlm_actions=[
                VLMAction(thought="Open downloads", action_type=ActionType.OPEN_FOLDER, value="downloads"),
                VLMAction(thought="Click Next", action_type=ActionType.CLICK, target_id=1),
                VLMAction(thought="Done", action_type=ActionType.FINISH),
            ]
        )
        await orch.start()
        try:
            # Single-step OS command should bypass VLM loop
            res1 = await orch.execute_command("Open my Downloads folder")
            self.assertEqual(res1["status"], "complete")
            self.assertEqual(res1["channel"], ExecutionChannel.DIRECT_OS.value)
            os_commands.open_folder.assert_called_once_with("downloads")

            # Compound task should run through StateMachine loop
            res2 = await orch.execute_command("Open my Downloads folder, then switch to browser and click Next")
            self.assertEqual(res2["status"], "complete")
            self.assertEqual(os_commands.open_folder.call_count, 2)
            mouse.click_at.assert_called_once_with(105, 25)
        finally:
            await orch.shutdown()

    async def test_guardrail_confirmation_pause_and_approval(self):
        # Target id 5 is "Submit" button -> Guardrails marks CONFIRM
        orch, mouse, _, _, _ = self._build_orchestrator(
            vlm_actions=[
                VLMAction(thought="Submit form", action_type=ActionType.CLICK, target_id=5),
                VLMAction(thought="Finished", action_type=ActionType.FINISH),
            ]
        )
        events = []
        orch.subscribe(events.append)
        await orch.start()
        try:
            task = asyncio.create_task(orch.execute_command("Click Submit button"))
            # Wait briefly until confirm_required is emitted
            for _ in range(50):
                pending = orch.get_pending_confirmations()
                if pending:
                    break
                await asyncio.sleep(0.02)

            pending = orch.get_pending_confirmations()
            self.assertEqual(len(pending), 1)
            req_id = pending[0]["request_id"]
            self.assertEqual(pending[0]["target_label"], "Submit")

            # Approve the action
            ok = await orch.resolve_confirmation(req_id, approved=True)
            self.assertTrue(ok)

            result = await task
            self.assertEqual(result["status"], "complete")
            mouse.click_at.assert_called_once_with(50, 182)
            event_types = [e["type"] for e in events]
            self.assertIn("confirm_required", event_types)
            self.assertIn("xray_target", event_types)
            self.assertIn("confirm_resolved", event_types)
        finally:
            await orch.shutdown()

    async def test_form_autofill_populates_vault_and_vector_and_pauses_at_submit(self):
        orch, mouse, keyboard, _, _ = self._build_orchestrator()
        events = []
        orch.subscribe(events.append)
        await orch.start()
        try:
            res = await orch.execute_command("Nexora, fill out this form")
            self.assertEqual(res["channel"], "form_autofill")
            self.assertEqual(res["status"], "paused_before_submit")
            self.assertEqual(res["filled_count"], 4)

            typed_values = [call.args[0] for call in keyboard.type_text.call_args_list]
            self.assertIn("Riya Verma", typed_values)
            self.assertIn("riya@example.com", typed_values)
            self.assertIn("12345678", typed_values)
            self.assertTrue(any("multimodal VLM perception" in v for v in typed_values))

            # Ensure Submit button (50, 182) was NOT clicked automatically
            clicked_coords = [call.args for call in mouse.click_at.call_args_list]
            self.assertNotIn((50, 182), clicked_coords)
            self.assertTrue(any(e["type"] == "confirm_required" and e["action_type"] == "submit" for e in events))
        finally:
            await orch.shutdown()

    async def test_shadow_learning_proposal_and_acceptance(self):
        orch, _, _, _, vault = self._build_orchestrator()
        events = []
        orch.subscribe(events.append)
        await orch.start()
        try:
            # Capture an unknown field ("GitHub Profile")
            capture = orch.record_manual_fill("GitHub Profile", "https://github.com/riya-dev")
            self.assertIsNotNone(capture)
            await asyncio.sleep(0.02)

            # Because auto_save=False, vault should NOT have github yet until accepted
            self.assertIsNone(vault.get_field("github"))
            proposals = capture["pending_proposals"]
            self.assertEqual(len(proposals), 1)
            prop_id = proposals[0]["proposal_id"]

            # Accept proposal
            accepted = await orch.resolve_memory_proposal(prop_id, accepted=True)
            self.assertTrue(accepted)
            self.assertEqual(vault.get_field("github"), "https://github.com/riya-dev")
            self.assertTrue(any(e["type"] == "memory_proposal" for e in events))
            self.assertTrue(any(e["type"] == "memory_proposal_resolved" and e["accepted"] for e in events))
        finally:
            await orch.shutdown()

    async def test_voice_pipeline_fillers_backchannel_and_bargein(self):
        orch, _, _, os_commands, _ = self._build_orchestrator()
        await orch.start()
        try:
            # 1. Filler stripping + command execution
            cleaned = await orch.voice.process_transcript("um please uh open downloads", duration_ms=900)
            self.assertEqual(cleaned, "please open downloads")
            os_commands.open_folder.assert_called_once_with("downloads")

            # 2. Backchannel suppression during TTS playback
            orch.voice.tts.is_playing = lambda: True
            suppressed = await orch.voice.process_transcript("okay", duration_ms=250)
            self.assertIsNone(suppressed)

            # 3. Barge-in flush (<50ms) when sustained speech occurs during TTS
            orch.voice.tts.stop = MagicMock()
            orch.voice.tts.clear_queue = MagicMock()
            # Force deterministic speech detection across 200ms (7 x 30ms frames)
            orch.voice.vad.vad.analyze = MagicMock(
                side_effect=[
                    VADResult(
                        is_speech=True,
                        probability=0.92,
                        state=VADState.SPEECH,
                        duration_ms=(i + 1) * 30,
                        should_barge_in=False,
                        timestamp=time.time(),
                    )
                    for i in range(8)
                ]
            )
            loud_chunk = np.full(480, 20000, dtype=np.int16)
            triggered = False
            for _ in range(8):
                res = await orch.voice.process_audio_chunk(loud_chunk)
                if res.should_barge_in:
                    triggered = True
                    break

            self.assertTrue(triggered)
            orch.voice.tts.stop.assert_called()
            orch.voice.tts.clear_queue.assert_called()
            self.assertTrue(orch.interrupt_bus.is_halted)
            self.assertEqual(orch.interrupt_bus.last_interrupt.source, InterruptSource.VOICE_BARGEIN)
        finally:
            await orch.shutdown()

    async def test_scheduler_integration(self):
        orch, _, _, _, _ = self._build_orchestrator()
        await orch.start()
        try:
            orch.schedule_command_task("daily_check", "open downloads", trigger="interval", seconds=3600)
            status = orch.get_status()
            task_ids = [t["task_id"] for t in status["scheduled_tasks"]]
            self.assertIn("daily_check", task_ids)
            self.assertTrue(orch.unschedule_command_task("daily_check"))
        finally:
            await orch.shutdown()

    async def test_confirmation_denial_and_task_cancellation(self):
        orch, mouse, _, _, _ = self._build_orchestrator(
            vlm_actions=[
                VLMAction(thought="Submit form", action_type=ActionType.CLICK, target_id=5),
                VLMAction(thought="Finished", action_type=ActionType.FINISH),
            ]
        )
        await orch.start()
        try:
            # 1. Denial prevents click
            task = asyncio.create_task(orch.execute_command("Click Submit button"))
            for _ in range(50):
                if orch.get_pending_confirmations():
                    break
                await asyncio.sleep(0.02)
            req_id = orch.get_pending_confirmations()[0]["request_id"]
            await orch.resolve_confirmation(req_id, approved=False)
            res = await task
            self.assertEqual(res["status"], "confirmation_denied")
            mouse.click_at.assert_not_called()

            # 2. Task cancellation via cancel_active_task
            orch.state_machine._vlm_adapter.get_action = AsyncMock(
                side_effect=[VLMAction(thought="Submit form", action_type=ActionType.CLICK, target_id=5)]
            )
            task2 = asyncio.create_task(orch.execute_command("Click Submit button"))
            for _ in range(50):
                if orch.get_pending_confirmations():
                    break
                await asyncio.sleep(0.02)
            cancelled = await orch.cancel_active_task("User pressed panic")
            self.assertTrue(cancelled)
            res2 = await task2
            self.assertEqual(res2["status"], "interrupted")
        finally:
            await orch.shutdown()


if __name__ == "__main__":
    unittest.main()
