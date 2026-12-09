"""
Comprehensive Tests for Backend Repairs & Phase 4 Shadow Learning by Demonstration
================================================================================
Verifies:
- Repaired bugs in Guardrails, Router, VLMClient, VLMAdapter, SoMAnnotator,
  BezierMouse, KeyboardController, StructuredVault, STTEngine, ShadowLearningPipeline
- EventRecorder 300x300 cursor crop capture
- TraceAbstractor parameterized SkillTemplate compilation & persistence
- PatternMiner 4-step x 3-repeat workflow detection + 4th-run replay (Verification Gate 4.3)
"""

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.guardrails import Guardrails, RiskLevel
from backend.core.interrupt_bus import create_interrupt_bus
from backend.core.orchestrator import NexoraOrchestrator
from backend.core.state_machine import ActionType
from backend.core.vlm_adapter import VLMAdapter
from backend.execution.bezier_mouse import BezierCursor
from backend.execution.keyboard_controller import KeyboardController
from backend.execution.router import ExecutionChannel, ExecutionRouter
from backend.memory_vault.form_mapper import FormMapper
from backend.memory_vault.structured_db import CRYPTOGRAPHY_AVAILABLE, StructuredVault
from backend.perception.som_annotator import SoMAnnotator
from backend.shadow_learning.event_recorder import EventRecorder
from backend.shadow_learning.pattern_miner import PatternMiner
from backend.shadow_learning.shadow_pipeline import ShadowLearningPipeline
from backend.shadow_learning.task_scheduler import ShadowLearningScheduler
from backend.shadow_learning.trace_abstractor import TraceAbstractor
from backend.vlm_client import VLMClient, VLMProvider
from backend.voice.stt_engine import STTEngine


class TestBackendRepairs(unittest.TestCase):
    def test_guardrails_word_boundary_prevents_false_positives(self):
        g = Guardrails()
        # 'design' must NOT match 'sign'; 'information' must NOT match 'format'
        self.assertEqual(g.assess_action("click", "Design Studio").level, RiskLevel.SAFE)
        self.assertEqual(g.assess_action("click", "More Information").level, RiskLevel.SAFE)
        # Actual dangerous / risky labels still caught
        self.assertEqual(g.assess_action("click", "Sign Document").level, RiskLevel.CONFIRM)
        self.assertEqual(g.assess_action("click", "Submit").level, RiskLevel.CONFIRM)
        self.assertEqual(g.assess_action("click", "Format Drive").level, RiskLevel.BLOCKED)

    def test_router_does_not_misclassify_filenames_as_urls(self):
        r = ExecutionRouter()
        d1 = r.classify("Find my resume.pdf file")
        self.assertEqual(d1.channel, ExecutionChannel.DIRECT_OS)
        self.assertEqual(d1.parameters.get("action"), "search")

        d2 = r.classify("Navigate to github.com")
        self.assertEqual(d2.channel, ExecutionChannel.BROWSER_DOM)
        self.assertEqual(d2.parameters.get("url"), "https://github.com")

    def test_vlm_client_accepts_string_provider_and_openai(self):
        c1 = VLMClient(provider="gemini", api_key="abc")
        self.assertEqual(c1.provider, VLMProvider.GEMINI)
        self.assertTrue(c1._is_available())

        c2 = VLMClient(provider="openai", api_key="sk-test")
        self.assertEqual(c2.provider, VLMProvider.OPENAI)
        self.assertTrue(c2._is_available())

    def test_vlm_adapter_extracts_json_from_prose(self):
        adapter = VLMAdapter(provider="ollama")
        raw = 'Sure! Next step:\n{"thought":"open folder","action_type":"open_folder","value":"downloads"}\nDone.'
        act = adapter._parse_response(raw)
        self.assertIsNotNone(act)
        self.assertEqual(act.action_type, ActionType.OPEN_FOLDER)
        self.assertEqual(act.value, "downloads")

    def test_som_annotator_handles_top_edge_boxes(self):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        annotator = SoMAnnotator()
        out = annotator.annotate(img, [{"bbox": [2, 0, 50, 20], "center": [26, 10]}])
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(int(np.sum(out)), 0)

    def test_bezier_double_click_count_and_keyboard_clipboard_clear(self):
        fake_pyauto = MagicMock()
        fake_pyauto.position.return_value = (100, 100)
        fake_pyauto.size.return_value = (1920, 1080)
        fake_pyperclip = MagicMock()
        fake_pyperclip.paste.return_value = "prev_clip"

        with patch("backend.execution.bezier_mouse.pyautogui", fake_pyauto), \
             patch("backend.execution.bezier_mouse.PYAUTOGUI_AVAILABLE", True):
            cursor = BezierCursor(duration_ms=(10, 15), hover_pause_ms=1, click_hold_ms=1)
            cursor.move_and_click(100, 100, hover=False, clicks=2)
            self.assertEqual(fake_pyauto.mouseDown.call_count, 2)
            self.assertEqual(fake_pyauto.mouseUp.call_count, 2)
            self.assertEqual(fake_pyauto.click.call_count, 0)

        with patch("backend.execution.keyboard_controller.pyautogui", fake_pyauto), \
             patch("backend.execution.keyboard_controller.PYAUTOGUI_AVAILABLE", True), \
             patch("backend.execution.keyboard_controller.pyperclip", fake_pyperclip), \
             patch("backend.execution.keyboard_controller.PYPERCLIP_AVAILABLE", True):
            kb = KeyboardController(keystroke_delay_ms=(1, 2), keydown_duration_ms=1)
            kb.clear_field()
            fake_pyauto.hotkey.assert_any_call("ctrl", "a")
            kb.type_text("Line 1\nLine 2")
            fake_pyperclip.copy.assert_any_call("Line 1\nLine 2")
            fake_pyperclip.copy.assert_any_call("prev_clip")

    def test_stt_filler_preserves_like_command_verb(self):
        stt = STTEngine()
        cleaned1, _ = stt._strip_fillers("like basically I think we should")
        self.assertEqual(cleaned1, "I think we should")
        cleaned2, _ = stt._strip_fillers("um click the like button")
        self.assertEqual(cleaned2, "click the like button")

    @unittest.skipUnless(CRYPTOGRAPHY_AVAILABLE, "cryptography not installed")
    def test_structured_vault_password_persistence_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "pw_vault.db"
            v1 = StructuredVault(db_path=str(db_path), password="super-secret-password")
            v1.set_field("email", "persist@example.com")

            v2 = StructuredVault(db_path=str(db_path), password="super-secret-password")
            self.assertEqual(v2.get_field("email"), "persist@example.com")

    def test_shadow_pipeline_pattern_persistence(self):
        class _MemVault:
            STANDARD_FIELDS = {"email": "Email"}
            def __init__(self):
                self.data = {}
            def get_field(self, k):
                return self.data.get(k)
            def set_field(self, k, v):
                self.data[k] = v
                return True

        with tempfile.TemporaryDirectory() as tmpdir:
            store_file = Path(tmpdir) / "patterns.json"
            vault = _MemVault()
            pl1 = ShadowLearningPipeline(vault=vault, mapper=FormMapper(vault=vault), storage_path=str(store_file))
            pl1.capture_label_value("Email Address", "alice@example.com")
            self.assertTrue(store_file.exists())

            pl2 = ShadowLearningPipeline(vault=vault, mapper=FormMapper(vault=vault), storage_path=str(store_file))
            self.assertEqual(pl2.get_pattern_stats()["total_patterns"], 1)


class TestShadowLearningDemonstration(unittest.IsolatedAsyncioTestCase):
    def test_event_recorder_captures_300x300_crop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_cap = MagicMock()
            fake_cap.capture.return_value = SimpleNamespace(
                image=np.full((300, 300, 3), 128, dtype=np.uint8)
            )
            recorder = EventRecorder(
                recordings_dir=tmpdir,
                crop_size=300,
                save_crops=True,
                screen_capture=fake_cap,
            )
            ev = recorder.record_synthetic_event(
                action_type="click",
                process_name="notepad.exe",
                element_role="Edit",
                element_label="Editor",
                cursor_pos=(500, 400),
                capture_crop=True,
            )
            self.assertEqual(ev.crop_shape, (300, 300, 3))
            self.assertIsNotNone(ev.crop_path)
            self.assertTrue(Path(ev.crop_path).exists())

    async def test_pattern_miner_detects_4step_x3_and_replays_4th_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            skills_dir = Path(tmpdir) / "skills"
            rec_dir = Path(tmpdir) / "recordings"

            class _MemVault:
                STANDARD_FIELDS = {"full_name": "Full name", "email": "Email"}
                def __init__(self):
                    self.d = {}
                def get_field(self, k):
                    return self.d.get(k)
                def set_field(self, k, v):
                    self.d[k] = v
                    return True
                def get_all_fields(self):
                    return dict(self.d)
                def get_vault_stats(self):
                    return {"total_fields": len(self.d), "standard_fields": 2, "filled_fields": len(self.d)}

            mouse = MagicMock()
            keyboard = MagicMock()
            os_commands = MagicMock()
            perception = MagicMock()
            perception.screen_capture = None
            vault = _MemVault()
            mapper = FormMapper(vault=vault)

            orch = NexoraOrchestrator(
                interrupt_bus=create_interrupt_bus(),
                mouse=mouse,
                keyboard=keyboard,
                os_commands=os_commands,
                perception_pipeline=perception,
                vault=vault,
                vector_store=MagicMock(),
                form_mapper=mapper,
                shadow_pipeline=ShadowLearningPipeline(vault=vault, mapper=mapper, auto_save=False),
                scheduler=ShadowLearningScheduler(),
                trace_abstractor=TraceAbstractor(skills_dir=str(skills_dir)),
                pattern_miner=PatternMiner(
                    min_sequence_length=4,
                    min_repetitions=3,
                    abstractor=TraceAbstractor(skills_dir=str(skills_dir)),
                ),
                event_recorder=EventRecorder(recordings_dir=str(rec_dir), save_crops=False),
            )
            events_stream = []
            orch.subscribe(events_stream.append)
            await orch.start()
            try:
                # Perform a 4-step file-rename workflow 3 times with different filenames
                filenames = ["report_q1.pdf", "report_q2.pdf", "report_q3.pdf"]
                proposal = None
                for fname in filenames:
                    steps = [
                        ("click", "explorer.exe", "ListItem", "Document Row", (200, 300), None),
                        ("click", "explorer.exe", "Button", "Rename", (260, 120), None),
                        ("type", "explorer.exe", "Edit", "File name", (200, 300), fname),
                        ("key_enter", "explorer.exe", "Edit", "File name", (200, 300), "enter"),
                    ]
                    for action_type, proc, role, label, pos, val in steps:
                        res = orch.record_demonstration_event(
                            action_type=action_type,
                            process_name=proc,
                            element_role=role,
                            element_label=label,
                            cursor_pos=pos,
                            value=val,
                        )
                        if res["skill_proposal"] is not None:
                            proposal = res["skill_proposal"]

                self.assertIsNotNone(proposal)
                await asyncio.sleep(0)
                self.assertEqual(proposal["occurrences"], 3)
                self.assertEqual(proposal["sequence_length"], 4)
                param_names = [p["name"] for p in proposal["parameters"]]
                self.assertIn("filename", param_names)

                # Accept the mined proposal
                skill = await orch.resolve_skill_proposal(proposal["proposal_id"], accepted=True)
                self.assertIsNotNone(skill)
                self.assertTrue((skills_dir / f"{skill.skill_id}.json").exists())

                # Replay on the 4th run with new parameter value
                replay_res = await orch.replay_skill(skill.skill_id, params={"filename": "report_q4.pdf"})
                self.assertEqual(replay_res["status"], "complete")
                self.assertEqual(replay_res["steps_executed"], 4)
                keyboard.type_text.assert_called_once_with("report_q4.pdf")
                keyboard.press_enter.assert_called_once()
                self.assertTrue(any(e["type"] == "skill_proposal" for e in events_stream))
            finally:
                await orch.shutdown()


if __name__ == "__main__":
    unittest.main()
