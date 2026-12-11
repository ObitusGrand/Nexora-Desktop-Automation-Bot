"""
Regression tests for web/site search fast-path, VLM context & icon filtering,
StateMachine loop guards, Perception CPU fast-path, and logging bridge.
"""

import asyncio
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.interrupt_bus import create_interrupt_bus
from backend.core.orchestrator import NexoraOrchestrator, set_orchestrator
from backend.core.state_machine import ActionType, StateMachine, VLMAction
from backend.core.vlm_adapter import VLMAdapter
from backend.execution.router import ExecutionChannel, ExecutionRouter
from backend.perception.omniparser_engine import OmniParserEngine
from backend.perception.perception_pipeline import PerceptionResult
from backend.perception.uia_tree import UIATreeExtractor
from backend.shadow_learning.shadow_pipeline import ShadowLearningPipeline
from backend.shadow_learning.task_scheduler import ShadowLearningScheduler
from backend.memory_vault.form_mapper import FormMapper


class _StubVault:
    STANDARD_FIELDS = {"full_name": "Full name"}

    def get_all_fields(self):
        return {}

    def get_field(self, k):
        return None

    def set_field(self, k, v, field_type="text", metadata=None):
        return True

    def get_vault_stats(self):
        return {"total_fields": 0}


class _ContextPerception:
    def __init__(self, window_title="NEXORA Console — Google Chrome"):
        self.window_title = window_title
        self.omniparser = SimpleNamespace(use_gpu=False)
        self.screen_capture = self
        self.calls = []
        self._tick = 0

    def capture(self, monitor_index=1, region=None):
        self._tick += 1
        img = np.full((120, 200, 3), min(240, self._tick * 50), dtype=np.uint8)
        return SimpleNamespace(
            image=img,
            monitor=SimpleNamespace(index=1, width=200, height=120, dpi_scale=1.0),
            capture_time_ms=1.0,
        )

    def perceive(self, prompt=None, region=None, include_icons=True):
        self.calls.append({"prompt": prompt, "region": region, "include_icons": include_icons})
        cap = self.capture()
        elements = [
            {"som_id": 1, "source": "uia", "type": "Edit", "label": "Search", "bbox": [10, 10, 120, 40], "center": [65, 25]},
            {"som_id": 2, "source": "uia", "type": "Button", "label": "Go", "bbox": [130, 10, 180, 40], "center": [155, 25]},
        ]
        return PerceptionResult(
            image=cap.image,
            annotated_image=cap.image,
            uia_elements=elements,
            vision_elements=[],
            fused_elements=elements,
            capture_time_ms=1.0,
            total_time_ms=2.0,
            window_title=self.window_title,
        )

    def close(self):
        pass


class TestRouterSiteSearchAndScoring(unittest.TestCase):
    def test_youtube_and_site_search_fast_paths(self):
        router = ExecutionRouter()

        cases = [
            (
                "search for cars in youtube in a new tab",
                "https://www.youtube.com/results?search_query=cars",
            ),
            (
                "open youtube in a new tab and search for cars",
                "https://www.youtube.com/results?search_query=cars",
            ),
            (
                "search for best cars in 2026 on youtube in a new tab",
                "https://www.youtube.com/results?search_query=best+cars+in+2026",
            ),
            (
                "search for enter sandman in youtube",
                "https://www.youtube.com/results?search_query=enter+sandman",
            ),
            (
                "go to google.com and search for python",
                "https://www.google.com/search?q=python",
            ),
            (
                "find fastapi on github",
                "https://github.com/search?q=fastapi",
            ),
            (
                "search for cars in a new tab",
                "https://www.google.com/search?q=cars",
            ),
        ]
        for cmd, expected_url in cases:
            d = router.classify(cmd)
            self.assertEqual(d.channel, ExecutionChannel.BROWSER_DOM, msg=cmd)
            self.assertGreaterEqual(d.confidence, 0.85, msg=cmd)
            self.assertEqual(d.parameters.get("action"), "open_url", msg=cmd)
            self.assertEqual(d.parameters.get("url"), expected_url, msg=cmd)

    def test_post_search_interactive_task_not_collapsed_to_open_url(self):
        router = ExecutionRouter()
        d = router.classify("search for cars in youtube and click the first video")
        self.assertEqual(d.channel, ExecutionChannel.BROWSER_DOM)
        self.assertNotEqual(d.parameters.get("action"), "open_url")

    def test_file_search_unaffected(self):
        router = ExecutionRouter()
        d = router.classify("Find my resume.pdf file")
        self.assertEqual(d.channel, ExecutionChannel.DIRECT_OS)
        self.assertEqual(d.parameters.get("action"), "search")


class TestVLMAdapterAndPerceptionFiltering(unittest.TestCase):
    def test_groq_skips_unlabeled_icons_while_vision_keeps_up_to_10(self):
        elements = [
            {"id": i, "type": "icon", "label": "icon", "bbox": [0, 0, 20, 20], "center": [10, 10]}
            for i in range(1, 15)
        ] + [
            {"id": 20, "type": "Button", "label": "Search", "bbox": [30, 10, 90, 40], "center": [60, 25]}
        ]

        groq = VLMAdapter(provider="groq", api_key="test")
        groq_prompt = groq._build_prompt(
            elements,
            "search cars",
            history=[{
                "action": "click",
                "target_id": 20,
                "target_label": "Search",
                "value": None,
                "success": False,
                "verification_passed": False,
                "error": "No change",
            }],
            context={"window_title": "NEXORA Console", "screen_size": "1920x1080"},
        )
        self.assertNotIn("icon", groq_prompt.split("ELEMENTS:\n", 1)[1].split("\n\nReturn ONLY", 1)[0])
        self.assertIn("ACTIVE WINDOW: NEXORA Console", groq_prompt)
        self.assertIn("SCREEN: 1920x1080", groq_prompt)
        self.assertIn('label="Search"', groq_prompt)
        self.assertIn("(No change)", groq_prompt)
        self.assertNotIn("bbox", groq_prompt)
        self.assertNotIn("at center", groq_prompt)

        gemini = VLMAdapter(provider="gemini", api_key="test")
        gem_selected = gemini._select_prompt_elements(elements, "search cars")
        icon_count = sum(1 for e in gem_selected if e["type"] == "icon")
        self.assertEqual(icon_count, 10)

    def test_omniparser_skips_icon_init_when_include_icons_false(self):
        engine = OmniParserEngine(icon_model_path="weights/icon_detect_v3/model.pt")
        with patch.object(engine, "_load_torchscript_v3_model") as mock_load, \
             patch.object(engine, "_init_fallback_ocr"):
            engine._ocr_initialized = True  # skip external OCR setup in unit test
            img = np.zeros((100, 100, 3), dtype=np.uint8)

            res1 = engine.parse(img, include_icons=False)
            self.assertEqual(res1, [])
            mock_load.assert_not_called()
            self.assertFalse(engine._icons_initialized)

            mock_load.return_value = MagicMock()
            with patch.object(engine, "_detect_icons_torchscript_v3", return_value=[{"type": "icon", "label": "icon", "bbox": [1, 1, 10, 10]}]) as mock_det:
                res2 = engine.parse(img, include_icons=True)
                mock_load.assert_called_once()
                mock_det.assert_called_once()
                self.assertEqual(len(res2), 1)
                self.assertTrue(engine._initialized)

    def test_uia_tree_respects_max_elements_cap(self):
        extractor = UIATreeExtractor()

        class _FakeRect:
            left, top, right, bottom = 0, 0, 50, 20

        class _FakeNode:
            def __init__(self, idx, depth=0):
                self.control_type = "Button"
                self.name = f"Btn {idx}"
                self.class_name = "Btn"
                self.automation_id = f"id_{idx}"
                self.rectangle = _FakeRect()
                self._depth = depth

            def is_enabled(self):
                return True

            def is_visible(self):
                return True

            def children(self):
                if self._depth >= 2:
                    return []
                return [_FakeNode(i, self._depth + 1) for i in range(20)]

        fake_win = SimpleNamespace(element_info=_FakeNode(0))
        els = extractor._extract_from_window(fake_win, max_depth=5, max_elements=15)
        self.assertEqual(len(els), 15)


class TestOrchestratorAndStateMachineGuards(unittest.IsolatedAsyncioTestCase):
    async def test_search_for_cars_in_youtube_executes_instantly_zero_tokens(self):
        os_commands = MagicMock()
        os_commands.open_url.return_value = True
        os_commands.launch_app.return_value = True
        os_commands.open_folder.return_value = True
        perception = _ContextPerception()
        vlm = MagicMock()
        vlm.get_action = AsyncMock()

        orch = NexoraOrchestrator(
            interrupt_bus=create_interrupt_bus(),
            os_commands=os_commands,
            mouse=MagicMock(),
            keyboard=MagicMock(),
            perception_pipeline=perception,
            vlm_adapter=vlm,
            vault=_StubVault(),
            vector_store=MagicMock(),
            form_mapper=FormMapper(vault=_StubVault()),
            shadow_pipeline=ShadowLearningPipeline(vault=_StubVault(), mapper=FormMapper(vault=_StubVault()), auto_save=False),
            scheduler=ShadowLearningScheduler(),
        )
        await orch.start()
        try:
            res = await orch.execute_command("search for cars in youtube in a new tab")
            self.assertEqual(res["status"], "complete")
            self.assertEqual(res["channel"], ExecutionChannel.BROWSER_DOM.value)
            os_commands.open_url.assert_called_once_with("https://www.youtube.com/results?search_query=cars")
            vlm.get_action.assert_not_called()
            self.assertEqual(len(perception.calls), 0)
        finally:
            await orch.shutdown()

    async def test_state_machine_skips_cpu_icons_for_groq_and_passes_window_context(self):
        perception = _ContextPerception(window_title="NEXORA Console — Chrome")
        captured_contexts = []

        async def _fake_get_action(image, elements, task, history=None, context=None):
            captured_contexts.append((context, history))
            if len(captured_contexts) == 1:
                return VLMAction(thought="Open youtube", action_type=ActionType.NAVIGATE, value="https://www.youtube.com")
            if len(captured_contexts) == 2:
                return VLMAction(thought="Repeat open", action_type=ActionType.NAVIGATE, value="youtube.com")
            return VLMAction(thought="Done", action_type=ActionType.FINISH)

        vlm = SimpleNamespace(provider="groq", get_action=_fake_get_action)
        os_commands = MagicMock()
        os_commands.open_url.return_value = True

        sm = StateMachine(
            vlm_provider="groq",
            perception_pipeline=perception,
            vlm_adapter=vlm,
            os_commands=os_commands,
            mouse=MagicMock(),
            keyboard=MagicMock(),
        )
        with patch("asyncio.sleep", new=AsyncMock()):
            res = await sm.execute_task("open youtube and check home")

        self.assertEqual(res["status"], "complete")
        os_commands.open_url.assert_called_once_with("https://www.youtube.com")
        # CPU icon detection skipped for blind Groq
        self.assertTrue(all(call["include_icons"] is False for call in perception.calls))
        # Window context passed to VLM
        self.assertEqual(captured_contexts[0][0]["window_title"], "NEXORA Console — Chrome")
        # Duplicate navigate marked failed in history so LLM sees it wasn't re-executed
        self.assertFalse(captured_contexts[2][1][1]["success"])
        self.assertIn("Already opened", captured_contexts[2][1][1]["error"])

    async def test_state_machine_aborts_repeated_stalled_action(self):
        perception = _ContextPerception()
        vlm = SimpleNamespace(
            provider="groq",
            get_action=AsyncMock(
                return_value=VLMAction(thought="Click search", action_type=ActionType.CLICK, target_id=99)
            ),
        )
        sm = StateMachine(
            vlm_provider="groq",
            max_iterations=15,
            perception_pipeline=perception,
            vlm_adapter=vlm,
            os_commands=MagicMock(),
            mouse=MagicMock(),
            keyboard=MagicMock(),
        )
        with patch("asyncio.sleep", new=AsyncMock()):
            res = await sm.execute_task("click invalid id forever")

        self.assertEqual(res["status"], "error")
        self.assertEqual(res["iterations"], 3)
        self.assertIn("Aborted repeated stalled action", res["message"])


class TestMainLoggingBridge(unittest.TestCase):
    def test_stdlib_logging_reaches_loguru_sink(self):
        import backend.main  # noqa: F401
        from loguru import logger as loguru_logger

        captured = []
        sink_id = loguru_logger.add(captured.append, level="INFO")
        try:
            logging.getLogger("backend.core.state_machine").info("test_bridge_message_123")
            self.assertTrue(any("test_bridge_message_123" in str(m) for m in captured))
        finally:
            loguru_logger.remove(sink_id)


if __name__ == "__main__":
    unittest.main()
