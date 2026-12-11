"""
Regression & Feature Tests for:
1. WebSocket first-message auth & console HTML
2. Groq openai/gpt-oss-20b VLM adapter & client + runtime config
3. Chained command routing & multi-step StateMachine execution
4. Voice pipeline REST/WS endpoints, AudioStream buffering, TTS WAV synthesis
"""

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from backend.config import settings
from backend.core.interrupt_bus import create_interrupt_bus
from backend.core.orchestrator import NexoraOrchestrator, set_orchestrator
from backend.core.state_machine import ActionType, RiskLevel, VLMAction
from backend.core.vlm_adapter import VLMAdapter
from backend.execution.router import ExecutionChannel, ExecutionRouter
from backend.memory_vault.form_mapper import FormMapper
from backend.perception.perception_pipeline import PerceptionResult
from backend.shadow_learning.event_recorder import EventRecorder
from backend.shadow_learning.pattern_miner import PatternMiner
from backend.shadow_learning.shadow_pipeline import ShadowLearningPipeline
from backend.shadow_learning.task_scheduler import ShadowLearningScheduler
from backend.shadow_learning.trace_abstractor import TraceAbstractor
from backend.vlm_client import VLMClient, VLMProvider
from backend.voice.audio_stream import AudioStream
from backend.voice.tts_engine import TTSEngine


class _StubVault:
    STANDARD_FIELDS = {"full_name": "Full name", "email": "Email"}

    def __init__(self):
        self._data = {"full_name": "Test User"}

    def set_field(self, k, v, field_type="text", metadata=None):
        self._data[k] = v
        return True

    def get_field(self, k):
        return self._data.get(k)

    def get_all_fields(self):
        return dict(self._data)

    def delete_field(self, k):
        return self._data.pop(k, None) is not None

    def get_vault_stats(self):
        return {"total_fields": len(self._data)}


class _StubPerception:
    def __init__(self):
        self.screen_capture = self

    def capture(self, monitor_index=1, region=None):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        return SimpleNamespace(
            image=img,
            monitor=SimpleNamespace(index=1, width=100, height=100, dpi_scale=1.0),
            capture_time_ms=1.0,
        )

    def perceive(self, prompt=None, region=None):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        elements = [
            {"som_id": 1, "source": "uia", "type": "Window", "label": "Calculator", "bbox": [0, 0, 100, 100], "center": [50, 50]}
        ]
        return PerceptionResult(
            image=img,
            annotated_image=img,
            uia_elements=elements,
            vision_elements=[],
            fused_elements=elements,
            capture_time_ms=1.0,
            total_time_ms=2.0,
        )

    def close(self):
        pass


class TestGroqAndChainedRouting(unittest.IsolatedAsyncioTestCase):
    def test_router_chained_vs_single_os_command(self):
        router = ExecutionRouter()

        single_calc = router.classify("open calc")
        self.assertEqual(single_calc.channel, ExecutionChannel.DIRECT_OS)
        self.assertEqual(single_calc.parameters.get("app"), "calc")

        chained_calc = router.classify("open calc and input 7789")
        self.assertNotEqual(chained_calc.parameters.get("action"), "launch")

        chained_notepad = router.classify("open notepad, type hello world")
        self.assertNotEqual(chained_notepad.parameters.get("action"), "launch")

    def test_vlm_client_groq_default(self):
        client = VLMClient(provider="groq", api_key="gsk_test_123")
        self.assertEqual(client.provider, VLMProvider.GROQ)
        self.assertEqual(client.model, "openai/gpt-oss-20b")
        self.assertTrue(client._is_available())

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": '{"action_type": "open_app", "value": "calc"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        with patch("backend.vlm_client.requests.post", return_value=fake_resp) as mock_post:
            res = client.analyze(np.zeros((10, 10, 3), dtype=np.uint8), "open calc")
            self.assertTrue(res.success)
            self.assertEqual(res.model, "openai/gpt-oss-20b")
            called_url = mock_post.call_args.args[0]
            self.assertIn("api.groq.com/openai/v1/chat/completions", called_url)

    async def test_vlm_adapter_groq_call(self):
        adapter = VLMAdapter(provider="groq", api_key="gsk_test_123")
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "thought": "Open calculator first",
                            "action_type": "open_app",
                            "target_id": None,
                            "value": "calc",
                            "risk_level": "safe",
                            "confidence": 0.95,
                        })
                    }
                }
            ]
        }
        with patch("requests.post", return_value=fake_resp) as mock_post:
            action = await adapter.get_action(
                image=np.zeros((20, 20, 3), dtype=np.uint8),
                elements=[{"id": 1, "type": "Window", "label": "Desktop", "center": [10, 10], "bbox": [0, 0, 20, 20]}],
                task="open calc and input 7789",
            )
            self.assertIsNotNone(action)
            self.assertEqual(action.action_type, ActionType.OPEN_APP)
            self.assertEqual(action.value, "calc")
            sent_payload = mock_post.call_args.kwargs["json"]
            self.assertEqual(sent_payload["model"], "openai/gpt-oss-20b")
            self.assertEqual(sent_payload["reasoning_effort"], "low")
            self.assertEqual(sent_payload["max_tokens"], 512)

    def test_vlm_prompt_prunes_noise_and_omits_coords(self):
        adapter = VLMAdapter(provider="groq", api_key="gsk_test_123")
        elements = [
            {"id": 1, "type": "Pane", "label": "", "bbox": [0, 0, 100, 100], "center": [50, 50]},
            {"id": 2, "type": "Button", "label": "Hidden", "is_visible": False, "bbox": [0, 0, 40, 20], "center": [20, 10]},
            {"id": 3, "type": "Button", "label": "Submit", "bbox": [10, 20, 90, 50], "center": [50, 35]},
        ]
        # Add 100 filler buttons to verify element capping at 65 while preserving id=3
        for idx in range(4, 105):
            elements.append({"id": idx, "type": "Text", "label": f"Item {idx}", "bbox": [0, 0, 50, 20], "center": [25, 10]})

        prompt = adapter._build_prompt(elements, "Click Submit")
        self.assertIn('[3] Button "Submit"', prompt)
        self.assertNotIn("bbox", prompt)
        self.assertNotIn("at center", prompt)
        self.assertNotIn("Hidden", prompt)
        self.assertNotIn("[1] Pane", prompt)
        # Ensure element list is capped
        elem_section = prompt.split("ELEMENTS:\n", 1)[1].split("\n\nReturn ONLY", 1)[0]
        self.assertLessEqual(len(elem_section.splitlines()), 65)

    async def test_orchestrator_executes_chained_calc_and_input_zero_tokens(self):
        os_commands = MagicMock()
        os_commands.launch_app.return_value = True
        os_commands.open_folder.return_value = True
        keyboard = MagicMock()
        mouse = MagicMock()
        vlm = MagicMock()
        vlm.get_action = AsyncMock()

        orch = NexoraOrchestrator(
            interrupt_bus=create_interrupt_bus(),
            os_commands=os_commands,
            mouse=mouse,
            keyboard=keyboard,
            perception_pipeline=_StubPerception(),
            vlm_adapter=vlm,
            vault=_StubVault(),
            vector_store=MagicMock(),
            scheduler=ShadowLearningScheduler(),
        )
        await orch.start()
        try:
            res = await orch.execute_command("open calc and input 7789")
            self.assertEqual(res["status"], "complete")
            self.assertEqual(res["channel"], "direct_chain")
            os_commands.launch_app.assert_called_once_with("calc")
            keyboard.type_text.assert_called_once_with("7789", clear_field=False)
            vlm.get_action.assert_not_called()

            # Visual chained task still uses VLM StateMachine
            vlm.get_action = AsyncMock(side_effect=[
                VLMAction(thought="Launch calc", action_type=ActionType.OPEN_APP, value="calc"),
                VLMAction(thought="Click equals", action_type=ActionType.CLICK, target_id=1),
                VLMAction(thought="Done", action_type=ActionType.FINISH),
            ])
            res2 = await orch.execute_command("open calc and click the equals button")
            self.assertEqual(res2["status"], "complete")
            self.assertEqual(vlm.get_action.call_count, 3)
        finally:
            await orch.shutdown()

    async def test_open_youtube_in_new_tab_instant_and_single_open(self):
        os_commands = MagicMock()
        os_commands.open_url.return_value = True
        os_commands.launch_app.return_value = True
        os_commands.open_folder.return_value = True
        perception = MagicMock()
        perception.perceive = MagicMock()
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
            scheduler=ShadowLearningScheduler(),
        )
        await orch.start()
        try:
            for cmd in ("open youtube", "open youtube in new tab"):
                os_commands.open_url.reset_mock()
                res = await orch.execute_command(cmd)
                self.assertEqual(res["status"], "complete")
                self.assertEqual(res["channel"], "browser_dom")
                os_commands.open_url.assert_called_once_with("https://www.youtube.com")
                vlm.get_action.assert_not_called()
                perception.perceive.assert_not_called()

            # Chained site command also runs deterministically once
            os_commands.open_url.reset_mock()
            res_chain = await orch.execute_command("open youtube in new tab and wait 0.01s")
            self.assertEqual(res_chain["status"], "complete")
            self.assertEqual(res_chain["channel"], "direct_chain")
            os_commands.open_url.assert_called_once_with("https://www.youtube.com")
            vlm.get_action.assert_not_called()

            # Duplicate NAVIGATE guard inside StateMachine when VLM repeats same URL
            os_commands.open_url.reset_mock()
            orch.perception = _StubPerception()
            orch.state_machine._perception_pipeline = orch.perception
            orch.state_machine._screen_capture = orch.perception
            vlm.get_action = AsyncMock(side_effect=[
                VLMAction(thought="Open youtube", action_type=ActionType.NAVIGATE, value="https://www.youtube.com"),
                VLMAction(thought="Try opening again", action_type=ActionType.NAVIGATE, value="youtube.com"),
                VLMAction(thought="Done", action_type=ActionType.FINISH),
            ])
            res_sm = await orch.execute_command("click login on youtube.com")
            self.assertEqual(res_sm["status"], "complete")
            os_commands.open_url.assert_called_once_with("https://www.youtube.com")
        finally:
            await orch.shutdown()


class TestAudioBufferAndWebSocketVoice(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmpdir.name)
        vault = _StubVault()
        mapper = FormMapper(vault=vault)
        os_commands = MagicMock()
        os_commands.open_folder.return_value = True
        os_commands.launch_app.return_value = True

        self.orch = NexoraOrchestrator(
            interrupt_bus=create_interrupt_bus(),
            os_commands=os_commands,
            mouse=MagicMock(),
            keyboard=MagicMock(),
            perception_pipeline=_StubPerception(),
            vlm_adapter=MagicMock(),
            vault=vault,
            vector_store=MagicMock(),
            form_mapper=mapper,
            shadow_pipeline=ShadowLearningPipeline(vault=vault, mapper=mapper, auto_save=False),
            scheduler=ShadowLearningScheduler(),
            event_recorder=EventRecorder(recordings_dir=str(tmp_path / "rec"), save_crops=False),
            trace_abstractor=TraceAbstractor(skills_dir=str(tmp_path / "skills")),
            pattern_miner=PatternMiner(abstractor=TraceAbstractor(skills_dir=str(tmp_path / "skills"))),
        )
        set_orchestrator(self.orch)
        from backend.main import app
        self.app = app
        self.headers = {"Authorization": f"Bearer {settings.session_token}"}

    def tearDown(self):
        set_orchestrator(None)
        self._tmpdir.cleanup()

    def test_audio_stream_output_buffer_preserves_full_chunk(self):
        import queue
        stream = AudioStream(sample_rate=16000, block_ms=30)
        q = queue.Queue()
        stream._output_queue = q
        # Put 1000 samples (> 480 block size)
        samples = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
        q.put(samples.tobytes())

        out1 = np.zeros((480, 1), dtype=np.int16)
        out2 = np.zeros((480, 1), dtype=np.int16)
        out3 = np.zeros((480, 1), dtype=np.int16)
        stream._output_callback(out1, 480, None, None)
        stream._output_callback(out2, 480, None, None)
        stream._output_callback(out3, 480, None, None)

        # Total non-zero output samples should cover all 1000 input samples
        combined = np.concatenate([out1.reshape(-1), out2.reshape(-1), out3.reshape(-1)])
        self.assertEqual(np.count_nonzero(combined[1000:]), 0)
        self.assertGreater(np.count_nonzero(combined[:1000]), 950)

    def test_tts_wav_synthesis_produces_valid_wav(self):
        engine = TTSEngine()
        engine._initialized = True
        engine._pipeline = None
        engine._engine = None
        # Empty fallback returns b"", synthetic chunk returns RIFF WAV
        with patch.object(
            engine,
            "synthesize",
            return_value=[SimpleNamespace(audio=np.ones(1600, dtype=np.float32) * 0.2, sample_rate=16000)],
        ):
            wav_bytes = engine.synthesize_wav_bytes("hello")
            self.assertTrue(wav_bytes.startswith(b"RIFF"))

    def test_ws_first_message_auth_and_voice_endpoints(self):
        with TestClient(self.app) as client:
            # 1. Console HTML sanity check
            html = client.get("/").text
            self.assertIn("NEXORA Console", html)
            self.assertIn("openai/gpt-oss-20b", html)
            self.assertIn("Voice Studio", html)
            self.assertNotIn(settings.session_token, html)

            # 2. WebSocket WITHOUT query token using first-message auth (previously broken!)
            with client.websocket_connect("/ws/agent") as ws:
                ws.send_json({"type": "auth", "token": settings.session_token})
                welcome = ws.receive_json()
                self.assertEqual(welcome["type"], "welcome")

                ws.send_json({"type": "ping"})
                pong = ws.receive_json()
                self.assertEqual(pong["type"], "pong")

            # 3. Runtime VLM config update endpoint
            cfg_res = client.post(
                "/config/vlm",
                json={"provider": "groq", "model": "openai/gpt-oss-20b"},
                headers=self.headers,
            )
            self.assertEqual(cfg_res.status_code, 200)
            self.assertEqual(cfg_res.json()["vlm_provider"], "groq")
            self.assertEqual(cfg_res.json()["vlm_model"], "openai/gpt-oss-20b")

            # 4. Voice status & encoded audio STT endpoint
            vs = client.get("/voice/status", headers=self.headers)
            self.assertEqual(vs.status_code, 200)
            self.assertIn("voice_info", vs.json())

            with patch.object(
                self.orch.voice.stt,
                "transcribe",
                return_value=SimpleNamespace(raw_text="um open downloads", text="open downloads", confidence=0.95),
            ):
                pcm = np.zeros(1600, dtype=np.float32)
                b64 = base64.b64encode(pcm.tobytes()).decode("utf-8")
                va = client.post(
                    "/voice/audio",
                    json={"audio_b64": b64, "sample_rate": 16000, "format": "pcm_f32"},
                    headers=self.headers,
                )
                self.assertEqual(va.status_code, 200)
                self.assertEqual(va.json()["cleaned_text"], "open downloads")
                self.assertTrue(va.json()["dispatched"])


if __name__ == "__main__":
    unittest.main()
