"""
Kokoro ONNX TTS integration & regression tests.
"""

import base64
import io
import queue
import sys
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Verify direct import works without pre-importing backend.core (circular import regression)
from backend.voice.tts_engine import (
    KOKORO_AVAILABLE,
    KOKORO_ONNX_AVAILABLE,
    TTSEngine,
)


class TestKokoroONNXTTS(unittest.TestCase):
    def test_kokoro_onnx_available_and_loads_54_voices(self):
        self.assertTrue(KOKORO_ONNX_AVAILABLE)
        self.assertTrue(KOKORO_AVAILABLE)

        engine = TTSEngine()
        pre_info = engine.get_voice_info()
        self.assertTrue(pre_info["kokoro_onnx_available"])
        self.assertTrue(pre_info["kokoro_available"])

        voices = engine.list_voices()
        self.assertGreaterEqual(len(voices), 50)
        self.assertTrue(any(v["id"] == "af_heart" and v["engine"] == "kokoro-onnx" for v in voices))
        self.assertEqual(engine.get_voice_info()["engine"], "kokoro-onnx")

    def test_kokoro_onnx_synthesizes_valid_24khz_wav(self):
        engine = TTSEngine(voice="af_heart", speed=1.0)
        wav_bytes = engine.synthesize_wav_bytes("Hello from Nexora Kokoro ONNX.")
        self.assertTrue(wav_bytes.startswith(b"RIFF"))

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertGreater(wf.getnframes(), 1000)

    def test_voice_lang_mapping_and_blocking_resample(self):
        fake_kokoro = MagicMock()
        fake_kokoro.get_voices.return_value = ["af_heart", "bf_emma"]
        # 2400 samples @ 24kHz = 0.1s -> resampled to 16kHz = 1600 float32 samples
        fake_kokoro.create.return_value = (np.ones(2400, dtype=np.float32) * 0.25, 24000)

        engine = TTSEngine(voice="bf_emma", speed=1.2)
        engine._onnx_kokoro = fake_kokoro
        engine._initialized = True
        engine.stream_sample_rate = 16000
        out_q: queue.Queue = queue.Queue()
        engine.set_output_queue(out_q)

        engine.speak("Cheerio, mate.", blocking=True)
        fake_kokoro.create.assert_called_once_with(
            "Cheerio, mate.", voice="bf_emma", speed=1.2, lang="en-gb"
        )
        raw = out_q.get_nowait()
        resampled = np.frombuffer(raw, dtype=np.float32)
        self.assertEqual(len(resampled), 1600)

    def test_missing_weights_falls_back_gracefully(self):
        with patch("backend.voice.tts_engine.PYTTSX3_AVAILABLE", False):
            engine = TTSEngine(
                model_path="weights/kokoro/nonexistent.onnx",
                voices_path="weights/kokoro/nonexistent.bin",
            )
            self.assertFalse(engine.get_voice_info()["kokoro_onnx_available"])
            self.assertEqual(engine.synthesize_wav_bytes("hello"), b"")


class TestKokoroONNXAPIEndpoints(unittest.TestCase):
    def test_health_voice_status_and_speak_use_kokoro_onnx(self):
        from fastapi.testclient import TestClient
        from backend.config import settings
        from backend.core.interrupt_bus import create_interrupt_bus
        from backend.core.orchestrator import NexoraOrchestrator, set_orchestrator
        from backend.main import app
        from backend.memory_vault.form_mapper import FormMapper
        from backend.shadow_learning.task_scheduler import ShadowLearningScheduler

        class _V:
            STANDARD_FIELDS = {}
            def get_all_fields(self): return {}
            def get_field(self, k): return None
            def get_vault_stats(self): return {"total_fields": 0}

        orch = NexoraOrchestrator(
            interrupt_bus=create_interrupt_bus(),
            os_commands=MagicMock(),
            mouse=MagicMock(),
            keyboard=MagicMock(),
            perception_pipeline=MagicMock(screen_capture=None),
            vlm_adapter=MagicMock(),
            vault=_V(),
            vector_store=MagicMock(),
            form_mapper=FormMapper(vault=_V()),
            scheduler=ShadowLearningScheduler(),
        )
        set_orchestrator(orch)
        headers = {"Authorization": f"Bearer {settings.session_token}"}
        try:
            with TestClient(app) as client:
                h = client.get("/health").json()
                self.assertTrue(h["kokoro_available"])
                self.assertTrue(h["kokoro_onnx_available"])

                vs = client.get("/voice/status", headers=headers).json()
                self.assertEqual(vs["voice_info"]["engine"], "kokoro-onnx")
                self.assertTrue(any(v["engine"] == "kokoro-onnx" for v in vs["voices"]))

                sp = client.post(
                    "/voice/speak",
                    json={"text": "Kokoro ONNX active.", "play_local": False, "return_audio": True},
                    headers=headers,
                ).json()
                self.assertEqual(sp["engine"], "kokoro-onnx")
                wav_bytes = base64.b64decode(sp["audio_wav_b64"])
                self.assertTrue(wav_bytes.startswith(b"RIFF"))
        finally:
            set_orchestrator(None)


if __name__ == "__main__":
    unittest.main()
