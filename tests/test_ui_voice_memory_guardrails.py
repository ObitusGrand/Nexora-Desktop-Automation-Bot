"""
Tests for NEXORA UI/UX, Form Memory Filling, Guardrail Surfacing,
Auto-VAD Voice STT Normalization, and Spoken Voice Reply Routing.
"""

import asyncio
import base64
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.core.orchestrator import NexoraOrchestrator
from backend.core.state_machine import PerceptionSnapshot, StateMachine
from backend.core.vlm_adapter import VLMAdapter
from backend.execution.router import ExecutionChannel, ExecutionRouter
from backend.main import app, manager
from backend.memory_vault.form_mapper import FormMapper
from backend.memory_vault.structured_db import StructuredVault
from backend.voice.stt_engine import STTEngine
from backend.voice.vad_bargein import BargeInController, SileroVAD
from backend.voice.voice_pipeline import VoiceController


def _make_snapshot(fused_elements, window_title="Test Window"):
    return PerceptionSnapshot(
        image=np.zeros((16, 16, 3), dtype=np.uint8),
        uia_elements=[],
        vision_elements=[],
        fused_elements=fused_elements,
        window_title=window_title,
        capture_time_ms=10.0,
    )


def _make_orchestrator(tmp_path: Path) -> NexoraOrchestrator:
    vault = StructuredVault(db_path=str(tmp_path / "vault.db"))
    mapper = FormMapper(vault=vault)

    mock_perception = MagicMock()
    mock_vlm = MagicMock()
    mock_mouse = MagicMock()
    mock_keyboard = MagicMock()
    mock_os = MagicMock()
    mock_os.open_folder.return_value = True
    mock_os.launch_app.return_value = True
    mock_os.open_url.return_value = True
    mock_browser = MagicMock()
    mock_browser._connected = False

    orch = NexoraOrchestrator(
        vault=vault,
        form_mapper=mapper,
        perception_pipeline=mock_perception,
        vlm_adapter=mock_vlm,
        mouse=mock_mouse,
        keyboard=mock_keyboard,
        os_commands=mock_os,
        browser_ghost=mock_browser,
        confirmation_timeout_s=2.0,
    )
    orch.state_machine._perception = mock_perception
    orch.state_machine._vlm = mock_vlm
    orch.state_machine._form_mapper = mapper
    orch.state_machine._mouse = mock_mouse
    orch.state_machine._keyboard = mock_keyboard
    orch.state_machine._os_commands = mock_os
    orch.state_machine._browser_ghost = mock_browser
    orch.state_machine._observe = AsyncMock(return_value=_make_snapshot([]))
    orch.state_machine._initialized = True
    return orch


class TestMemoryFormAutofill:
    def test_form_mapper_derives_name_parts_and_dynamic_keys(self, tmp_path):
        vault = StructuredVault(db_path=str(tmp_path / "vault.db"))
        vault.set_field("full_name", "Aarav Mehta")
        vault.set_field("email", "aarav@example.com")
        vault.set_field("github_url", "https://github.com/aaravm")
        mapper = FormMapper(vault=vault)

        matches = mapper.map_form_fields([
            {"label": "First Name *"},
            {"label": "Last Name"},
            {"label": "Work Email"},
            {"label": "GitHub URL"},
        ])
        instructions = mapper.generate_vault_prefill_instructions(matches)
        prefill = {item["label"]: item["vault_value"] for item in instructions["pre_fill"]}
        assert prefill["First Name *"] == "Aarav"
        assert prefill["Last Name"] == "Mehta"
        assert prefill["Work Email"] == "aarav@example.com"
        assert prefill["GitHub URL"] == "https://github.com/aaravm"

    def test_execute_form_autofill_pairs_adjacent_uia_labels_and_vector_memory(self, tmp_path):
        vault = StructuredVault(db_path=str(tmp_path / "vault.db"))
        vault.set_field("full_name", "Riya Kapoor")
        vault.set_field("email", "riya@example.com")
        vault.set_field("address", "42 MG Road")
        mapper = FormMapper(vault=vault)

        mock_vector = MagicMock()
        mock_vector.search.return_value = [
            {"text": "Q: Why do you want to join? A: To build reliable AI desktop tools.", "distance": 0.42}
        ]
        mock_mouse = MagicMock()
        mock_keyboard = MagicMock()

        sm = StateMachine(
            form_mapper=mapper,
            vector_store=mock_vector,
            mouse=mock_mouse,
            keyboard=mock_keyboard,
        )
        sm._form_mapper = mapper
        sm._vector_store = mock_vector
        sm._mouse = mock_mouse
        sm._keyboard = mock_keyboard
        sm._initialized = True

        snapshot = _make_snapshot(
            fused_elements=[
                {"type": "Edit", "label": "Address and search bar", "bbox": [180, 42, 900, 74], "center": [540, 58]},
                {"type": "Text", "label": "Full Name", "bbox": [100, 100, 210, 124], "center": [155, 112]},
                {"type": "Edit", "label": "", "bbox": [220, 96, 480, 128], "center": [350, 112]},
                {"type": "Text", "label": "Email Address", "bbox": [100, 150, 210, 174], "center": [155, 162]},
                {"type": "Edit", "label": "Edit", "bbox": [220, 146, 480, 178], "center": [350, 162]},
                {"type": "Text", "label": "Why do you want to join?", "bbox": [100, 200, 320, 222], "center": [210, 211]},
                {"type": "Textarea", "label": "", "bbox": [100, 228, 480, 300], "center": [290, 264]},
                {"type": "Button", "label": "Submit Application", "bbox": [100, 320, 240, 355], "center": [170, 338]},
            ],
            window_title="Application Form",
        )

        emitted = []

        async def _capture(ev):
            emitted.append(ev)

        sm._on_event = _capture

        result = asyncio.run(sm.execute_form_autofill(snapshot=snapshot))

        assert result["filled_count"] == 3
        assert result["status"] == "paused_before_submit"
        assert "Filled 3 form field(s) from memory" in result["message"]
        typed_values = [c.args[0] for c in mock_keyboard.type_text.call_args_list]
        assert typed_values == [
            "Riya Kapoor",
            "riya@example.com",
            "To build reliable AI desktop tools.",
        ]
        # Clicked the Edit/Textarea controls, never static Text elements
        clicked_coords = [c.args for c in mock_mouse.click_at.call_args_list]
        assert clicked_coords == [(350, 112), (350, 162), (290, 264)]

        confirms = [e for e in emitted if e["type"] == "confirm_required"]
        assert len(confirms) == 1
        assert confirms[0]["request_id"].startswith("submit_")
        assert confirms[0]["action_type"] == "submit"

    def test_vlm_prompt_includes_vault_and_vector_memory(self):
        adapter = VLMAdapter(provider="groq")
        elements = [{"id": 1, "type": "Edit", "label": "Email", "center": [200, 200]}]
        prompt = adapter._build_prompt(
            elements=elements,
            task="fill the signup form",
            history=[{
                "action": "fill_form",
                "target_id": None,
                "value": None,
                "success": True,
                "verification_passed": True,
                "details": "filled 3 fields (paused_before_submit)",
            }],
            context={
                "window_title": "Browser",
                "memory_fields": {"full_name": "Riya Kapoor", "email": "riya@example.com"},
                "vector_memories": ["Bio: Desktop AI engineer"],
            },
        )
        assert "USER VAULT MEMORY" in prompt
        assert "riya@example.com" in prompt
        assert "USER EPISODIC MEMORY" in prompt
        assert "Desktop AI engineer" in prompt
        assert "filled 3 fields (paused_before_submit)" in prompt
        assert "NEVER click \"Address and search bar\"" in prompt


class TestOrchestratorGuardrailsAndVoiceRouting:
    def test_router_handles_whisper_trailing_punctuation(self):
        router = ExecutionRouter()
        d1 = router.classify("Open Downloads folder.")
        assert d1.channel == ExecutionChannel.DIRECT_OS
        assert d1.parameters["action"] == "open"
        assert d1.parameters["folder"] == "downloads"

        d2 = router.classify("Search for neural networks in YouTube in a new tab!")
        assert d2.channel == ExecutionChannel.BROWSER_DOM
        assert d2.parameters["site"] == "youtube"
        assert d2.parameters["query"] == "neural networks"

    def test_orchestrator_autofill_patterns_and_deferred_submit(self, tmp_path):
        async def _run():
            orch = _make_orchestrator(tmp_path)
            orch.vault.set_field("full_name", "Dev User")
            orch.state_machine._observe = AsyncMock(return_value=_make_snapshot(
                fused_elements=[
                    {"type": "Edit", "label": "Full Name", "center": [120, 120]},
                    {"type": "Button", "label": "Submit", "center": [120, 200]},
                ],
                window_title="Contact Form",
            ))
            await orch.start()
            try:
                assert orch._is_form_autofill_command("fill out the form.", {}) is True
                assert orch._is_form_autofill_command("Fill out the form and submit it", {}) is True
                assert orch._is_form_autofill_command("submit a google form which was present in the tab", {}) is True
                assert orch._is_form_autofill_command("open chrome and fill out the form", {}) is False

                res = await orch.execute_command("fill out the form.")
                assert res["status"] == "paused_before_submit"
                req_id = res["confirm_request"]["request_id"]
                assert req_id.startswith("submit_")

                orch.mouse.click_at.reset_mock()
                resolved = await orch.resolve_confirmation(req_id, True)
                assert resolved is True
                orch.mouse.click_at.assert_called_once_with(120, 200)
            finally:
                await orch.shutdown()

        asyncio.run(_run())

    def test_state_machine_stops_after_fill_form_submit_pause_and_blocks_repeat_loop(self, tmp_path):
        from backend.core.state_machine import ActionType, VLMAction

        async def _run():
            vault = StructuredVault(db_path=str(tmp_path / "vault.db"))
            vault.set_field("full_name", "Riya Kapoor")
            mapper = FormMapper(vault=vault)

            mock_mouse = MagicMock()
            mock_keyboard = MagicMock()
            mock_vlm = MagicMock()
            # Would loop forever if StateMachine didn't exit at paused_before_submit
            mock_vlm.get_action = AsyncMock(return_value=VLMAction(
                action_type=ActionType.FILL_FORM,
                thought="Fill form fields",
            ))

            snap = _make_snapshot(
                fused_elements=[
                    {"type": "Edit", "label": "Name", "center": [200, 150]},
                    {"type": "Button", "label": "Submit", "center": [200, 260]},
                ],
                window_title="Google Forms - Chrome",
            )
            sm = StateMachine(
                vlm_adapter=mock_vlm,
                form_mapper=mapper,
                mouse=mock_mouse,
                keyboard=mock_keyboard,
                max_iterations=10,
            )
            sm._vlm_adapter = mock_vlm
            sm._form_mapper = mapper
            sm._mouse = mock_mouse
            sm._keyboard = mock_keyboard
            sm._observe = AsyncMock(return_value=snap)
            sm._initialized = True

            result = await sm.execute_task("open chrome and fill this form and submit")
            assert result["status"] == "paused_before_submit"
            assert result["iterations"] == 1
            assert mock_vlm.get_action.call_count == 1
            assert result["confirm_request"]["request_id"].startswith("submit_")

            # Direct consecutive repeat _act(FILL_FORM) without scroll is also blocked
            repeat = await sm._act(
                VLMAction(action_type=ActionType.FILL_FORM, thought="Repeat"),
                snap,
            )
            assert repeat.success is False
            assert "already autofilled" in (repeat.error or "").lower()

        asyncio.run(_run())

    def test_guardrail_blocked_emits_event_and_voice_dispatch_outputs_tts(self, tmp_path):
        async def _run():
            orch = _make_orchestrator(tmp_path)
            events = []
            tts_events = []
            orch.subscribe(lambda ev: events.append(ev))

            mock_voice = MagicMock()
            mock_voice.synthesize_wav_b64 = AsyncMock(return_value="UklGRg==")
            mock_voice.speak = MagicMock()
            mock_voice.stop = AsyncMock()
            orch.voice = mock_voice

            await orch.start()
            try:
                blocked = await orch.execute_command("rm -rf /")
                assert blocked["status"] == "blocked"
                blocked_evs = [e for e in events if e.get("type") == "guardrail_blocked"]
                assert len(blocked_evs) == 1
                assert blocked_evs[0]["risk_level"] == "blocked"

                # Voice dispatch without UI subscribers calls local speak
                res_local = await orch.execute_command(
                    "open downloads.",
                    payload={"speak_result": True},
                    source="voice",
                )
                assert res_local["status"] == "complete"
                assert res_local["message"] == "Opened downloads folder."
                mock_voice.speak.assert_called_once()

                # With UI subscribers, broadcasts voice_tts_audio without double local playback
                async def _broadcast(msg):
                    tts_events.append(msg)

                orch.set_tts_hooks(
                    has_ui_subscribers=lambda: True,
                    tts_broadcaster=_broadcast,
                )
                mock_voice.speak.reset_mock()
                res_ui = await orch.execute_command(
                    "open downloads.",
                    payload={"speak_result": True},
                    source="voice",
                )
                assert res_ui["tts_dispatched"] is True
                await asyncio.sleep(0.05)
                assert len(tts_events) == 1
                assert tts_events[0]["type"] == "voice_tts_audio"
                assert tts_events[0]["audio_wav_b64"] == "UklGRg=="
                mock_voice.speak.assert_not_called()
            finally:
                await orch.shutdown()

        asyncio.run(_run())


class TestVoiceSTTVADFixes:
    def test_prepare_audio_handles_int16_dc_offset_and_quiet_gain(self):
        t = np.linspace(0, 0.5, 8000, dtype=np.float32)
        # Quiet int16 signal with DC offset (~0.015 amplitude in normalized domain)
        quiet_i16 = (np.sin(2 * np.pi * 440 * t) * 500 + 250).astype(np.int16)

        f32, rms = STTEngine._prepare_audio(quiet_i16)
        assert f32.dtype == np.float32
        assert abs(float(np.mean(f32))) < 1e-4
        assert float(np.max(np.abs(f32))) > 0.15  # Boosted from ~0.015 up cleanly
        assert rms > 0.1

        # Very quiet background noise should not be blown up
        noise_f32 = (np.ones(4000, dtype=np.float32) * 0.0005)
        prepared_noise, noise_rms = STTEngine._prepare_audio(noise_f32)
        assert noise_rms < 1e-4
        assert float(np.max(np.abs(prepared_noise))) < 0.01

    def test_stt_transcribe_converts_int16_and_retries_without_vad_filter(self):
        stt = STTEngine(model_size="small.en", compute_type="int8", device="cpu")
        mock_model = MagicMock()
        mock_seg = MagicMock(start=0.0, end=1.0, text=" Open Downloads.", avg_logprob=-0.2)
        mock_info = MagicMock(language="en")
        # First call (vad_filter=True) returns empty segments; retry (vad_filter=False) returns text
        mock_model.transcribe.side_effect = [([], mock_info), ([mock_seg], mock_info)]
        stt._model = mock_model
        stt._initialized = True

        samples_i16 = (np.sin(2 * np.pi * 300 * np.linspace(0, 0.5, 8000)) * 2000).astype(np.int16)
        result = stt.transcribe(samples_i16, sample_rate=16000, vad_filter=True)

        assert result.raw_text == "Open Downloads."
        assert mock_model.transcribe.call_count == 2
        first_audio = mock_model.transcribe.call_args_list[0].args[0]
        assert first_audio.dtype == np.float32
        assert mock_model.transcribe.call_args_list[1].kwargs["vad_filter"] is False

    def test_vad_and_echo_cancellation_handle_both_float32_and_int16(self):
        vad = SileroVAD(sample_rate=16000)
        barge = BargeInController(vad=vad, tts_playing=True, ducking_threshold=0.02)

        loud_i16 = np.full(480, 4000, dtype=np.int16)
        loud_f32 = np.full(480, 4000.0 / 32768.0, dtype=np.float32)
        assert abs(vad._energy_based_vad(loud_i16) - vad._energy_based_vad(loud_f32)) < 0.02

        quiet_f32 = np.full(480, 0.005, dtype=np.float32)
        assert barge._check_echo_cancellation(quiet_f32) is True
        assert barge._check_echo_cancellation(loud_f32) is False

    def test_voice_controller_strips_trailing_punctuation_before_dispatch(self):
        dispatched = []

        async def _on_cmd(text, meta):
            dispatched.append((text, meta))

        vc = VoiceController(on_command=_on_cmd)
        cleaned = asyncio.run(vc.process_transcript("Um, open Downloads folder."))
        assert cleaned == "open Downloads folder"
        assert dispatched[0][0] == "open Downloads folder"

    def test_api_speak_defaults_to_non_local_when_return_audio_true(self):
        from backend.config import settings
        from backend.main import get_orchestrator

        orch = get_orchestrator()
        orig_synth = orch.voice.synthesize_wav_b64
        orig_speak = orch.voice.speak
        orch.voice.synthesize_wav_b64 = AsyncMock(return_value="UklGRg==")
        orch.voice.speak = MagicMock()
        try:
            with TestClient(app) as client:
                with client.websocket_connect(f"/ws/agent?token={settings.session_token}") as ws:
                    welcome = ws.receive_json()
                    assert welcome["type"] == "welcome"
                    ws.send_json({
                        "type": "voice_speak",
                        "text": "Testing speech synthesis",
                        "return_audio": True,
                    })
                    reply = ws.receive_json()
                    assert reply["type"] == "voice_tts_audio"
                    assert reply["text"] == "Testing speech synthesis"
                    assert reply["audio_wav_b64"] == "UklGRg=="
                    orch.voice.speak.assert_not_called()
        finally:
            orch.voice.synthesize_wav_b64 = orig_synth
            orch.voice.speak = orig_speak
