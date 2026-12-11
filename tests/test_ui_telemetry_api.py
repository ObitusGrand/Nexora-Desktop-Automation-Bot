"""
Tests for Master Debug Console telemetry, live Loguru WS opt-in streaming,
extended /config & /config/runtime endpoints, and StateMachine observe hooks.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.core.interrupt_bus import create_interrupt_bus
from backend.core.orchestrator import NexoraOrchestrator, set_orchestrator
from backend.core.state_machine import ActionType, VLMAction
from backend.memory_vault.form_mapper import FormMapper
from backend.perception.perception_pipeline import PerceptionResult
from backend.shadow_learning.task_scheduler import ShadowLearningScheduler


class _StubVault:
    STANDARD_FIELDS = {"full_name": "Full name"}

    def get_all_fields(self):
        return {"full_name": "Test User"}

    def get_vault_stats(self):
        return {"total_fields": 1, "standard_fields": 1, "filled_fields": 1}


class _StubPerception:
    def __init__(self):
        self.screen_capture = self

    def capture(self, monitor_index=1, region=None):
        img = np.zeros((60, 80, 3), dtype=np.uint8)
        return SimpleNamespace(
            image=img,
            monitor=SimpleNamespace(index=1, width=80, height=60, dpi_scale=1.0),
            capture_time_ms=1.0,
        )

    def perceive(self, prompt=None, region=None):
        img = np.zeros((60, 80, 3), dtype=np.uint8)
        elements = [
            {"som_id": 1, "source": "uia", "type": "Button", "label": "OK", "bbox": [5, 5, 40, 25], "center": [22, 15]}
        ]
        return PerceptionResult(
            image=img,
            annotated_image=img,
            uia_elements=elements,
            vision_elements=[],
            fused_elements=elements,
            capture_time_ms=1.0,
            total_time_ms=2.0,
            window_title="Test Window",
        )

    def close(self):
        pass


class TestUITelemetryAPI(unittest.TestCase):
    def setUp(self):
        vault = _StubVault()
        vlm = MagicMock()
        vlm.get_action = AsyncMock(side_effect=[VLMAction(thought="Done", action_type=ActionType.FINISH)])
        self.orch = NexoraOrchestrator(
            interrupt_bus=create_interrupt_bus(),
            os_commands=MagicMock(),
            mouse=MagicMock(),
            keyboard=MagicMock(),
            perception_pipeline=_StubPerception(),
            vlm_adapter=vlm,
            vault=vault,
            vector_store=MagicMock(),
            form_mapper=FormMapper(vault=vault),
            scheduler=ShadowLearningScheduler(),
        )
        set_orchestrator(self.orch)
        from backend.main import app
        self.app = app
        self.headers = {"Authorization": f"Bearer {settings.session_token}"}

    def tearDown(self):
        set_orchestrator(None)

    def test_extended_config_runtime_and_logs(self):
        with TestClient(self.app) as client:
            cfg = client.get("/config", headers=self.headers)
            self.assertEqual(cfg.status_code, 200)
            body = cfg.json()
            self.assertIn("vlm_keys_configured", body)
            self.assertIn("vram_allocations", body)
            self.assertIn("log_level", body)
            self.assertIn("silero_vad_threshold", body)

            upd = client.post(
                "/config/runtime",
                json={"log_level": "INFO", "silero_vad_threshold": 0.65, "mouse_move_min_ms": 140, "mouse_move_max_ms": 220},
                headers=self.headers,
            )
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()["silero_vad_threshold"], 0.65)

            logs = client.get("/logs/recent?limit=50", headers=self.headers)
            self.assertEqual(logs.status_code, 200)
            self.assertGreater(len(logs.json()["logs"]), 0)

    def test_ws_telemetry_subscription_emits_observe_and_thought(self):
        with TestClient(self.app) as client:
            with client.websocket_connect(f"/ws/agent?token={settings.session_token}") as ws:
                welcome = ws.receive_json()
                self.assertEqual(welcome["type"], "welcome")

                ws.send_json({"type": "subscribe_telemetry", "logs": True, "ui_events": True})
                seen_types = set()
                for _ in range(25):
                    msg = ws.receive_json()
                    seen_types.add(msg.get("type"))
                    if msg.get("type") == "telemetry_subscribed":
                        ws.send_json({"type": "command", "command": "Click OK on Test Window", "request_id": "tel_1"})
                    if msg.get("type") == "response" and msg.get("request_id") == "tel_1":
                        break

                self.assertIn("telemetry_subscribed", seen_types)
                self.assertIn("observe_start", seen_types)
                self.assertIn("observe_end", seen_types)
                self.assertIn("thought_ready", seen_types)


if __name__ == "__main__":
    unittest.main()
