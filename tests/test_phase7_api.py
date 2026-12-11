"""
Phase 7 FastAPI REST & WebSocket Orchestration Tests
====================================================
Tests FastAPI routes, bearer auth, WebSocket command dispatch,
interactive confirmation flow, vault endpoints, and scheduler endpoints.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from fastapi.testclient import TestClient
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from backend.config import settings
from backend.core.interrupt_bus import create_interrupt_bus
from backend.core.orchestrator import NexoraOrchestrator, set_orchestrator
from backend.core.state_machine import ActionType, RiskLevel, VLMAction
from backend.memory_vault.form_mapper import FormMapper
from backend.perception.perception_pipeline import PerceptionResult
from backend.shadow_learning.event_recorder import EventRecorder
from backend.shadow_learning.pattern_miner import PatternMiner
from backend.shadow_learning.shadow_pipeline import ShadowLearningPipeline
from backend.shadow_learning.task_scheduler import ShadowLearningScheduler
from backend.shadow_learning.trace_abstractor import TraceAbstractor


class _StubVault:
    STANDARD_FIELDS = {
        "full_name": "Full name",
        "email": "Email address",
        "prn": "PRN/Roll number",
    }

    def __init__(self):
        self._data = {"full_name": "Test User", "email": "test@example.com"}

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
        return {"total_fields": len(self._data), "standard_fields": 3, "filled_fields": len(self._data)}


class _StubVectorStore:
    def __init__(self):
        self.items = []

    def add_memory(self, text, metadata=None):
        mid = f"mem_{len(self.items) + 1}"
        self.items.append({"id": mid, "text": text, "metadata": metadata or {}, "distance": 0.1})
        return mid

    def search(self, query, n_results=3):
        return self.items[:n_results]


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
            {"som_id": 1, "source": "uia", "type": "Edit", "label": "Full Name", "bbox": [5, 5, 80, 25], "center": [42, 15]},
            {"som_id": 2, "source": "uia", "type": "Button", "label": "Submit", "bbox": [5, 40, 80, 65], "center": [42, 52]},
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


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi not installed in this Python environment")
class TestPhase7FastAPIEndpoints(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmpdir.name)
        vault = _StubVault()
        vector_store = _StubVectorStore()
        mapper = FormMapper(vault=vault)
        shadow = ShadowLearningPipeline(vault=vault, mapper=mapper, auto_save=False)
        abstractor = TraceAbstractor(skills_dir=str(tmp_path / "skills"))
        miner = PatternMiner(min_sequence_length=4, min_repetitions=3, abstractor=abstractor)
        recorder = EventRecorder(recordings_dir=str(tmp_path / "recordings"), save_crops=False)
        os_commands = MagicMock()
        os_commands.open_folder.return_value = True
        os_commands.launch_app.return_value = True
        os_commands.open_url.return_value = True
        mouse = MagicMock()
        keyboard = MagicMock()
        vlm = MagicMock()
        vlm.get_action = AsyncMock(side_effect=[
            VLMAction(thought="Click Submit", action_type=ActionType.CLICK, target_id=2),
            VLMAction(thought="Done", action_type=ActionType.FINISH),
        ])

        self.orch = NexoraOrchestrator(
            interrupt_bus=create_interrupt_bus(),
            os_commands=os_commands,
            mouse=mouse,
            keyboard=keyboard,
            perception_pipeline=_StubPerception(),
            vlm_adapter=vlm,
            vault=vault,
            vector_store=vector_store,
            form_mapper=mapper,
            shadow_pipeline=shadow,
            scheduler=ShadowLearningScheduler(),
            event_recorder=recorder,
            trace_abstractor=abstractor,
            pattern_miner=miner,
            confirmation_timeout_s=5.0,
        )
        set_orchestrator(self.orch)

        from backend.main import app
        self.app = app
        self.headers = {"Authorization": f"Bearer {settings.session_token}"}

    def tearDown(self):
        set_orchestrator(None)
        self._tmpdir.cleanup()

    def test_rest_endpoints_end_to_end(self):
        with TestClient(self.app) as client:
            # Root interactive web console
            root = client.get("/")
            self.assertEqual(root.status_code, 200)
            self.assertIn("text/html", root.headers.get("content-type", ""))
            self.assertIn("NEXORA Console", root.text)
            self.assertNotIn(settings.session_token, root.text)

            # Health
            r = client.get("/health")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["status"], "healthy")

            # Auth enforcement
            self.assertEqual(client.get("/tasks/status").status_code, 401)

            # Execute direct OS task
            r = client.post("/tasks/execute", json={"command": "open downloads"}, headers=self.headers)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["result"]["status"], "complete")

            # Vault masked vs unmasked
            r = client.get("/vault/fields", headers=self.headers)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["fields"]["email"], "***")

            r = client.post(
                "/vault/fields",
                json={"field_name": "university", "value": "IIT Bombay"},
                headers=self.headers,
            )
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["success"])

            # Shadow capture & proposal acceptance
            cap = client.post(
                "/shadow/capture",
                json={"label": "PRN / Roll Number", "value": "99887766"},
                headers=self.headers,
            )
            self.assertEqual(cap.status_code, 200)
            proposals = cap.json()["details"]["pending_proposals"]
            self.assertEqual(len(proposals), 1)
            prop_id = proposals[0]["proposal_id"]

            acc = client.post(
                f"/vault/proposals/{prop_id}",
                json={"accepted": True},
                headers=self.headers,
            )
            self.assertEqual(acc.status_code, 200)
            self.assertEqual(self.orch.vault.get_field("prn_roll"), "99887766")

            # Perception endpoint
            perc = client.post("/perceive", headers=self.headers)
            self.assertEqual(perc.status_code, 200)
            self.assertEqual(perc.json()["elements_count"], 2)

            # Scheduler endpoints
            sched = client.post(
                "/scheduler/tasks",
                json={"task_id": "t1", "command": "open downloads", "trigger": "interval", "trigger_kwargs": {"seconds": 60}},
                headers=self.headers,
            )
            self.assertEqual(sched.status_code, 200)
            self.assertEqual(len(client.get("/scheduler/tasks", headers=self.headers).json()["tasks"]), 1)
            self.assertEqual(client.delete("/scheduler/tasks/t1", headers=self.headers).status_code, 200)

            # Phase 4 demonstration recording, pattern mining, proposal acceptance & replay
            rec_start = client.post("/shadow/recording/start?session_id=test_api_sess", headers=self.headers)
            self.assertEqual(rec_start.status_code, 200)
            proposal_id = None
            for fname in ("a.txt", "b.txt", "c.txt"):
                for act, role, lbl, pos, val in (
                    ("click", "ListItem", "Row", [100, 100], None),
                    ("click", "Button", "Rename", [150, 50], None),
                    ("type", "Edit", "File name", [100, 100], fname),
                    ("key_enter", "Edit", "File name", [100, 100], "enter"),
                ):
                    ev_resp = client.post(
                        "/shadow/events",
                        json={
                            "action_type": act,
                            "process_name": "explorer.exe",
                            "element_role": role,
                            "element_label": lbl,
                            "cursor_pos": pos,
                            "value": val,
                        },
                        headers=self.headers,
                    )
                    self.assertEqual(ev_resp.status_code, 200)
                    if ev_resp.json().get("skill_proposal"):
                        proposal_id = ev_resp.json()["skill_proposal"]["proposal_id"]

            self.assertIsNotNone(proposal_id)
            acc_skill = client.post(
                f"/shadow/skill_proposals/{proposal_id}",
                json={"accepted": True},
                headers=self.headers,
            )
            self.assertEqual(acc_skill.status_code, 200)
            skill_id = acc_skill.json()["skill"]["skill_id"]

            replay = client.post(
                f"/shadow/skills/{skill_id}/replay",
                json={"params": {"filename": "d.txt"}},
                headers=self.headers,
            )
            self.assertEqual(replay.status_code, 200)
            self.assertEqual(replay.json()["status"], "complete")
            self.assertEqual(client.post("/shadow/recording/stop", headers=self.headers).status_code, 200)

    def test_websocket_command_and_interactive_confirmation(self):
        with TestClient(self.app) as client:
            with client.websocket_connect(f"/ws/agent?token={settings.session_token}") as ws:
                welcome = ws.receive_json()
                self.assertEqual(welcome["type"], "welcome")

                # Ping/pong
                ws.send_json({"type": "ping"})
                pong = ws.receive_json()
                self.assertEqual(pong["type"], "pong")

                # Send command that triggers Submit confirmation
                ws.send_json({
                    "type": "command",
                    "command": "Click the Submit button",
                    "request_id": "req-ws-1",
                })

                confirm_msg = None
                for _ in range(15):
                    msg = ws.receive_json()
                    if msg.get("type") == "confirm_required":
                        confirm_msg = msg
                        break

                self.assertIsNotNone(confirm_msg)
                ws.send_json({
                    "type": "confirm_response",
                    "request_id": confirm_msg["request_id"],
                    "approved": True,
                })

                final_resp = None
                for _ in range(15):
                    msg = ws.receive_json()
                    if msg.get("type") == "response" and msg.get("request_id") == "req-ws-1":
                        final_resp = msg
                        break

                self.assertIsNotNone(final_resp)
                self.assertTrue(final_resp["success"])
                self.assertEqual(final_resp["data"]["status"], "complete")


if __name__ == "__main__":
    unittest.main()
