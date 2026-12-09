# NEXORA API & WebSocket Reference

Base URL: `http://127.0.0.1:8765`  
WebSocket URL: `ws://127.0.0.1:8765/ws/agent`

All endpoints except `GET /health` require Bearer authentication using the configured `NEXORA_SESSION_TOKEN` (`.env`):

```http
Authorization: Bearer <NEXORA_SESSION_TOKEN>
```

---

## 1. System & Interrupt Endpoints

### `GET /health` *(Unauthenticated)*
Returns daemon health, active `InterruptBus` state, connection count, and subsystem availability.

```json
{
  "status": "healthy",
  "timestamp": 1796460000.0,
  "version": "0.2.0",
  "state": "idle",
  "connections": 1,
  "interrupts": 0,
  "cuda_available": false,
  "active_command": null,
  "vault_available": true,
  "vector_store_available": true
}
```

### `GET /config`
Returns sanitized configuration (`host`, `port`, `vlm_provider`, `whisper_model`, `cuda_available`, `vram_budget_gb`, `estimated_vram_usage_gb`, `voice_running`).

### `POST /interrupt/panic`
Triggers an immediate `InterruptSource.PANIC_HOTKEY` halt across the `InterruptBus`, cancelling any active task and failing open confirmations.

### `POST /interrupt/clear`
Clears the `InterruptBus` halt flag.

---

## 2. Task Execution, Guardrails & Perception

### `POST /tasks/execute`
Executes a natural-language task through `NexoraOrchestrator`.

**Request:**
```json
{
  "command": "Open my Downloads folder",
  "payload": {},
  "async_mode": false
}
```
- When `async_mode` is `true`, returns `{"accepted": true, "command": "..."}` immediately (or `409 Conflict` if another task is active).

### `GET /tasks/status`
Returns full orchestrator state: `started`, `agent_state`, `state_machine_state`, `active_command`, `interrupted`, `pending_confirmations`, `pending_memory_proposals`, `shadow_recording_active`, `pending_skill_proposals`, `learned_skills_count`, `scheduled_tasks`, `voice`, `vault_available`, `vector_store_available`, and `recent_tasks`.

### `POST /tasks/cancel`
Cancels the active running task (`{"success": true, "cancelled": true|false}`).

### `POST /confirm/{request_id}`
Approves or denies a paused `Guardrails` confirmation request.

```json
{ "approved": true }
```

### `POST /form/autofill`
Runs intelligent form autofill from `StructuredVault` and `VectorStore`, pausing at any detected `Submit` button unless approved.

```json
{
  "fields": null,
  "auto_submit": false
}
```

### `POST /perceive?prompt=<optional>`
Runs an immediate perception cycle (`ScreenCapture` + `UIATree` + `OmniParser` + `Fusion` + `SoM`) and returns JSON-safe `elements` (`som_id`, `source`, `type`, `label`, `bbox`, `center`) and timing breakdown.

---

## 3. Memory Vault & Episodic Memory

### `GET /vault/fields?include_values=false`
Lists stored structured vault keys (values masked as `"***"` unless `include_values=true`) and vault statistics.

### `POST /vault/fields`
Stores an encrypted profile field.

```json
{
  "field_name": "university",
  "value": "MIT",
  "field_type": "text",
  "metadata": {}
}
```

### `DELETE /vault/fields/{field_name}`
Deletes a field from `StructuredVault`.

### `POST /vault/memories`
Adds a biographical/project entry to `VectorStore` (ChromaDB).

```json
{
  "text": "Q: Describe AI projects\nA: Built Nexora desktop automation agent.",
  "metadata": { "category": "project" }
}
```

### `GET /vault/memories/search?q=<query>&n_results=3`
Performs semantic search across `VectorStore` (`n_results` `1..20`).

### `POST /shadow/capture`
Records a manual `Label -> Value` observation via `ShadowLearningPipeline` and returns any pending `MEMORY_PROPOSAL`.

```json
{
  "label": "PRN / Roll Number",
  "value": "99887766",
  "source": "manual_fill"
}
```

### `POST /vault/proposals/{proposal_id}`
Accepts (`true`, persisting to encrypted vault) or rejects (`false`) a pending `MEMORY_PROPOSAL`.

```json
{ "accepted": true }
```

---

## 4. Shadow Learning Demonstration Skills & Scheduler

### `POST /shadow/recording/start?session_id=<optional>`
Starts `EventRecorder` hooks and cursor-crop directory for the session.

### `POST /shadow/recording/stop`
Stops recording and returns captured demonstration events.

### `POST /shadow/events`
Records a demonstration event and runs `PatternMiner` rolling n-gram analysis.

```json
{
  "action_type": "type",
  "process_name": "explorer.exe",
  "element_role": "Edit",
  "element_label": "File name",
  "window_title": "Documents",
  "cursor_pos": [200, 300],
  "value": "report_q1.pdf",
  "capture_crop": false
}
```

### `GET /shadow/skills`
Lists accepted/compiled `SkillTemplate` objects and pending `SKILL_PROPOSAL`s.

### `POST /shadow/skills/compile`
Compiles the current `EventRecorder` trace into a reusable `SkillTemplate`.

```json
{
  "skill_name": "rename_document",
  "use_llm": false,
  "save": true
}
```

### `POST /shadow/skills/{skill_id}/replay`
Instantiates a `SkillTemplate` with `params` and replays each step through `Guardrails` and execution channels.

```json
{
  "params": { "filename": "report_q4.pdf" }
}
```

### `POST /shadow/skill_proposals/{proposal_id}`
Accepts or rejects a `PatternMiner` `SKILL_PROPOSAL`.

```json
{ "accepted": true }
```

### `GET /scheduler/tasks` / `POST /scheduler/tasks` / `DELETE /scheduler/tasks/{task_id}`
Manage recurring background command jobs (`trigger`: `"interval"` or `"cron"`).

```json
{
  "task_id": "daily_check",
  "command": "open downloads",
  "trigger": "interval",
  "trigger_kwargs": { "seconds": 3600 }
}
```

---

## 5. Voice Endpoint

### `POST /voice/transcript`
Passes a transcript through `VoiceController.process_transcript()` (strips hesitation fillers, suppresses TTS backchannels, and dispatches commands).

```json
{
  "text": "um please uh open downloads",
  "duration_ms": 900.0
}
```

---

## 6. WebSocket Protocol (`/ws/agent`)

### Authentication
Connect with `?token=<NEXORA_SESSION_TOKEN>` or send as the first JSON frame within 5 seconds:
```json
{ "type": "auth", "token": "<NEXORA_SESSION_TOKEN>" }
```
Server replies with:
```json
{
  "type": "welcome",
  "client_id": "57ea6f34a48f60e4",
  "server_time": 1796460000.0,
  "state": "idle",
  "protocol_version": "1.1"
}
```

### Client → Server Messages

| `type` | Payload Fields | Behavior |
| :--- | :--- | :--- |
| `ping` | `timestamp` | Replies with `pong` + `server_time` |
| `command` | `command`, `payload`, `request_id` | Launches non-blocking orchestrator task; replies with `response` upon completion |
| `confirm_response` | `request_id`, `approved` | Resolves pending `confirm_required` prompt; replies with `confirm_ack` |
| `memory_proposal_response` | `proposal_id`, `accepted` | Accepts/rejects `MEMORY_PROPOSAL`; replies with `memory_proposal_ack` |
| `skill_proposal_response` | `proposal_id`, `accepted` | Accepts/rejects `SKILL_PROPOSAL`; replies with `skill_proposal_ack` |
| `replay_skill` | `skill_id`, `params` | Replays parameterized skill asynchronously |
| `voice_transcript` | `text`, `duration_ms` | Processes transcript via `VoiceController`; replies with `voice_transcript_ack` |
| `perceive` | `prompt` (optional) | Runs perception cycle; replies with `perceive_result` |
| `cancel_task` | — | Interrupts active task; replies with `cancel_ack` |
| `state_request` | — | Replies with current `state` + `active_command` |
| `interrupt_clear` | — | Clears `InterruptBus` halt; replies with `interrupt_cleared` |

### Server → Client Broadcast Events

- `state` (`state`, `task` / `metadata`)
- `task_started` / `task_finished` (`task_id`, `command`, `status`, `duration_ms`)
- `xray_target` (`target_id`, `bbox`, `center`, `label`, `action`)
- `step_complete` (`iteration`, `action`, `success`, `verified`, `details`)
- `confirm_required` / `confirm_resolved` (`request_id`, `action_type`, `target_label`, `reason`, `approved`)
- `memory_proposal` / `memory_proposal_resolved` (`proposal_id`, `key`, `value`, `source_field`, `confidence`, `accepted`)
- `skill_proposal` / `skill_proposal_resolved` (`proposal_id`, `skill_id`, `skill_name`, `occurrences`, `sequence_length`, `parameters`)
- `voice_transcript` / `voice_bargein` / `voice_backchannel_suppressed`
- `ask_user` (`question`, `thought`)
- `interrupt` (`source`, `message`, `timestamp`, `metadata`)
