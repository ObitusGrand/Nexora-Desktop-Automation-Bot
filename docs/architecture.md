# NEXORA System Architecture

Nexora is structured as an event-driven, local-first orchestration daemon (`127.0.0.1:8765`) built around six integrated subsystems coordinated by `NexoraOrchestrator` ([`backend/core/orchestrator.py`](../backend/core/orchestrator.py)).

---

## 1. Control & Data Flow

### 1.1 Command Dispatch (`NexoraOrchestrator.execute_command`)

Incoming commands from WebSocket (`/ws/agent`), REST (`POST /tasks/execute`), voice transcripts (`VoiceController`), or scheduled tasks (`ShadowLearningScheduler`) pass through a three-tier dispatch pipeline:

1. **Safety Pre-Check (`Guardrails`):** Top-level blocked keywords (`format`, `wipe`, `destroy`, `rm -rf`, `del /s`, `shutdown`, `restart`, `reboot`) immediately reject execution with `status: "blocked"`.
2. **Form Autofill Intent:** Commands matching autofill patterns (`"fill out this form"`, `"autofill"`, etc.) or `payload.mode == "autofill"` route directly to `StateMachine.execute_form_autofill()`.
3. **Single-Step Direct OS Fast-Path:** `ExecutionRouter.classify()` identifies single-step OS commands (opening known folders, launching apps, searching local files) without compound markers (`" then "`, `" after "`, `";"`). When `confidence >= 0.85`, `OSCommandExecutor` executes directly via `os.startfile` / `pathlib` in `<10 ms`.
4. **Autonomous Loop (`StateMachine.execute_task`):** Multi-step, browser, and visual GUI tasks enter the iterative Observe → Think → Act → Verify loop.

---

## 2. Observe → Think → Act → Verify Loop (`StateMachine`)

Implemented in [`backend/core/state_machine.py`](../backend/core/state_machine.py):

1. **OBSERVE (`_observe`):**
   - Calls `PerceptionPipeline.perceive()` ([`backend/perception/perception_pipeline.py`](../backend/perception/perception_pipeline.py)).
   - Captures screen via `ScreenCapture` (`mss` with `PIL.ImageGrab` fallback) under Windows `PROCESS_PER_MONITOR_DPI_AWARE` / `PER_MONITOR_AWARE_V2`.
   - Extracts native controls via `UIATreeExtractor` (`pywinauto` UIA).
   - Runs visual detection via `OmniParserEngine` (YOLO icon model + PaddleOCR/EasyOCR/pytesseract).
   - Fuses UIA and vision elements via `fuse_perceptions()` using IoU deduplication (`threshold = 0.7`, preferring UIA metadata).
   - Assigns sequential `som_id` values (`1..N`) and renders non-clipped `[ID]` tags via `SoMAnnotator`.
2. **THINK (`_think`):**
   - Sends the annotated SoM image, JSON element registry, task prompt, and recent step history to `VLMAdapter.get_action()` ([`backend/core/vlm_adapter.py`](../backend/core/vlm_adapter.py)).
   - Enforces structured `VLMAction` Pydantic output (`thought`, `action_type`, `target_id`, `value`, `risk_level`, `confidence`).
   - Evaluates the proposed action through `Guardrails.assess_action()` ([`backend/core/guardrails.py`](../backend/core/guardrails.py)).
   - **Confirmation Gate:** If `risk_level == CONFIRM`, emits `confirm_required` (e.g., to WebSocket subscribers) and awaits `confirmation_handler` (`NexoraOrchestrator.resolve_confirmation`) before executing.
3. **ACT (`_act`):**
   - Emits `xray_target` (`bbox`, `center`, `label`, `action`) prior to coordinate actions.
   - Routes via `ExecutionRouter`:
     - `click` / `type` / `scroll`: uses `BrowserGhost` when connected with DOM selectors, otherwise `MouseController` (cubic Bezier trajectory + Fitts's Law easing + micro-jitter) and `KeyboardController` (variable `20–55 ms` cadence, or clipboard injection for `>=50` chars, multiline, or non-ASCII text).
     - `open_folder` / `open_app` / `navigate`: routes via `OSCommandExecutor` or `BrowserGhost.navigate`.
     - `fill_form`: runs `execute_form_autofill()`.
   - Typing into a labeled field triggers `ShadowLearningPipeline.capture_label_value()` for proactive memory discovery.
4. **VERIFY (`_verify`):**
   - Captures a post-action frame after `250 ms` and computes SSIM against the pre-action snapshot (OpenCV Gaussian SSIM with pure-NumPy fallback) to confirm UI state change.

---

## 3. Memory Vault & Intelligent Form Autofill

Implemented in `backend/memory_vault/`:

- **`StructuredVault` ([`structured_db.py`](../backend/memory_vault/structured_db.py)):** SQLite table storing deterministic profile fields (`full_name`, `email`, `phone`, `university`, `prn`, `github_url`, `linkedin_url`, `address`, etc.) encrypted at rest with `cryptography.fernet`. Master keys are stored in the OS keyring (`keyring`), environment (`NEXORA_VAULT_KEY`), or derived via `PBKDF2HMAC` (480,000 SHA-256 iterations) with a persisted `.salt` sidecar.
- **`VectorStore` ([`vector_store.py`](../backend/memory_vault/vector_store.py)):** Local persistent ChromaDB collection (`nexora_memory`, cosine distance) for open-ended biographical answers, project descriptions, and skills.
- **`FormMapper` ([`form_mapper.py`](../backend/memory_vault/form_mapper.py)):** Maps screen labels to vault keys (bridging aliases via `VAULT_KEY_ALIASES`), validates values against regex rules (`email`, `phone`, `prn_roll`, `age`, `zip_code`), grounds dropdown/radio/checkbox options via `match_option_to_element()`, and enforces a mandatory `confirm_required` pause before any `Submit` click.

---

## 4. Full-Duplex Voice Pipeline & Barge-In

Implemented in `backend/voice/`:

- **`AudioStream` ([`audio_stream.py`](../backend/voice/audio_stream.py)):** Separate 16 kHz `sounddevice.InputStream` and `OutputStream` handling 30 ms (`480` sample) chunks and `float32`/`int16` PCM output conversion.
- **`SileroVAD` & `BargeInController` ([`vad_bargein.py`](../backend/voice/vad_bargein.py)):** Evaluates 30 ms chunks (padding to 512 samples for Silero at 16 kHz, with RMS energy fallback). Requires continuous speech (`>=200 ms`, probability `>=0.7`) and RMS above the echo-ducking threshold before firing barge-in.
- **`STTEngine` ([`stt_engine.py`](../backend/voice/stt_engine.py)):** Runs `faster-whisper`, strips hesitation fillers (`um`, `uh`, `er`, `ah`, `hmm`, `you know`, `i mean`, leading discourse markers) while preserving action words like `"click the like button"`, and suppresses `<400 ms` backchannels (`"okay"`, `"yeah"`, `"uh-huh"`) during TTS.
- **`TTSStreamer` ([`tts_engine.py`](../backend/voice/tts_engine.py)):** Sentence-chunked streaming via Kokoro-82M (when available) or COM-safe `pyttsx3` fallback.
- **`VoiceController` ([`voice_pipeline.py`](../backend/voice/voice_pipeline.py)):** Coordinates streams, buffers utterances, triggers `flush_tts()` + `InterruptSource.VOICE_BARGEIN` on barge-in, and forwards clean commands to `NexoraOrchestrator`.

---

## 5. Shadow Learning & Background Task Scheduling

Implemented in `backend/shadow_learning/`:

- **`ShadowLearningPipeline` ([`shadow_pipeline.py`](../backend/shadow_learning/shadow_pipeline.py)):** Captures `Label -> Typed Value` pairs, emits `MEMORY_PROPOSAL` events (`auto_save=False` in orchestrator mode so the user approves before saving to vault), and persists patterns to JSON (`data/vault/shadow_patterns.json`).
- **Demonstration Learning (Phase 4):**
  - `EventRecorder` ([`event_recorder.py`](../backend/shadow_learning/event_recorder.py)) logs click and `Enter`/`Tab` events with `300x300` px cursor crops (saved under `data/recordings/`) and UIA metadata.
  - `PatternMiner` ([`pattern_miner.py`](../backend/shadow_learning/pattern_miner.py)) hashes `(ProcessName, ElementRole, ActionType)` n-grams. When `>=4` actions repeat `>=3` times in a session, it invokes `TraceAbstractor` and emits `SKILL_PROPOSAL`.
  - `TraceAbstractor` ([`trace_abstractor.py`](../backend/shadow_learning/trace_abstractor.py)) compiles traces into parameterized JSON `SkillTemplate`s (saved under `data/skills/`) for safe, guardrail-checked replay via `NexoraOrchestrator.replay_skill()`.
- **`ShadowLearningScheduler` ([`task_scheduler.py`](../backend/shadow_learning/task_scheduler.py)):** Schedules recurring interval and cron commands via `APScheduler` (or stdlib threading fallback).

---

## 6. Security & Resource Constraints

- **Localhost Only:** `backend/main.py` binds strictly to `127.0.0.1` (default port `8765`) with restricted localhost CORS origins.
- **Session Token Auth:** All privileged REST endpoints require `Authorization: Bearer <NEXORA_SESSION_TOKEN>`. WebSocket `/ws/agent` requires `?token=...` or an initial `{"type": "auth", "token": "..."}` message within 5 seconds.
- **Panic Switch (`InterruptBus`):** Global `Ctrl+Shift+Space` hotkey (`pynput`), REST `/interrupt/panic`, and voice barge-in set a shared `asyncio.Event` (`halt_event`), cancel active tasks, fail pending confirmations safely, and broadcast `interrupt` events.
- **Hardware / VRAM Budget (`backend/config.py`):** Configured for a default `12.0 GB` VRAM envelope (`vision_parsing: 2.5 GB`, `stt: 1.2 GB`, `tts: 0.4 GB`, `headroom: 1.0 GB`, `ollama` local VLM `+8.0 GB` when active).
