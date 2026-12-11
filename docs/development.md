# NEXORA Modules, Development & Troubleshooting Guide

---

## 1. Module Inventory & Primary Symbols

| Package | File | Key Classes / Functions |
| :--- | :--- | :--- |
| **Root** | [`backend/config.py`](../backend/config.py) | `Settings`, `settings`, `validate_environment()`, `print_startup_banner()` |
| **Root** | [`backend/main.py`](../backend/main.py) | `app`, `ConnectionManager`, `verify_session_token`, `verify_ws_token`, `main()` |
| **Root** | [`backend/vlm_client.py`](../backend/vlm_client.py) | `VLMClient`, `VLMProvider` (`gemini`, `claude`, `ollama`, `openai`), `VLMResponse`, `create_vlm_client()` |
| **Core** | [`backend/core/orchestrator.py`](../backend/core/orchestrator.py) | `NexoraOrchestrator`, `PendingConfirmation`, `get_orchestrator()`, `set_orchestrator()` |
| **Core** | [`backend/core/state_machine.py`](../backend/core/state_machine.py) | `StateMachine`, `VLMAction`, `ActionType`, `RiskLevel`, `AgentState`, `ExecutionResult`, `PerceptionSnapshot` |
| **Core** | [`backend/core/interrupt_bus.py`](../backend/core/interrupt_bus.py) | `InterruptBus`, `InterruptSource`, `InterruptEvent`, `create_interrupt_bus()`, `get_interrupt_bus()` |
| **Core** | [`backend/core/guardrails.py`](../backend/core/guardrails.py) | `Guardrails`, `RiskAssessment`, `RiskLevel`, `assess_risk()` |
| **Core** | [`backend/core/vlm_adapter.py`](../backend/core/vlm_adapter.py) | `VLMAdapter`, `VLMResponse`, `get_vlm_action()` |
| **Perception** | [`backend/perception/screen_capture.py`](../backend/perception/screen_capture.py) | `ScreenCapture`, `DPIAwareness`, `MonitorInfo`, `CaptureResult` |
| **Perception** | [`backend/perception/uia_tree.py`](../backend/perception/uia_tree.py) | `UIATreeExtractor`, `UIAElement`, `quick_extract_foreground()` |
| **Perception** | [`backend/perception/omniparser_engine.py`](../backend/perception/omniparser_engine.py) | `OmniParserEngine`, `get_som_labeled_image()` |
| **Perception** | [`backend/perception/fusion.py`](../backend/perception/fusion.py) | `fuse_perceptions()`, `calculate_iou()` |
| **Perception** | [`backend/perception/som_annotator.py`](../backend/perception/som_annotator.py) | `SoMAnnotator` |
| **Perception** | [`backend/perception/perception_pipeline.py`](../backend/perception/perception_pipeline.py) | `PerceptionPipeline`, `PerceptionResult`, `quick_perceive()` |
| **Execution** | [`backend/execution/router.py`](../backend/execution/router.py) | `ExecutionRouter`, `ExecutionChannel`, `RoutingDecision`, `route_task()` |
| **Execution** | [`backend/execution/os_commands.py`](../backend/execution/os_commands.py) | `OSCommandExecutor`, `open_downloads()`, `open_documents()`, `open_desktop()`, `search_for_file()` |
| **Execution** | [`backend/execution/browser_ghost.py`](../backend/execution/browser_ghost.py) | `BrowserGhost`, `quick_navigate()` |
| **Execution** | [`backend/execution/bezier_mouse.py`](../backend/execution/bezier_mouse.py) | `BezierCursor`, `MouseController`, `quick_click()`, `quick_double_click()` |
| **Execution** | [`backend/execution/keyboard_controller.py`](../backend/execution/keyboard_controller.py) | `KeyboardController`, `quick_type()`, `clear_and_type()` |
| **Vault** | [`backend/memory_vault/structured_db.py`](../backend/memory_vault/structured_db.py) | `StructuredVault`, `VaultKeyManager` |
| **Vault** | [`backend/memory_vault/vector_store.py`](../backend/memory_vault/vector_store.py) | `VectorStore`, `store_bio_context()`, `store_project_context()`, `store_skill()` |
| **Vault** | [`backend/memory_vault/form_mapper.py`](../backend/memory_vault/form_mapper.py) | `FormMapper`, `FieldMatch`, `VAULT_KEY_ALIASES`, `FIELD_LABEL_MAP` |
| **Voice** | [`backend/voice/audio_stream.py`](../backend/voice/audio_stream.py) | `AudioStream`, `create_audio_stream()` |
| **Voice** | [`backend/voice/vad_bargein.py`](../backend/voice/vad_bargein.py) | `SileroVAD`, `BargeInController`, `VADPipeline`, `VADResult`, `VADState` |
| **Voice** | [`backend/voice/stt_engine.py`](../backend/voice/stt_engine.py) | `STTEngine`, `TranscriptionResult` |
| **Voice** | [`backend/voice/tts_engine.py`](../backend/voice/tts_engine.py) | `TTSEngine`, `TTSStreamer`, `TTSChunk` |
| **Voice** | [`backend/voice/voice_pipeline.py`](../backend/voice/voice_pipeline.py) | `VoiceController` |
| **Shadow** | [`backend/shadow_learning/event_recorder.py`](../backend/shadow_learning/event_recorder.py) | `EventRecorder`, `RecordedEvent` |
| **Shadow** | [`backend/shadow_learning/trace_abstractor.py`](../backend/shadow_learning/trace_abstractor.py) | `TraceAbstractor`, `SkillTemplate`, `SkillStep`, `SkillParameter` |
| **Shadow** | [`backend/shadow_learning/pattern_miner.py`](../backend/shadow_learning/pattern_miner.py) | `PatternMiner`, `SKILL_PROPOSAL` |
| **Shadow** | [`backend/shadow_learning/shadow_pipeline.py`](../backend/shadow_learning/shadow_pipeline.py) | `ShadowLearningPipeline`, `BehaviorPattern`, `MEMORY_PROPOSAL` |
| **Shadow** | [`backend/shadow_learning/task_scheduler.py`](../backend/shadow_learning/task_scheduler.py) | `ShadowLearningScheduler`, `TaskRegistry`, `schedule_cron()`, `schedule_interval()` |

---

## 2. Environment Configuration Reference

Variables defined in [`.env.example`](../.env.example) and parsed in [`backend/config.py`](../backend/config.py):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `NEXORA_SESSION_TOKEN` | `changeme_generate_secure_random_string` | Bearer auth token for REST & WebSocket |
| `NEXORA_FORCE_CPU` | `false` | Force CPU-only inference even if CUDA is present |
| `NEXORA_VRAM_BUDGET_GB` | `12.0` | VRAM budget used to check `can_run_local_vlm` |
| `NEXORA_VLM_PROVIDER` | `gemini` | Active VLM provider (`gemini`, `claude`, `ollama`) |
| `GEMINI_API_KEY` | `None` | Google Gemini API key |
| `CLAUDE_API_KEY` | `None` | Anthropic Claude API key |
| `OPENAI_API_KEY` | `None` | OpenAI key (supported in `VLMClient`) |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_VLM_MODEL` | `qwen2.5-vl-7b` | Ollama multimodal model tag |
| `WHISPER_MODEL_SIZE` | `small.en` | `tiny.en` / `base.en` / `small.en` / `medium.en` / `large-v3` / `distil-large-v3` |
| `WHISPER_COMPUTE_TYPE` | `float16` | `float16` / `int8` / `int8_float16` |
| `KOKORO_VOICE` | `af_heart` | Voice ID when Kokoro TTS is installed |
| `SILERO_VAD_THRESHOLD` | `0.7` | Speech detection threshold (`0.0`–`1.0`) |
| `OMNIPARSER_ICON_DET_MODEL` | `weights/icon_detect_v3/model.pt` | Icon detection checkpoint path (`icon_detect_v3` TorchScript YOLOv9-E by default; legacy Ultralytics `icon_detect.pt` also supported) |
| `PADDLE_OCR_LANG` | `en` | OCR language code |
| `NEXORA_DATA_DIR` | `./data` | Base directory for logs, vault, recordings, skills |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## 3. Extending Nexora

- **Injecting Custom Subsystems:** `NexoraOrchestrator` and `StateMachine` accept explicit subsystem instances in `__init__`, making it straightforward to swap in custom VLM adapters, perception engines, or mock hardware layers.
- **Adding Form Fields & Validation:** Extend `FIELD_LABEL_MAP`, `VAULT_KEY_ALIASES`, and `VALIDATION_PATTERNS` in [`backend/memory_vault/form_mapper.py`](../backend/memory_vault/form_mapper.py) and `StructuredVault.STANDARD_FIELDS` in [`backend/memory_vault/structured_db.py`](../backend/memory_vault/structured_db.py).
- **Adding Background Jobs:** Use `orchestrator.schedule_command_task(...)` or the `@schedule_interval` / `@schedule_cron` decorators from [`backend/shadow_learning/task_scheduler.py`](../backend/shadow_learning/task_scheduler.py).

---

## 4. Known Limitations & Troubleshooting

### PaddleOCR CPU oneDNN Error on Windows
PaddlePaddle 3.x can raise `NotImplementedError: ConvertPirAttribute2RuntimeAttribute ...` on CPU-only setups. `OmniParserEngine` sets `FLAGS_use_mkldnn=0` / `PADDLE_DISABLE_ONEDNN=1` and automatically falls back to `easyocr` or `pytesseract` if installed. For best OCR performance, either install CUDA-enabled `paddlepaddle` or install `easyocr`.

### Missing `weights/icon_detect_v3/model.pt`
Download the MIT-licensed `icon_detect_v3` TorchScript weights from [`microsoft/OmniParser-v2.0`](https://huggingface.co/microsoft/OmniParser-v2.0) (`icon_detect_v3/model.pt`). If OmniParser weights are absent, `OmniParserEngine` logs a warning and skips icon detection while continuing with UIA + OCR.

### Python 3.12 vs. Python 3.13
- `kokoro` TTS is currently unavailable on Python 3.13; `TTSEngine` automatically falls back to `pyttsx3` (wrapped in COM initialization on background threads).
- Python 3.12 is recommended if full `kokoro` and Florence-2 wheel compatibility is needed.

### Browser Automation (`BrowserGhost`)
To attach via CDP without stealing window focus, launch Chrome or Edge with remote debugging enabled:
```powershell
chrome.exe --remote-debugging-port=9222
```
And install Playwright browsers (`playwright install chromium`).

### Windows Console Encoding & Sandboxed Loopback Tests
- Console startup scripts wrap Unicode symbols for `cp1252` terminals.
- On Windows, Python's `ProactorEventLoop` creates a loopback `socketpair` for `_make_self_pipe()`. Running `asyncio` or `TestClient` tests inside environments that block localhost port binding will stall unless socket creation is permitted.
