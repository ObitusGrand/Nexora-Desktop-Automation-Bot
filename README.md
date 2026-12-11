# NEXORA — Autonomous Multimodal Desktop Automation Agent

**Nexora** is a privacy-first, local-first desktop automation agent that perceives Windows UIs via accessibility trees and vision models, reasons over Set-of-Mark (SoM) annotated screens, executes actions across OS APIs, browser DOM, and human-like GUI input, autofills forms from an encrypted local memory vault, learns repetitive workflows by demonstration, and supports full-duplex voice interaction with barge-in interruption.

> **Current Implementation Status:** All backend phases (Phases 1–7 and Demonstration Shadow Learning) are implemented and verified with offline tests. A desktop frontend (`ui/` Tauri v2 HUD overlay) is planned in [`.ai/plan.md`](.ai/plan.md) and has not yet been built.

---

## Core Capabilities

- **Multimodal Screen Perception:** Combines `mss` screen capture with Windows per-monitor DPI normalization, Windows UI Automation (`pywinauto`), and OmniParser vision (`YOLO` + `PaddleOCR` with `EasyOCR`/`pytesseract` CPU fallbacks), fused via IoU deduplication (`0.7`) into Set-of-Mark (`[1]`, `[2]`, ...) element registries.
- **Autonomous Reasoning & Guardrails:** Observe → Think → Act → Verify async `StateMachine` with SSIM visual state verification, tiered `Guardrails` (`SAFE`, `CONFIRM`, `BLOCKED`), interactive confirmation gates, and a global `Ctrl+Shift+Space` `InterruptBus`.
- **Hybrid Execution Router:** Classifies commands across `DIRECT_OS` (`os.startfile`, `pathlib`, Windows Search), `BROWSER_DOM` (Playwright CDP), and `VISUAL_GUI` (cubic Bezier cursor trajectories with Fitts's Law easing + variable-cadence keyboard/clipboard injection).
- **Encrypted Memory Vault & Form Autofill:** AES-encrypted SQLite (`StructuredVault` via `cryptography.fernet` + OS `keyring`/PBKDF2) paired with local ChromaDB (`VectorStore`) and semantic `FormMapper` with regex validation and mandatory confirmation before clicking `Submit`.
- **Full-Duplex Voice Pipeline:** 16 kHz `AudioStream` + `SileroVAD` 30 ms frame scanning + `Faster-Whisper` STT (with hesitation filler stripping and `<400 ms` backchannel suppression) + sentence-chunked `TTSStreamer` (`Kokoro` / `pyttsx3`) with `<50 ms` barge-in queue flush.
- **Shadow Learning & Background Scheduling:**
  - `ShadowLearningPipeline` captures `Label -> Value` form fills and emits `MEMORY_PROPOSAL` events.
  - `EventRecorder` (`300x300` cursor crops + UIA metadata), `TraceAbstractor` (`{{parameter}}` JSON `SkillTemplate` compiler), and `PatternMiner` (rolling n-gram hash of `(ProcessName, ElementRole, ActionType)` detecting `>=4`-step workflows repeated `>=3` times) compile and replay learned skills.
  - `ShadowLearningScheduler` runs interval and cron background tasks via `APScheduler` (with a threading fallback).

---

## Architecture Overview

```text
  REST / WebSocket (/ws/agent)  <────>  VoiceController (AudioStream / SileroVAD / Whisper / TTS)
               │                                       │
               ▼                                       ▼
                     NexoraOrchestrator (backend/core/orchestrator.py)
        ┌───────────────────┬──────────────────┬──────────────────┬──────────────────┐
        ▼                   ▼                  ▼                  ▼                  ▼
  InterruptBus        StateMachine       Memory Vault      Shadow Learning     TaskScheduler
  & Guardrails     (Observe-Think-      (StructuredVault   (EventRecorder,     (APScheduler /
                   Act-Verify Loop)      VectorStore,       TraceAbstractor,    Cron & Interval)
                          │              FormMapper)        PatternMiner,
              ┌───────────┴───────────┐                     ShadowPipeline)
              ▼                       ▼
     PerceptionPipeline       Execution Channels
   (ScreenCapture, UIA,     (OSCommandExecutor,
    OmniParser, Fusion,      BrowserGhost CDP,
    SoMAnnotator, VLM)       BezierMouse, Keyboard)
```

For deep subsystem details, see [`docs/architecture.md`](docs/architecture.md).

---

## Repository Structure

```text
Nexora/
├── .ai/
│   ├── plan.md                        # Master architectural blueprint
│   └── memory.md                      # Live build state and session handoff log
├── docs/
│   ├── architecture.md                # Subsystem architecture, data flows & security model
│   ├── api_reference.md               # REST & WebSocket (/ws/agent) protocol specification
│   └── development.md                 # Module guide, extension points & troubleshooting
├── backend/
│   ├── main.py                        # FastAPI + WebSocket daemon (127.0.0.1:8765)
│   ├── config.py                      # Pydantic settings, VRAM budget & startup validation
│   ├── vlm_client.py                  # Unified VLM REST client (Gemini/Claude/Ollama/OpenAI)
│   ├── core/
│   │   ├── orchestrator.py            # NexoraOrchestrator unifying all subsystems
│   │   ├── state_machine.py           # Observe-Think-Act-Verify async execution loop
│   │   ├── interrupt_bus.py           # Thread-safe panic switch & voice barge-in event bus
│   │   ├── guardrails.py              # Tiered risk classifier (safe / confirm / blocked)
│   │   └── vlm_adapter.py             # Structured VLMAction adapter (SDK + REST fallback)
│   ├── perception/
│   │   ├── screen_capture.py          # mss capture & Windows DPI coordinate normalizer
│   │   ├── uia_tree.py                # pywinauto Windows UI Automation extractor
│   │   ├── omniparser_engine.py       # YOLO icon detection + Paddle/Easy/Tesseract OCR
│   │   ├── fusion.py                  # UIA + Vision IoU deduplication
│   │   ├── som_annotator.py           # Set-of-Mark numbered box renderer (OpenCV / PIL)
│   │   └── perception_pipeline.py     # End-to-end perception cycle orchestration
│   ├── execution/
│   │   ├── router.py                  # DIRECT_OS / BROWSER_DOM / VISUAL_GUI classifier
│   │   ├── os_commands.py             # os.startfile, pathlib, Windows Search executor
│   │   ├── browser_ghost.py           # Playwright CDP background browser automation
│   │   ├── bezier_mouse.py            # Cubic Bezier + Fitts's Law mouse controller
│   │   └── keyboard_controller.py     # Variable-cadence typing & clipboard injection
│   ├── memory_vault/
│   │   ├── structured_db.py           # Fernet AES-encrypted SQLite profile vault
│   │   ├── vector_store.py            # Local ChromaDB episodic/biographical memory
│   │   └── form_mapper.py             # Label-to-vault mapper, validation & option matching
│   ├── voice/
│   │   ├── audio_stream.py            # sounddevice 16 kHz input/output audio streams
│   │   ├── vad_bargein.py             # Silero VAD 30 ms scanner & barge-in controller
│   │   ├── stt_engine.py              # Faster-Whisper transcription & filler suppression
│   │   ├── tts_engine.py              # Streaming TTS (Kokoro / pyttsx3 fallback)
│   │   └── voice_pipeline.py          # Full-duplex VoiceController
│   └── shadow_learning/
│       ├── event_recorder.py          # pynput click/Enter/Tab hook & 300x300 cursor cropper
│       ├── trace_abstractor.py        # Parameterized JSON SkillTemplate compiler
│       ├── pattern_miner.py           # Rolling n-gram repetitive workflow detector
│       ├── shadow_pipeline.py         # Label->Value behavior capture & MEMORY_PROPOSAL
│       └── task_scheduler.py          # APScheduler background task manager
├── tests/
│   ├── test_phase7_orchestration.py   # Cross-module & orchestrator integration tests
│   ├── test_phase7_api.py             # FastAPI REST & WebSocket endpoint tests
│   └── test_shadow_learning_demo.py   # Repairs & Phase 4 demonstration learning tests
├── data/                              # Runtime logs, vault DB, ChromaDB, recordings, skills
├── .env.example                       # Environment variable template
├── requirements.txt                   # Python 3.12 / 3.13 backend dependencies
├── start_server.py                    # Startup wrapper with environment/directory checks
└── test_verification_1_1.py           # Interactive WebSocket & Ctrl+Shift+Space latency check
```

---

## Quick Start

### 1. Environment & Dependencies

Use **Python 3.12** (recommended for full ML/TTS compatibility such as `kokoro`) or **Python 3.13**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Optional (NVIDIA GPU): install CUDA 12.1 PyTorch first
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

# Install backend dependencies
pip install -r requirements.txt

# Optional: install Playwright Chromium for BrowserGhost CDP automation
playwright install chromium
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and set at least a strong session token and your chosen VLM provider:

```env
NEXORA_SESSION_TOKEN=your_random_secure_token
NEXORA_VLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
```

Key settings in `backend/config.py` accept either `NEXORA_*` prefixes or unprefixed names (for `SESSION_TOKEN`, `FORCE_CPU`, `VRAM_BUDGET_GB`, `VLM_PROVIDER`, and `DATA_DIR`).

### 3. Optional Model Weights

Place the OmniParser **`icon_detect_v3`** weights (MIT-licensed YOLOv9-E TorchScript detector from [`microsoft/OmniParser-v2.0`](https://huggingface.co/microsoft/OmniParser-v2.0)) at `weights/icon_detect_v3/model.pt` (configured via `OMNIPARSER_ICON_DET_MODEL`):

```powershell
New-Item -ItemType Directory -Force weights\icon_detect_v3
curl.exe -L -o weights\icon_detect_v3\model.pt https://huggingface.co/microsoft/OmniParser-v2.0/resolve/main/icon_detect_v3/model.pt
```

`OmniParserEngine` auto-detects the TorchScript `icon_detect_v3` backend from the path (inference needs only `torch`/`torchvision`); a legacy Ultralytics `weights/icon_detect.pt` checkpoint is also still supported. If the weights are absent, `OmniParserEngine` skips icon detection and relies on UIA + OCR.

### 4. Start the Daemon

```powershell
python start_server.py
```

Or launch directly with Uvicorn:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

- **Health check:** `GET http://127.0.0.1:8765/health`
- **WebSocket:** `ws://127.0.0.1:8765/ws/agent?token=<NEXORA_SESSION_TOKEN>`
- **Security invariant:** The server binds strictly to `127.0.0.1` and requires Bearer token authentication on all privileged REST routes and WebSocket connections.

---

## Running Tests

The test suite runs offline using deterministic stubs/mocks for OS hooks, screen capture, audio devices, and cloud VLM calls:

```powershell
# Using pytest (in .venv)
pytest tests/ -v

# Using standard unittest (e.g. if FastAPI is installed in another interpreter)
python -m unittest tests.test_phase7_orchestration tests.test_phase7_api tests.test_shadow_learning_demo -v
```

Note: In environments missing `fastapi` or `cryptography`, the corresponding test cases (`test_phase7_api.py` or Fernet vault tests) automatically skip cleanly.

---

## Documentation Index

- **[System Architecture & Security](docs/architecture.md)** — Subsystem interactions, Observe-Think-Act-Verify loop, memory vault, voice barge-in, shadow learning, and hardware/VRAM constraints.
- **[REST & WebSocket API Reference](docs/api_reference.md)** — Complete endpoint catalog, authentication, payloads, and real-time WebSocket event schemas.
- **[Modules & Development Guide](docs/development.md)** — Module/class inventory, extension patterns, Python 3.12 vs. 3.13 notes, OCR fallbacks, and troubleshooting.
