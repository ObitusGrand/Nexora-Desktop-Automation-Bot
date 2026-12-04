# NEXORA: Autonomous Multimodal Desktop Automation Agent

> **AGENT INSTRUCTION:** You are the Lead Systems Architect and AI Builder for **Nexora**. Read this `plan.md` and `memory.md` before writing any code. Never skip subphases. Every subphase must pass its **Verification Gate** before you update `memory.md` and proceed to the next subphase.

---

## 0. System Overview and Hardware Constraints

Nexora is a privacy-first, full-duplex, multimodal desktop assistant capable of understanding every element on screen, executing OS/Web tasks, auto-filling forms from a local encrypted memory vault, learning repetitive user workflows (Shadow Learning), and conversing with sub-150 ms barge-in voice interruption.

### Target Hardware Profile and Resource Budget

- **Primary GPU budget:** Approximately 12 GB VRAM (for example, RTX 3060) and 16 GB system RAM, with a fallback profile for lightweight CPU/iGPU execution.
- **Concurrency and VRAM allocation rules:**
  - **Vision parsing** (**OmniParser v2**: YOLOv9-E / YOLOv8 interactive region detector + Florence-2 / PaddleOCR): approximately 2.5 GB VRAM.
  - **Speech-to-text** (**Faster-Whisper** `small.en` or `distil-large-v3` INT8): approximately 1.2 GB VRAM.
  - **Text-to-speech** (**Kokoro-82M** ONNX/PyTorch): approximately 400 MB VRAM/RAM.
  - **Reasoning VLM:** Hybrid routing—Cloud API (Gemini 2.5 Flash / Claude) for zero-VRAM, high-speed reasoning, or a local quantized VLM (`UI-TARS-7B-Q4` / `Qwen2.5-VL-7B`) via Ollama/vLLM when offline.
- **Security constraint:** All local HTTP/WebSocket daemons **must** bind strictly to `127.0.0.1` with a session bearer token. Never bind to `0.0.0.0`.

---

## 1. Repository Directory Structure

Maintain this exact modular structure. Do not flatten modules into single scripts.

```text
nexora/
├── plan.md                        # Master architectural blueprint (read-only reference)
├── memory.md                      # Live state, progress tracker, and lessons learned
├── .env.example                   # API keys, model paths, hardware flags
├── requirements.txt               # Pinned Python 3.12 dependencies
├── backend/
│   ├── main.py                    # FastAPI + WebSocket orchestrator entry point
│   ├── config.py                  # Pydantic settings and VRAM budget manager
│   ├── core/
│   │   ├── state_machine.py       # Observe -> Think -> Act -> Verify async loop
│   │   ├── interrupt_bus.py       # Global asyncio.Event bus for Panic Switch and Voice Barge-in
│   │   └── guardrails.py          # Tiered risk classifier (Safe vs. Confirmation-Required)
│   ├── perception/
│   │   ├── screen_capture.py      # Ultra-fast mss capture + monitor DPI scaling normalizer
│   │   ├── omniparser_engine.py   # YOLO icon detection + PaddleOCR text extraction
│   │   ├── uia_tree.py             # Windows pywinauto / Accessibility tree extractor
│   │   └── som_annotator.py       # Set-of-Mark (SoM) bounding box drawer and ID coordinate map
│   ├── execution/
│   │   ├── router.py              # Routes commands to OS Shell, Playwright DOM, or GUI Mouse
│   │   ├── bezier_mouse.py        # Human-like cubic Bezier cursor movement and click engine
│   │   ├── keyboard_controller.py # Variable-cadence typing, hotkeys, clipboard injection
│   │   ├── os_commands.py         # Direct folder opening, file search, app launching
│   │   └── browser_ghost.py       # Playwright CDP attach / background form automation
│   ├── memory_vault/
│   │   ├── structured_db.py       # SQLCipher / AES-256 encrypted SQLite for autofill key-values
│   │   ├── vector_store.py        # ChromaDB episodic memory for open-ended form answers
│   │   └── form_mapper.py         # Matches screen form labels to vault keys + regex validation
│   ├── shadow_learning/
│   │   ├── event_recorder.py      # pynput low-overhead click/key hook + 300x300 crop logger
│   │   ├── trace_abstractor.py    # Converts raw action logs into parameterized JSON skills
│   │   └── pattern_miner.py       # Rolling n-gram sequence detector for proactive automation
│   └── voice/
│       ├── audio_stream.py        # Full-duplex sounddevice input/output streams
│       ├── vad_bargein.py         # Silero VAD 30 ms frame scanner + <50 ms TTS buffer flush
│       ├── stt_engine.py          # Faster-Whisper transcription + filler/backchannel filter
│       └── tts_engine.py          # Kokoro-82M streaming synthesis
└── ui/                            # Tauri v2 (Rust + React + Tailwind CSS + Framer Motion)
    ├── src-tauri/                 # Rust window manager (Floating Pill + Click-Through HUD)
    └── src/
        ├── components/
        │   ├── CommandPill.tsx    # Minimalist glassmorphic Spotlight bar + WebGL voice orb
        │   ├── XRayOverlay.tsx    # Transparent fullscreen canvas for SoM bounding boxes
        │   └── VaultToast.tsx      # Permission prompts for Memory Vault and Shadow Learning
        └── hooks/
            └── useDaemonSocket.ts # Bi-directional WebSocket state sync
```

---

## 2. Phased Implementation Plan

### Phase 1: Core Infrastructure, Safety Bus, and Perception Engine

**Goal:** Capture the screen, normalize DPI scaling, detect every word/button/input field, and produce a Set-of-Mark (SoM) annotated image plus coordinate lookup map in under 600 ms.

#### Subphase 1.1: Environment and FastAPI WebSocket Skeleton

- Initialize a Python 3.12 virtual environment (conda or venv).
- Install PyTorch with CUDA 12.1 (`cu121`) first, followed by FastAPI, Uvicorn, mss, opencv-python, and pydantic.
- Build `backend/core/interrupt_bus.py` with a global pynput hardware panic hotkey (`Ctrl+Shift+Space`) that triggers an `asyncio.Event` to halt all running tasks immediately.

> **Verification Gate 1.1:** Run `main.py`, connect via a WebSocket test script, trigger `Ctrl+Shift+Space`, and verify that the interrupt state broadcasts in under 20 ms.

#### Subphase 1.2: Multi-Monitor Capture and DPI Coordinate Normalizer

- Implement `backend/perception/screen_capture.py` using mss.
- Query Windows DPI scaling with `ctypes.windll.shcore.SetProcessDpiAwareness(2)` so logical mouse coordinates match physical screenshot pixels 1:1.

> **Verification Gate 1.2:** Capture a screenshot, log its resolution, and move the mouse to corner and center coordinates to confirm zero DPI drift.

#### Subphase 1.3: Hybrid Screen Parser (OmniParser v2 and Accessibility Tree)

- Implement `uia_tree.py` using pywinauto (`backend="uia"`) to extract native OS interactable control rectangles in under 50 ms.
- Implement `omniparser_engine.py`, loading YOLOv9-E/v8 icon-detection weights and PaddleOCR to detect non-standard web/canvas inputs, icons, and text labels.
- Implement IoU (Intersection over Union) deduplication (`IoU > 0.7`) to merge overlapping Accessibility and Vision boxes.

#### Subphase 1.4: Set-of-Mark (SoM) Visual Annotator

- Implement `som_annotator.py` to draw high-contrast numbered bounding tags (`[1]`, `[2]`, ...) on the screenshot.
- Output a clean JSON element registry:

  ```json
  {
    "id": 14,
    "type": "input",
    "label": "Email Address",
    "bbox": [x1, y1, x2, y2],
    "center": [cx, cy]
  }
  ```

> **Verification Gate 1.4:** Run the perception pipeline on a complex web form screenshot. Verify that the output image has non-overlapping numbered tags and that the JSON registry maps every input field accurately in under 600 ms.

### Phase 2: Action Execution and Autonomous Reasoning Loop

**Goal:** Translate natural-language commands into reliable OS operations, human-like mouse/keyboard actions, and self-healing multi-step executions.

#### Subphase 2.1: Human-Like Mouse and Keyboard Controller

- Build `bezier_mouse.py`, generating cubic Bezier trajectories with randomized control points, Fitts's Law velocity easing, and micro-jitter so clicks never trigger bot-detection heuristics.
- Build `keyboard_controller.py`, supporting `Ctrl+A` -> `Backspace` field clearing, variable keystroke delays (20–55 ms), and fast clipboard injection for long text blocks.

#### Subphase 2.2: Hybrid Execution Router (OS API, GUI, and DOM)

- Build `os_commands.py` to handle file/folder actions directly via Python (`os.startfile`, `pathlib`, and Windows Search indexing) rather than visually hunting for folder icons.
- Build `router.py` to classify tasks into `DIRECT_OS` (open folders/apps), `BROWSER_DOM` (Playwright CDP), or `VISUAL_GUI` (SoM + Bezier mouse).

#### Subphase 2.3: Observe-Think-Act-Verify State Machine

- Build `state_machine.py`. Send the SoM image, element JSON, and user prompt to the VLM.
- Enforce structured Pydantic JSON output from the VLM:

  ```json
  {
    "thought": "...",
    "action_type": "click|type|scroll|open_folder|finish",
    "target_id": 14,
    "value": "...",
    "risk_level": "safe|confirm"
  }
  ```

- Implement visual verification: capture a post-action screenshot 300 ms after execution, compute structural similarity (SSIM) or an OCR diff, and verify that the expected UI state change occurred (for example, a dropdown opened, text appeared, or no error banner appeared).

> **Verification Gate 2.3:** Command Nexora, “Open my Downloads folder, then switch to the browser and click the Next button.” Verify seamless routing and execution.

### Phase 3: Local Memory Vault and Intelligent Form Autofill

**Goal:** Store user personal, academic, and professional profile data locally with explicit permission and autonomously fill multi-page forms (Google Forms and registration portals).

#### Subphase 3.1: Encrypted Structured Vault and ChromaDB Store

- Build `structured_db.py` using SQLite with `cryptography.fernet` (AES-128/256) encryption for deterministic fields (`full_name`, `email`, `phone`, `university`, `prn`, `github_url`, `linkedin_url`, and `address`).
- Build `vector_store.py` using local ChromaDB for long-form biographical/project context (for example, “Describe your experience with AI projects”).

#### Subphase 3.2: Semantic Form Mapper and Validation Engine

- Build `form_mapper.py` to match extracted screen labels (for example, *“Enter your Roll Number / PRN”*) against `structured_db` keys and `vector_store` embeddings.
- Handle radio buttons, checkboxes, date pickers, and multi-select dropdowns by grounding the option text via SoM IDs.
- Add pre-submission validation (email regex and digit-length checks) and a mandatory `GUARDRAIL_CONFIRM` pause before clicking the final **Submit** button.

#### Subphase 3.3: Proactive Memory Capture Hook

When the user manually fills an unknown field on a form, detect the Label -> Typed Value pair and emit a `MEMORY_PROPOSAL` event to the UI asking permission to save the new attribute.

> **Verification Gate 3.3:** Open a 10-field Google Form containing text inputs, radio buttons, and a paragraph prompt. Issue “Nexora, fill out this form” and verify 100% accurate population with a pause at the Submit button.

### Phase 4: Shadow Learning (Learning by Demonstration)

**Goal:** Observe user actions passively or on demand, detect repetitive workflows, and compile them into parameterized, reusable skills.

#### Subphase 4.1: Low-Overhead Event and Crop Recorder

Build `event_recorder.py` using pynput. On every mouse click or Enter/Tab keystroke, record the timestamp, active window title, UIAutomation element metadata, and a lightweight 300x300 pixel screenshot crop centered on the cursor.

#### Subphase 4.2: Trace Abstractor (Log-to-Skill Compiler)

Build `trace_abstractor.py` to feed a recorded demonstration trace to the LLM and generate a parameterized JSON skill template (for example, separating hardcoded button clicks from variable text inputs such as `{{filename}}` or `{{recipient}}`).

#### Subphase 4.3: Repetitive Pattern Miner

Build `pattern_miner.py` using a rolling-window hash of `(ProcessName, ElementRole, ActionType)`. When a sequence of at least four actions repeats three times within a session, trigger a UI notification offering one-click automation.

> **Verification Gate 4.3:** Perform a repetitive four-step task three times. Verify that Nexora detects the pattern, abstracts a JSON skill, and replays it accurately on the fourth run.

### Phase 5: Full-Duplex Voice Pipeline (STT/TTS, Barge-In, and Filler Suppression)

**Goal:** Achieve natural voice interaction where speaking immediately interrupts TTS/automation while ignoring filler words and casual backchannels.

#### Subphase 5.1: Streaming Audio and Silero VAD Barge-In

- Build `audio_stream.py` and `vad_bargein.py`, processing 30 ms audio chunks at 16 kHz via Silero VAD.
- Implement WebRTC acoustic echo cancellation (or a ducking threshold) so speaker output does not self-trigger the microphone.
- When user speech (over 200 ms, confidence over 0.7) is detected during TTS playback, trigger `interrupt_bus` to flush the audio output buffer in under 50 ms.

#### Subphase 5.2: Faster-Whisper STT and Filler/Backchannel Suppression

- Build `stt_engine.py` using faster-whisper.
- **Filler stripper:** Strip isolated hesitation tokens (`um`, `uh`, `er`, `ah`, `hmm`, `like`) via regex and token-level filtering before passing text to the orchestrator.
- **Backchannel classifier:** If TTS is currently speaking and the user utters a sub-400 ms backchannel (`uh-huh`, `okay`, `yeah`, `right`), suppress the barge-in interrupt so Nexora continues speaking smoothly.

#### Subphase 5.3: Low-Latency Kokoro-82M TTS Streamer

Build `tts_engine.py` using Kokoro-82M, streaming sentence chunks directly into the sounddevice output queue for under 300 ms time-to-first-audio.

> **Verification Gate 5.3:** Speak a command containing “um” and “uh”; verify clean transcript execution. Then interrupt Nexora mid-sentence and verify that audio stops in under 100 ms.

### Phase 6: Minimalist Aesthetic UI and HUD Overlay (Tauri v2)

**Goal:** Build an ultra-sleek, low-footprint glassmorphic interface with a transparent click-through visual grounding overlay.

#### Subphase 6.1: Tauri Dual-Window Setup

Configure `tauri.conf.json` with two windows:

- **`command-pill`:** Frameless, always-on-top, draggable 600x64 px translucent pill (`decorations: false`, `transparent: true`, OS Acrylic/Mica blur).
- **`xray-hud`:** Fullscreen transparent overlay with `set_ignore_cursor_events(true)` so all physical user clicks pass straight through to the underlying OS.

#### Subphase 6.2: Glassmorphic Command Pill and Reactive Voice Orb

Build `CommandPill.tsx` with dark frosted glass (`bg-zinc-950/75 backdrop-blur-xl border border-white/10`), smooth spring animations, a reactive WebGL/Canvas audio waveform orb, and a compact status pill (`Observing`, `Thinking`, `Acting`, `Shadow Mode`).

#### Subphase 6.3: Live X-Ray Grounding Canvas and Permission Toasts

- Build `XRayOverlay.tsx` to render glowing cyan/emerald bounding boxes and Bezier cursor paths for 400 ms before Nexora clicks an element.
- Build `VaultToast.tsx` for one-keystroke (`Y/N`) approvals on high-risk actions, memory saves, and shadow skill proposals.

> **Verification Gate 6.3:** Launch the full stack, issue a voice command to fill a form, and verify that the Command Pill waveform reacts, X-Ray boxes highlight target fields smoothly, and memory toasts appear without stealing window focus.
