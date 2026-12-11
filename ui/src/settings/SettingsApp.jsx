import React, { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Brain,
  Clock,
  Cpu,
  Database,
  ExternalLink,
  Eye,
  EyeOff,
  Lock,
  Mic,
  MicOff,
  Minus,
  Play,
  RefreshCw,
  Search,
  Settings2,
  ShieldAlert,
  Sliders,
  Square,
  Trash2,
  Volume2,
  X,
  Zap,
} from "lucide-react";
import StatusBeacon, { resolveVisualState } from "../shared/StatusBeacon";
import { useNexoraSocket } from "../shared/useNexoraSocket";
import nexoraLogo from "../assets/nexora_logo.png";

const NAV_ITEMS = [
  { id: "brain", label: "Reasoning Brain", icon: Brain, desc: "VLM providers, models & VRAM" },
  { id: "voice", label: "Voice Studio", icon: Volume2, desc: "Whisper STT, Silero VAD & Kokoro TTS" },
  { id: "vault", label: "Memory Vault", icon: Lock, desc: "Encrypted fields & ChromaDB memories" },
  { id: "shadow", label: "Shadow & Skills", icon: Zap, desc: "Demonstration recorder & skill replay" },
  { id: "scheduler", label: "Scheduler", icon: Clock, desc: "Automated recurring background tasks" },
  { id: "system", label: "Overlay & System", icon: Sliders, desc: "Auth, mouse cadence, hotkeys & debug" },
];

const PROVIDERS = [
  { id: "groq", name: "Groq Cloud", defaultModel: "openai/gpt-oss-20b", note: "Ultra-fast inference" },
  { id: "gemini", name: "Google Gemini", defaultModel: "gemini-2.5-flash", note: "Multimodal vision" },
  { id: "claude", name: "Anthropic Claude", defaultModel: "claude-sonnet-4-20250514", note: "High-precision reasoning" },
  { id: "ollama", name: "Ollama Local", defaultModel: "qwen2.5-vl-7b", note: "100% offline local VLM" },
];

export default function SettingsApp() {
  const [section, setSection] = useState("brain");
  const [toast, setToast] = useState(null);

  const {
    serverUrl,
    token,
    wsConnected,
    wsAuthed,
    latencyMs,
    agentState,
    health,
    config,
    micActive,
    micPhase,
    micLevel,
    speaking,
    autoHideOnObserve,
    autoSpeak,
    setAutoHideOnObserve,
    setAutoSpeak,
    updateConnectionSettings,
    apiFetch,
    wsSend,
    loadConfig,
    pollHealth,
    triggerPanic,
    clearInterrupt,
    toggleMic,
    playWavB64,
    sendCommand,
  } = useNexoraSocket({ subscribeUiEvents: false, disableAutoTts: true });

  // Brain state
  const [provider, setProvider] = useState("groq");
  const [model, setModel] = useState("openai/gpt-oss-20b");
  const [apiKey, setApiKey] = useState("");

  // Voice state
  const [voiceStatus, setVoiceStatus] = useState(null);
  const [ttsVoice, setTtsVoice] = useState("af_heart");
  const [ttsSpeed, setTtsSpeed] = useState(1.0);
  const [ttsText, setTtsText] = useState("NEXORA voice subsystem is online and ready for commands.");
  const [testTranscript, setTestTranscript] = useState("");
  const [vadThreshold, setVadThreshold] = useState(0.7);
  const [whisperModel, setWhisperModel] = useState("small.en");

  // Vault state
  const [vaultFields, setVaultFields] = useState({});
  const [revealVault, setRevealVault] = useState(false);
  const [newVaultKey, setNewVaultKey] = useState("");
  const [newVaultVal, setNewVaultVal] = useState("");
  const [vectorText, setVectorText] = useState("");
  const [vectorQuery, setVectorQuery] = useState("");
  const [vectorResults, setVectorResults] = useState([]);

  // Shadow state
  const [skills, setSkills] = useState([]);
  const [recording, setRecording] = useState(false);
  const [compileName, setCompileName] = useState("");
  const [skillParams, setSkillParams] = useState({});

  // Scheduler state
  const [schedTasks, setSchedTasks] = useState([]);
  const [schedId, setSchedId] = useState("");
  const [schedCmd, setSchedCmd] = useState("");
  const [schedSec, setSchedSec] = useState(300);

  // System / Runtime state
  const [urlInput, setUrlInput] = useState(serverUrl);
  const [tokenInput, setTokenInput] = useState(token);
  const [showToken, setShowToken] = useState(false);
  const [logLevel, setLogLevel] = useState("INFO");
  const [mouseMin, setMouseMin] = useState(150);
  const [mouseMax, setMouseMax] = useState(250);
  const [clickHold, setClickHold] = useState(35);
  const [ollamaUrl, setOllamaUrl] = useState("http://127.0.0.1:11434");

  const showToast = useCallback((msg, tone = "ok") => {
    setToast({ msg, tone, id: Date.now() });
    setTimeout(() => setToast(null), 3200);
  }, []);

  useEffect(() => {
    setUrlInput(serverUrl);
    setTokenInput(token);
  }, [serverUrl, token]);

  useEffect(() => {
    if (!config) return;
    setProvider(config.vlm_provider || "groq");
    setModel(config.vlm_model || "openai/gpt-oss-20b");
    if (config.silero_vad_threshold !== undefined) setVadThreshold(config.silero_vad_threshold);
    if (config.whisper_model) setWhisperModel(config.whisper_model);
    if (config.log_level) setLogLevel(config.log_level);
    if (config.mouse_move_min_ms !== undefined) setMouseMin(config.mouse_move_min_ms);
    if (config.mouse_move_max_ms !== undefined) setMouseMax(config.mouse_move_max_ms);
    if (config.click_hold_ms !== undefined) setClickHold(config.click_hold_ms);
    if (config.ollama_base_url) setOllamaUrl(config.ollama_base_url);
  }, [config]);

  useEffect(() => {
    const offNav = window.nexoraElectron?.onNavigateSection?.((sec) => {
      if (sec) setSection(sec);
    });
    return () => {
      if (offNav) offNav();
    };
  }, []);

  const loadVoice = useCallback(async () => {
    const res = await apiFetch("/voice/status");
    if (res && !res.__error) {
      setVoiceStatus(res);
      if (res.voice_info?.voice) setTtsVoice(res.voice_info.voice);
      if (res.voice_info?.speed) setTtsSpeed(res.voice_info.speed);
    }
  }, [apiFetch]);

  const loadVault = useCallback(async (reveal = revealVault) => {
    const res = await apiFetch(`/vault/fields?include_values=${reveal}`);
    if (res && !res.__error) setVaultFields(res.fields || {});
  }, [apiFetch, revealVault]);

  const loadSkills = useCallback(async () => {
    const res = await apiFetch("/shadow/skills");
    if (res && !res.__error) setSkills(res.skills || []);
  }, [apiFetch]);

  const loadScheduler = useCallback(async () => {
    const res = await apiFetch("/scheduler/tasks");
    if (res && !res.__error) setSchedTasks(res.tasks || []);
  }, [apiFetch]);

  useEffect(() => {
    if (!wsAuthed && !token) return;
    if (section === "brain" || section === "system") loadConfig();
    if (section === "voice") loadVoice();
    if (section === "vault") loadVault(revealVault);
    if (section === "shadow") loadSkills();
    if (section === "scheduler") loadScheduler();
  }, [section, wsAuthed, token, loadConfig, loadVoice, loadVault, loadSkills, loadScheduler, revealVault]);

  const visualState = useMemo(
    () =>
      resolveVisualState({
        connected: wsConnected,
        wsAuthed,
        healthReachable: Boolean(health),
        agentState,
        micActive,
        speaking,
        perceiveBusy: false,
      }),
    [wsConnected, wsAuthed, health, agentState, micActive, speaking]
  );

  // Actions
  const saveBrainConfig = async () => {
    const res = await apiFetch("/config/vlm", {
      method: "POST",
      body: JSON.stringify({
        provider,
        model: model.trim() || null,
        api_key: apiKey.trim() || null,
      }),
    });
    if (res && !res.__error) {
      setApiKey("");
      await loadConfig();
      await pollHealth();
      window.nexoraElectron?.broadcastSync?.("config-updated", {});
      showToast(`Active brain set to ${res.vlm_provider} · ${res.vlm_model}`);
    } else {
      showToast(res?.detail || "Failed to update brain config", "err");
    }
  };

  const saveRuntimeConfig = async () => {
    const res = await apiFetch("/config/runtime", {
      method: "POST",
      body: JSON.stringify({
        log_level: logLevel,
        silero_vad_threshold: Number(vadThreshold),
        mouse_move_min_ms: Number(mouseMin),
        mouse_move_max_ms: Number(mouseMax),
        click_hold_ms: Number(clickHold),
        ollama_base_url: ollamaUrl.trim(),
        whisper_model_size: whisperModel,
      }),
    });
    if (res && !res.__error) {
      await loadConfig();
      window.nexoraElectron?.broadcastSync?.("config-updated", {});
      showToast("Runtime tuning updated");
    } else {
      showToast(res?.detail || "Failed to update runtime config", "err");
    }
  };

  const vramBudget = config?.vram_budget_gb || 12.0;
  const vramAlloc = config?.vram_allocations || { vision_parsing: 2.5, stt: 1.2, tts: 0.4, headroom: 1.0 };
  const vramUsed = config?.estimated_vram_usage_gb || 5.1;

  return (
    <div style={{ width: "100%", height: "100%", padding: 10 }}>
      <div
        className="glass-panel"
        style={{
          width: "100%",
          height: "100%",
          borderRadius: 20,
          display: "flex",
          flexDirection: "column",
          overflow: "hidden",
          position: "relative",
        }}
      >
        {/* CUSTOM GLASS TITLEBAR */}
        <header
          className="drag-region"
          style={{
            height: 54,
            flexShrink: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "0 14px 0 18px",
            borderBottom: "1px solid var(--border-subtle)",
            background: "rgba(255, 255, 255, 0.02)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div
              style={{
                width: 30,
                height: 30,
                borderRadius: 9,
                overflow: "hidden",
                border: "1px solid rgba(156, 200, 227, 0.36)",
                boxShadow: "0 0 12px rgba(93, 143, 184, 0.22)",
                display: "grid",
                placeItems: "center",
                flexShrink: 0,
              }}
            >
              <img
                src={nexoraLogo}
                alt="NEXORA"
                style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
              />
            </div>
            <div>
              <div style={{ display: "flex", alignItems: "baseline", gap: 7 }}>
                <span className="nx-brand-wordmark" style={{ fontSize: "0.9rem", letterSpacing: "0.12em" }}>
                  NEXORA
                </span>
                <span style={{ fontSize: "0.82rem", fontWeight: 600, color: "var(--text-secondary)", letterSpacing: "-0.01em" }}>
                  Settings Workspace
                </span>
              </div>
              <div style={{ fontSize: "0.69rem", color: "var(--text-muted)" }}>
                Unified Configuration &amp; Subsystem Controls
              </div>
            </div>
          </div>

          <div className="no-drag" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <StatusBeacon
              state={visualState}
              onClick={() => (visualState === "halted" ? clearInterrupt() : pollHealth())}
            />
            {latencyMs !== null && wsAuthed && (
              <span
                style={{
                  fontSize: "0.7rem",
                  fontFamily: "var(--mono)",
                  color: "var(--text-muted)",
                  padding: "4px 8px",
                  borderRadius: 999,
                  border: "1px solid var(--border-subtle)",
                  background: "rgba(255, 255, 255, 0.03)",
                }}
              >
                {latencyMs}ms
              </span>
            )}
            <button
              type="button"
              onClick={() => window.nexoraElectron?.openDebugConsole?.(token)}
              className="nx-btn nx-btn-ghost nx-btn-sm"
              title="Open Server Master Debug Console in Browser"
            >
              <ExternalLink size={13} />
              <span>Debug Console</span>
            </button>
            <button
              type="button"
              onClick={triggerPanic}
              className="nx-btn nx-btn-danger nx-btn-sm"
              title="Panic Halt (Ctrl+Shift+Space)"
            >
              <ShieldAlert size={13} />
              <span>Halt</span>
            </button>
            <button
              type="button"
              onClick={() => window.nexoraElectron?.minimizeSettings?.()}
              className="nx-icon-btn"
              style={{ width: 28, height: 28 }}
              title="Minimize"
            >
              <Minus size={14} />
            </button>
            <button
              type="button"
              onClick={() => window.nexoraElectron?.closeSettings?.()}
              className="nx-icon-btn"
              style={{ width: 28, height: 28 }}
              title="Close Settings"
            >
              <X size={14} />
            </button>
          </div>
        </header>

        {/* BODY: SIDEBAR + PAGE */}
        <div style={{ flex: 1, display: "flex", minHeight: 0 }}>
          {/* Sidebar */}
          <aside
            style={{
              width: 224,
              flexShrink: 0,
              borderRight: "1px solid var(--border-subtle)",
              background: "rgba(5, 9, 20, 0.42)",
              padding: "14px 10px",
              display: "flex",
              flexDirection: "column",
              gap: 5,
            }}
          >
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = section === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setSection(item.id)}
                  style={{
                    width: "100%",
                    display: "flex",
                    alignItems: "center",
                    gap: 10,
                    padding: "10px 11px",
                    borderRadius: 11,
                    border: `1px solid ${active ? "rgba(56, 189, 248, 0.35)" : "transparent"}`,
                    background: active
                      ? "linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(167, 139, 250, 0.08))"
                      : "transparent",
                    color: active ? "#fff" : "var(--text-muted)",
                    textAlign: "left",
                    cursor: "pointer",
                    transition: "all 0.16s ease",
                  }}
                >
                  <Icon size={16} color={active ? "#38bdf8" : "currentColor"} />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: "0.82rem", fontWeight: 600 }}>{item.label}</div>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                      {item.desc}
                    </div>
                  </div>
                </button>
              );
            })}

            <div
              style={{
                marginTop: "auto",
                padding: "10px 11px",
                borderTop: "1px solid var(--border-subtle)",
                fontSize: "0.71rem",
                color: "var(--text-muted)",
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <div>Summon Bar: <code style={{ color: "var(--cyan)" }}>Alt+Space</code></div>
              <div>Panic Switch: <code style={{ color: "var(--rose)" }}>Ctrl+Shift+Space</code></div>
            </div>
          </aside>

          {/* Main Settings Content */}
          <main style={{ flex: 1, minWidth: 0, overflowY: "auto", padding: "18px 22px" }}>
            <AnimatePresence mode="wait">
              {/* 1. AI REASONING BRAIN */}
              {section === "brain" && (
                <motion.div
                  key="brain"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.18 }}
                  style={{ display: "flex", flexDirection: "column", gap: 16 }}
                >
                  <div>
                    <h2 style={{ margin: 0, fontSize: "1.06rem" }}>AI Reasoning Brain (VLM / LLM)</h2>
                    <p style={{ margin: "4px 0 0", fontSize: "0.79rem", color: "var(--text-muted)" }}>
                      Switch reasoning providers at runtime without restarting the Nexora daemon.
                    </p>
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 10 }}>
                    {PROVIDERS.map((p) => {
                      const selected = provider === p.id;
                      const keyReady = config?.vlm_keys_configured?.[p.id];
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => {
                            setProvider(p.id);
                            setModel(p.defaultModel);
                          }}
                          className="glass-card"
                          style={{
                            textAlign: "left",
                            cursor: "pointer",
                            borderColor: selected ? "rgba(56, 189, 248, 0.55)" : "var(--border-subtle)",
                            background: selected ? "rgba(56, 189, 248, 0.1)" : "var(--glass-card)",
                            display: "flex",
                            flexDirection: "column",
                            gap: 5,
                          }}
                        >
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", width: "100%" }}>
                            <strong style={{ fontSize: "0.86rem", color: "#fff" }}>{p.name}</strong>
                            <span
                              style={{
                                fontSize: "0.68rem",
                                fontFamily: "var(--mono)",
                                padding: "2px 7px",
                                borderRadius: 999,
                                background: keyReady ? "var(--emerald-dim)" : "var(--amber-dim)",
                                color: keyReady ? "var(--emerald)" : "var(--amber)",
                              }}
                            >
                              {keyReady ? "Ready" : "Needs Key"}
                            </span>
                          </div>
                          <span style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>{p.note}</span>
                          <span style={{ fontSize: "0.72rem", fontFamily: "var(--mono)", color: "var(--cyan)" }}>
                            {p.defaultModel}
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 11 }}>
                    <div style={{ display: "grid", gridTemplateColumns: "100px 1fr", gap: 10, alignItems: "center" }}>
                      <label style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>Model ID</label>
                      <input
                        className="nx-input"
                        type="text"
                        value={model}
                        onChange={(e) => setModel(e.target.value)}
                        placeholder="e.g. openai/gpt-oss-20b"
                      />
                    </div>
                    <div style={{ display: "grid", gridTemplateColumns: "100px 1fr", gap: 10, alignItems: "center" }}>
                      <label style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>API Key</label>
                      <input
                        className="nx-input"
                        type="password"
                        value={apiKey}
                        onChange={(e) => setApiKey(e.target.value)}
                        placeholder="Leave blank to keep configured .env key"
                      />
                    </div>
                    <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                      <button type="button" onClick={saveBrainConfig} className="nx-btn">
                        Apply Brain Config
                      </button>
                    </div>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <Cpu size={15} color="#38bdf8" />
                        <strong style={{ fontSize: "0.85rem" }}>Hardware &amp; VRAM Budget</strong>
                      </div>
                      <span style={{ fontSize: "0.75rem", fontFamily: "var(--mono)", color: config?.cuda_available ? "var(--emerald)" : "var(--amber)" }}>
                        {config?.cuda_available ? "CUDA GPU Active" : "CPU Mode"}
                      </span>
                    </div>
                    <div
                      style={{
                        height: 10,
                        borderRadius: 99,
                        background: "rgba(4, 7, 15, 0.85)",
                        border: "1px solid var(--border-subtle)",
                        overflow: "hidden",
                        display: "flex",
                      }}
                    >
                      <div style={{ width: `${Math.min(100, ((vramAlloc.vision_parsing || 2.5) / vramBudget) * 100)}%`, background: "var(--cyan)" }} title="Vision Parsing" />
                      <div style={{ width: `${Math.min(100, ((vramAlloc.stt || 1.2) / vramBudget) * 100)}%`, background: "var(--violet)" }} title="Whisper STT" />
                      <div style={{ width: `${Math.min(100, ((vramAlloc.tts || 0.4) / vramBudget) * 100)}%`, background: "var(--emerald)" }} title="Kokoro TTS" />
                      {provider === "ollama" && (
                        <div style={{ width: `${Math.min(100, (8.0 / vramBudget) * 100)}%`, background: "var(--amber)" }} title="Local Ollama VLM" />
                      )}
                    </div>
                    <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      Estimated Footprint: <strong style={{ color: "var(--text-primary)" }}>{vramUsed.toFixed(1)} GB</strong> of {vramBudget.toFixed(1)} GB budget
                    </div>
                  </div>
                </motion.div>
              )}

              {/* 2. VOICE STUDIO */}
              {section === "voice" && (
                <motion.div
                  key="voice"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.18 }}
                  style={{ display: "flex", flexDirection: "column", gap: 14 }}
                >
                  <div>
                    <h2 style={{ margin: 0, fontSize: "1.06rem" }}>Voice Studio (STT, Full-Duplex VAD &amp; TTS)</h2>
                    <p style={{ margin: "4px 0 0", fontSize: "0.79rem", color: "var(--text-muted)" }}>
                      Configure Faster-Whisper transcription, Silero VAD barge-in, and Kokoro-82M / pyttsx3 speech synthesis.
                    </p>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong style={{ fontSize: "0.86rem" }}>Voice Input &amp; Full-Duplex VAD</strong>
                      <span style={{ fontSize: "0.73rem", fontFamily: "var(--mono)", color: "var(--cyan)" }}>
                        {voiceStatus?.stt_model || whisperModel} ({voiceStatus?.stt_compute_type || "auto"}) · Barge-ins: {voiceStatus?.barge_in_count ?? 0}
                      </span>
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                      <button
                        type="button"
                        onClick={toggleMic}
                        className={`nx-btn ${micPhase === "speaking" ? "nx-btn-danger" : ""}`}
                      >
                        {micPhase === "speaking" ? <MicOff size={15} /> : <Mic size={15} />}
                        <span>
                          {micPhase === "speaking"
                            ? "Hearing Speech... (Pause to Send)"
                            : micPhase === "listening"
                            ? "Listening... (Speak Now)"
                            : micPhase === "processing"
                            ? "Transcribing (Whisper)..."
                            : "Auto-VAD Desktop Mic (Whisper)"}
                        </span>
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          const r = await apiFetch("/voice/start", { method: "POST" });
                          if (r && !r.__error) {
                            showToast(r.running ? "Full-duplex VAD started" : "Host microphone unavailable", r.running ? "ok" : "err");
                            pollHealth();
                          }
                        }}
                        className="nx-btn nx-btn-secondary"
                      >
                        Start Full-Duplex VAD
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          await apiFetch("/voice/stop", { method: "POST" });
                          showToast("Full-duplex VAD stopped");
                          pollHealth();
                        }}
                        className="nx-btn nx-btn-ghost"
                      >
                        Stop Full-Duplex
                      </button>
                    </div>

                    {/* Mic level meter */}
                    <div style={{ height: 6, borderRadius: 99, background: "rgba(4,7,15,0.8)", overflow: "hidden", border: "1px solid var(--border-subtle)" }}>
                      <div style={{ height: "100%", width: `${Math.round(micLevel * 100)}%`, background: "linear-gradient(90deg, var(--cyan), var(--violet))", transition: "width 80ms linear" }} />
                    </div>

                    <div style={{ display: "grid", gridTemplateColumns: "140px 1fr 70px", gap: 10, alignItems: "center" }}>
                      <label style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>Silero VAD Threshold</label>
                      <input
                        type="range"
                        min="0.1"
                        max="0.95"
                        step="0.05"
                        value={vadThreshold}
                        onChange={(e) => setVadThreshold(parseFloat(e.target.value))}
                      />
                      <span style={{ fontFamily: "var(--mono)", fontSize: "0.78rem" }}>{Number(vadThreshold).toFixed(2)}</span>
                    </div>

                    <div style={{ display: "flex", gap: 8 }}>
                      <input
                        className="nx-input"
                        style={{ flex: 1 }}
                        value={testTranscript}
                        onChange={(e) => setTestTranscript(e.target.value)}
                        placeholder="Test filler stripping & transcript dispatch (e.g. 'um open downloads')"
                      />
                      <button
                        type="button"
                        className="nx-btn nx-btn-secondary"
                        onClick={async () => {
                          if (!testTranscript.trim()) return;
                          if (!wsSend({ type: "voice_transcript", text: testTranscript.trim(), duration_ms: 1000 })) {
                            await apiFetch("/voice/transcript", { method: "POST", body: JSON.stringify({ text: testTranscript.trim(), duration_ms: 1000 }) });
                          }
                          setTestTranscript("");
                          showToast("Transcript dispatched");
                        }}
                      >
                        Send Transcript
                      </button>
                    </div>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 11 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong style={{ fontSize: "0.86rem" }}>Speech Output (TTS)</strong>
                      <span style={{ fontSize: "0.72rem", fontFamily: "var(--mono)", color: "var(--emerald)" }}>
                        engine: {health?.tts_engine || voiceStatus?.voice_info?.engine || "checking..."}
                      </span>
                    </div>

                    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                      <select
                        className="nx-select"
                        style={{ flex: 1, minWidth: 200 }}
                        value={ttsVoice}
                        onChange={(e) => setTtsVoice(e.target.value)}
                      >
                        {(voiceStatus?.voices?.length ? voiceStatus.voices : [{ id: ttsVoice, name: ttsVoice, engine: "kokoro" }]).map((v) => (
                          <option key={v.id} value={v.id}>
                            [{v.engine}] {v.name}
                          </option>
                        ))}
                      </select>
                      <label style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>Speed</label>
                      <input
                        className="nx-input"
                        type="number"
                        min="0.5"
                        max="2.0"
                        step="0.1"
                        value={ttsSpeed}
                        onChange={(e) => setTtsSpeed(parseFloat(e.target.value || "1.0"))}
                        style={{ width: 76 }}
                      />
                      <button
                        type="button"
                        className="nx-btn nx-btn-secondary"
                        onClick={async () => {
                          const r = await apiFetch("/voice/config", {
                            method: "POST",
                            body: JSON.stringify({ voice: ttsVoice, speed: Number(ttsSpeed) }),
                          });
                          if (r && !r.__error) showToast("TTS voice & speed saved");
                        }}
                      >
                        Apply Voice
                      </button>
                    </div>

                    <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.8rem", cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={autoSpeak}
                        onChange={(e) => setAutoSpeak(e.target.checked)}
                      />
                      <span>Auto-speak task responses from the Overlay Bar</span>
                    </label>

                    <textarea
                      className="nx-textarea"
                      rows={2}
                      value={ttsText}
                      onChange={(e) => setTtsText(e.target.value)}
                    />
                    <div style={{ display: "flex", gap: 8 }}>
                      <button
                        type="button"
                        className="nx-btn"
                        onClick={async () => {
                          const r = await apiFetch("/voice/speak", {
                            method: "POST",
                            body: JSON.stringify({ text: ttsText, play_local: false, return_audio: true }),
                          });
                          if (r?.audio_wav_b64) playWavB64(r.audio_wav_b64);
                          if (r && !r.__error) showToast(`Spoke via ${r.engine || "TTS"}`);
                        }}
                      >
                        Speak Test Phrase
                      </button>
                      <button
                        type="button"
                        className="nx-btn nx-btn-danger"
                        onClick={async () => {
                          if (!wsSend({ type: "voice_bargein" })) {
                            await apiFetch("/voice/bargein", { method: "POST" });
                          }
                          showToast("TTS playback flushed");
                        }}
                      >
                        Flush / Barge-In
                      </button>
                      <button type="button" className="nx-btn nx-btn-ghost" style={{ marginLeft: "auto" }} onClick={saveRuntimeConfig}>
                        Save VAD Threshold
                      </button>
                    </div>
                  </div>
                </motion.div>
              )}

              {/* 3. MEMORY VAULT */}
              {section === "vault" && (
                <motion.div
                  key="vault"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.18 }}
                  style={{ display: "flex", flexDirection: "column", gap: 14 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <div>
                      <h2 style={{ margin: 0, fontSize: "1.06rem" }}>Encrypted Memory Vault &amp; Vector Store</h2>
                      <p style={{ margin: "4px 0 0", fontSize: "0.79rem", color: "var(--text-muted)" }}>
                        AES-encrypted structured autofill profile &amp; ChromaDB semantic Q&amp;A memory.
                      </p>
                    </div>
                    <button
                      type="button"
                      className="nx-btn nx-btn-ok nx-btn-sm"
                      onClick={() => sendCommand("fill out this form")}
                    >
                      Autofill Active Form
                    </button>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong style={{ fontSize: "0.86rem" }}>Structured Profile Fields</strong>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="nx-btn nx-btn-ghost nx-btn-sm"
                          onClick={() => {
                            const next = !revealVault;
                            setRevealVault(next);
                            loadVault(next);
                          }}
                        >
                          {revealVault ? <EyeOff size={13} /> : <Eye size={13} />}
                          <span>{revealVault ? "Mask" : "Reveal"}</span>
                        </button>
                        <button type="button" className="nx-btn nx-btn-ghost nx-btn-sm" onClick={() => loadVault(revealVault)}>
                          <RefreshCw size={13} />
                        </button>
                      </div>
                    </div>

                    <div style={{ display: "flex", gap: 8 }}>
                      <input
                        className="nx-input"
                        style={{ width: 175 }}
                        placeholder="Key (e.g. full_name)"
                        value={newVaultKey}
                        onChange={(e) => setNewVaultKey(e.target.value)}
                      />
                      <input
                        className="nx-input"
                        style={{ flex: 1 }}
                        placeholder="Value"
                        value={newVaultVal}
                        onChange={(e) => setNewVaultVal(e.target.value)}
                      />
                      <button
                        type="button"
                        className="nx-btn"
                        onClick={async () => {
                          if (!newVaultKey.trim() || !newVaultVal.trim()) return;
                          const r = await apiFetch("/vault/fields", {
                            method: "POST",
                            body: JSON.stringify({ field_name: newVaultKey.trim(), value: newVaultVal.trim() }),
                          });
                          if (r && !r.__error) {
                            setNewVaultKey("");
                            setNewVaultVal("");
                            loadVault(revealVault);
                            showToast("Vault field saved");
                          }
                        }}
                      >
                        Save Field
                      </button>
                    </div>

                    <div style={{ maxHeight: 190, overflowY: "auto", border: "1px solid var(--border-subtle)", borderRadius: 10 }}>
                      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.78rem" }}>
                        <thead>
                          <tr style={{ background: "rgba(4,7,15,0.7)", color: "var(--text-muted)", textAlign: "left" }}>
                            <th style={{ padding: "7px 10px" }}>Key</th>
                            <th style={{ padding: "7px 10px" }}>Value</th>
                            <th style={{ padding: "7px 10px", width: 80 }}>Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(vaultFields).length === 0 ? (
                            <tr>
                              <td colSpan={3} style={{ padding: 12, color: "var(--text-muted)" }}>
                                No stored fields yet.
                              </td>
                            </tr>
                          ) : (
                            Object.entries(vaultFields).map(([k, v]) => (
                              <tr key={k} style={{ borderTop: "1px solid var(--border-subtle)" }}>
                                <td style={{ padding: "7px 10px", fontFamily: "var(--mono)", color: "var(--cyan)" }}>{k}</td>
                                <td className="selectable" style={{ padding: "7px 10px" }}>{String(v)}</td>
                                <td style={{ padding: "7px 10px" }}>
                                  <button
                                    type="button"
                                    className="nx-btn nx-btn-danger nx-btn-sm"
                                    onClick={async () => {
                                      await apiFetch(`/vault/fields/${encodeURIComponent(k)}`, { method: "DELETE" });
                                      loadVault(revealVault);
                                    }}
                                  >
                                    <Trash2 size={12} />
                                  </button>
                                </td>
                              </tr>
                            ))
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 9 }}>
                    <strong style={{ fontSize: "0.86rem" }}>Episodic Vector Memory (ChromaDB)</strong>
                    <textarea
                      className="nx-textarea"
                      rows={2}
                      placeholder="Store long-form Q&A or bio context..."
                      value={vectorText}
                      onChange={(e) => setVectorText(e.target.value)}
                    />
                    <div style={{ display: "flex", gap: 8 }}>
                      <button
                        type="button"
                        className="nx-btn"
                        onClick={async () => {
                          if (!vectorText.trim()) return;
                          const r = await apiFetch("/vault/memories", {
                            method: "POST",
                            body: JSON.stringify({ text: vectorText.trim() }),
                          });
                          if (r && !r.__error) {
                            setVectorText("");
                            showToast(`Stored memory ${r.memory_id}`);
                          }
                        }}
                      >
                        Store Memory
                      </button>
                      <input
                        className="nx-input"
                        style={{ flex: 1 }}
                        placeholder="Semantic search query..."
                        value={vectorQuery}
                        onChange={(e) => setVectorQuery(e.target.value)}
                      />
                      <button
                        type="button"
                        className="nx-btn nx-btn-secondary"
                        onClick={async () => {
                          if (!vectorQuery.trim()) return;
                          const r = await apiFetch(`/vault/memories/search?q=${encodeURIComponent(vectorQuery.trim())}&n_results=5`);
                          if (r && !r.__error) setVectorResults(r.results || []);
                        }}
                      >
                        <Search size={13} />
                        <span>Search</span>
                      </button>
                    </div>
                    {vectorResults.length > 0 && (
                      <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 140, overflowY: "auto" }}>
                        {vectorResults.map((item, i) => (
                          <div
                            key={item.id || i}
                            style={{
                              padding: "7px 10px",
                              borderRadius: 8,
                              background: "rgba(4,7,15,0.6)",
                              border: "1px solid var(--border-subtle)",
                              fontSize: "0.76rem",
                            }}
                          >
                            <div style={{ color: "var(--cyan)", fontFamily: "var(--mono)", fontSize: "0.7rem" }}>
                              {item.id} · dist {Number(item.distance ?? 0).toFixed(3)}
                            </div>
                            <div className="selectable" style={{ marginTop: 2 }}>{item.text}</div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </motion.div>
              )}

              {/* 4. SHADOW & SKILLS */}
              {section === "shadow" && (
                <motion.div
                  key="shadow"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.18 }}
                  style={{ display: "flex", flexDirection: "column", gap: 14 }}
                >
                  <div>
                    <h2 style={{ margin: 0, fontSize: "1.06rem" }}>Shadow Learning &amp; Compiled Skills</h2>
                    <p style={{ margin: "4px 0 0", fontSize: "0.79rem", color: "var(--text-muted)" }}>
                      Record user actions with 300×300 cursor crops, compile repetitive workflows, and replay parameterized skills.
                    </p>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 11 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong style={{ fontSize: "0.86rem" }}>Demonstration Recorder</strong>
                      <span style={{ fontSize: "0.74rem", fontFamily: "var(--mono)", color: recording ? "var(--rose)" : "var(--text-muted)" }}>
                        {recording ? "● RECORDING ACTIVE" : "Stopped"}
                      </span>
                    </div>
                    <div style={{ display: "flex", gap: 8 }}>
                      <button
                        type="button"
                        className="nx-btn nx-btn-ok"
                        onClick={async () => {
                          const r = await apiFetch("/shadow/recording/start", { method: "POST" });
                          if (r && !r.__error) {
                            setRecording(true);
                            showToast(`Recording started (${r.session_id})`);
                          }
                        }}
                      >
                        <Play size={13} />
                        <span>Start Recording</span>
                      </button>
                      <button
                        type="button"
                        className="nx-btn nx-btn-danger"
                        onClick={async () => {
                          const r = await apiFetch("/shadow/recording/stop", { method: "POST" });
                          setRecording(false);
                          if (r && !r.__error) showToast(`Stopped (${r.events_count} events captured)`);
                        }}
                      >
                        <Square size={13} />
                        <span>Stop Recording</span>
                      </button>
                    </div>
                    <div style={{ display: "flex", gap: 8 }}>
                      <input
                        className="nx-input"
                        style={{ flex: 1 }}
                        placeholder="Optional skill name (e.g. Rename Report)"
                        value={compileName}
                        onChange={(e) => setCompileName(e.target.value)}
                      />
                      <button
                        type="button"
                        className="nx-btn nx-btn-secondary"
                        onClick={async () => {
                          const r = await apiFetch("/shadow/skills/compile", {
                            method: "POST",
                            body: JSON.stringify({ skill_name: compileName.trim() || null, use_llm: true, save: true }),
                          });
                          if (r && !r.__error) {
                            setCompileName("");
                            loadSkills();
                            showToast("Compiled trace into reusable skill");
                          } else {
                            showToast(r?.detail || "No recorded trace available", "err");
                          }
                        }}
                      >
                        Compile Trace
                      </button>
                    </div>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong style={{ fontSize: "0.86rem" }}>Learned Skills Library ({skills.length})</strong>
                      <button type="button" className="nx-btn nx-btn-ghost nx-btn-sm" onClick={loadSkills}>
                        <RefreshCw size={13} />
                      </button>
                    </div>
                    {skills.length === 0 ? (
                      <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                        No compiled skills loaded yet.
                      </div>
                    ) : (
                      skills.map((sk) => (
                        <div
                          key={sk.skill_id}
                          style={{
                            padding: 11,
                            borderRadius: 10,
                            background: "rgba(4,7,15,0.65)",
                            border: "1px solid var(--border-subtle)",
                            display: "flex",
                            flexDirection: "column",
                            gap: 8,
                          }}
                        >
                          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.8rem" }}>
                            <strong>{sk.name}</strong>
                            <span style={{ fontFamily: "var(--mono)", color: "var(--text-muted)", fontSize: "0.72rem" }}>
                              {sk.process_name} · {(sk.steps || []).length} steps
                            </span>
                          </div>
                          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                            {(sk.parameters || []).map((p) => (
                              <input
                                key={p.name}
                                className="nx-input"
                                style={{ width: 155, padding: "5px 9px", fontSize: "0.76rem" }}
                                placeholder={p.name}
                                value={skillParams[sk.skill_id]?.[p.name] ?? p.default_value ?? ""}
                                onChange={(e) =>
                                  setSkillParams((prev) => ({
                                    ...prev,
                                    [sk.skill_id]: { ...(prev[sk.skill_id] || {}), [p.name]: e.target.value },
                                  }))
                                }
                              />
                            ))}
                            <button
                              type="button"
                              className="nx-btn nx-btn-sm"
                              onClick={async () => {
                                const params = {};
                                for (const p of sk.parameters || []) {
                                  params[p.name] = skillParams[sk.skill_id]?.[p.name] ?? p.default_value ?? "";
                                }
                                const r = await apiFetch(`/shadow/skills/${encodeURIComponent(sk.skill_id)}/replay`, {
                                  method: "POST",
                                  body: JSON.stringify({ params }),
                                });
                                if (r && !r.__error) showToast(`Replayed ${sk.name} (${r.status})`);
                              }}
                            >
                              Replay Skill
                            </button>
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </motion.div>
              )}

              {/* 5. SCHEDULER */}
              {section === "scheduler" && (
                <motion.div
                  key="scheduler"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.18 }}
                  style={{ display: "flex", flexDirection: "column", gap: 14 }}
                >
                  <div>
                    <h2 style={{ margin: 0, fontSize: "1.06rem" }}>Background Task Scheduler</h2>
                    <p style={{ margin: "4px 0 0", fontSize: "0.79rem", color: "var(--text-muted)" }}>
                      Schedule recurring interval commands managed by APScheduler.
                    </p>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                      <input
                        className="nx-input"
                        style={{ width: 150 }}
                        placeholder="Task ID"
                        value={schedId}
                        onChange={(e) => setSchedId(e.target.value)}
                      />
                      <input
                        className="nx-input"
                        style={{ flex: 1, minWidth: 180 }}
                        placeholder="Command to run automatically"
                        value={schedCmd}
                        onChange={(e) => setSchedCmd(e.target.value)}
                      />
                      <input
                        className="nx-input"
                        type="number"
                        min="5"
                        style={{ width: 92 }}
                        value={schedSec}
                        onChange={(e) => setSchedSec(parseInt(e.target.value || "300", 10))}
                        title="Interval in seconds"
                      />
                      <button
                        type="button"
                        className="nx-btn"
                        onClick={async () => {
                          if (!schedId.trim() || !schedCmd.trim()) return;
                          const r = await apiFetch("/scheduler/tasks", {
                            method: "POST",
                            body: JSON.stringify({
                              task_id: schedId.trim(),
                              command: schedCmd.trim(),
                              trigger: "interval",
                              trigger_kwargs: { seconds: Number(schedSec) || 300 },
                            }),
                          });
                          if (r && !r.__error) {
                            setSchedId("");
                            setSchedCmd("");
                            loadScheduler();
                            showToast("Scheduled task created");
                          }
                        }}
                      >
                        Schedule Interval
                      </button>
                    </div>

                    <div style={{ border: "1px solid var(--border-subtle)", borderRadius: 10, overflow: "hidden" }}>
                      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.79rem" }}>
                        <thead>
                          <tr style={{ background: "rgba(4,7,15,0.7)", color: "var(--text-muted)", textAlign: "left" }}>
                            <th style={{ padding: "8px 10px" }}>Task ID</th>
                            <th style={{ padding: "8px 10px" }}>Command</th>
                            <th style={{ padding: "8px 10px", width: 85 }}>Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {schedTasks.length === 0 ? (
                            <tr>
                              <td colSpan={3} style={{ padding: 12, color: "var(--text-muted)" }}>
                                No scheduled tasks.
                              </td>
                            </tr>
                          ) : (
                            schedTasks.map((t) => (
                              <tr key={t.task_id} style={{ borderTop: "1px solid var(--border-subtle)" }}>
                                <td style={{ padding: "8px 10px", fontFamily: "var(--mono)", color: "var(--cyan)" }}>{t.task_id}</td>
                                <td style={{ padding: "8px 10px" }}>{t.command}</td>
                                <td style={{ padding: "8px 10px" }}>
                                  <button
                                    type="button"
                                    className="nx-btn nx-btn-danger nx-btn-sm"
                                    onClick={async () => {
                                      await apiFetch(`/scheduler/tasks/${encodeURIComponent(t.task_id)}`, { method: "DELETE" });
                                      loadScheduler();
                                    }}
                                  >
                                    Remove
                                  </button>
                                </td>
                              </tr>
                            ))
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </motion.div>
              )}

              {/* 6. OVERLAY, EXECUTION & AUTH */}
              {section === "system" && (
                <motion.div
                  key="system"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.18 }}
                  style={{ display: "flex", flexDirection: "column", gap: 14 }}
                >
                  <div>
                    <h2 style={{ margin: 0, fontSize: "1.06rem" }}>Overlay Preferences, Execution &amp; Authentication</h2>
                    <p style={{ margin: "4px 0 0", fontSize: "0.79rem", color: "var(--text-muted)" }}>
                      Manage daemon authentication, overlay capture hiding behavior, Bezier cursor cadence, and debug logging.
                    </p>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <strong style={{ fontSize: "0.86rem" }}>Daemon Connection &amp; Session Auth</strong>
                    <div style={{ display: "grid", gridTemplateColumns: "110px 1fr", gap: 10, alignItems: "center" }}>
                      <label style={{ fontSize: "0.79rem", color: "var(--text-secondary)" }}>Server URL</label>
                      <input className="nx-input" value={urlInput} onChange={(e) => setUrlInput(e.target.value)} />
                    </div>
                    <div style={{ display: "grid", gridTemplateColumns: "110px 1fr auto", gap: 10, alignItems: "center" }}>
                      <label style={{ fontSize: "0.79rem", color: "var(--text-secondary)" }}>Session Token</label>
                      <input
                        className="nx-input"
                        type={showToken ? "text" : "password"}
                        value={tokenInput}
                        onChange={(e) => setTokenInput(e.target.value)}
                        placeholder="NEXORA_SESSION_TOKEN"
                      />
                      <button type="button" className="nx-btn nx-btn-ghost nx-btn-sm" onClick={() => setShowToken((v) => !v)}>
                        {showToken ? "Hide" : "Show"}
                      </button>
                    </div>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 4 }}>
                      <span style={{ fontSize: "0.75rem", color: wsAuthed ? "var(--emerald)" : "var(--amber)" }}>
                        {wsAuthed ? `Connected & Authenticated (${latencyMs ?? "-"} ms)` : "Waiting for valid token / daemon"}
                      </span>
                      <button
                        type="button"
                        className="nx-btn"
                        onClick={() => {
                          updateConnectionSettings(urlInput, tokenInput);
                          showToast("Connection settings updated");
                        }}
                      >
                        Save &amp; Reconnect
                      </button>
                    </div>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <strong style={{ fontSize: "0.86rem" }}>Overlay Behavior</strong>
                    <label style={{ display: "flex", alignItems: "center", gap: 9, fontSize: "0.81rem", cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={autoHideOnObserve}
                        onChange={(e) => {
                          setAutoHideOnObserve(e.target.checked);
                          showToast(e.target.checked ? "Overlay auto-hides during OBSERVE" : "Overlay stays visible during OBSERVE");
                        }}
                      />
                      <span>Automatically hide floating overlay bar during autonomous OBSERVE screen captures</span>
                    </label>
                  </div>

                  <div className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <strong style={{ fontSize: "0.86rem" }}>Execution Cadence &amp; Logging</strong>
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                      <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                        Backend Log Level
                        <select className="nx-select" value={logLevel} onChange={(e) => setLogLevel(e.target.value)}>
                          <option value="DEBUG">DEBUG</option>
                          <option value="INFO">INFO</option>
                          <option value="WARNING">WARNING</option>
                          <option value="ERROR">ERROR</option>
                        </select>
                      </label>
                      <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                        Whisper STT Model
                        <select className="nx-select" value={whisperModel} onChange={(e) => setWhisperModel(e.target.value)}>
                          <option value="tiny.en">tiny.en</option>
                          <option value="base.en">base.en</option>
                          <option value="small.en">small.en</option>
                          <option value="medium.en">medium.en</option>
                          <option value="large-v3">large-v3</option>
                          <option value="distil-large-v3">distil-large-v3</option>
                        </select>
                      </label>
                      <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                        Bezier Move Min / Max (ms)
                        <div style={{ display: "flex", gap: 6 }}>
                          <input className="nx-input" type="number" value={mouseMin} onChange={(e) => setMouseMin(e.target.value)} style={{ width: "50%" }} />
                          <input className="nx-input" type="number" value={mouseMax} onChange={(e) => setMouseMax(e.target.value)} style={{ width: "50%" }} />
                        </div>
                      </label>
                      <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                        Click Hold Duration (ms)
                        <input className="nx-input" type="number" value={clickHold} onChange={(e) => setClickHold(e.target.value)} />
                      </label>
                    </div>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                      Ollama Base URL
                      <input className="nx-input" value={ollamaUrl} onChange={(e) => setOllamaUrl(e.target.value)} />
                    </label>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 4 }}>
                      <button
                        type="button"
                        className="nx-btn nx-btn-secondary"
                        onClick={() => window.nexoraElectron?.openDebugConsole?.(token)}
                      >
                        <ExternalLink size={14} />
                        <span>Open Server Debug Console</span>
                      </button>
                      <button type="button" className="nx-btn" onClick={saveRuntimeConfig}>
                        Apply Runtime Settings
                      </button>
                    </div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </main>
        </div>

        {/* TOAST NOTIFICATION */}
        <AnimatePresence>
          {toast && (
            <motion.div
              key={toast.id}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              style={{
                position: "absolute",
                bottom: 16,
                right: 18,
                padding: "9px 14px",
                borderRadius: 11,
                fontSize: "0.79rem",
                fontWeight: 600,
                background: toast.tone === "err" ? "rgba(127, 29, 29, 0.9)" : "rgba(6, 78, 59, 0.9)",
                border: `1px solid ${toast.tone === "err" ? "rgba(239, 68, 68, 0.6)" : "rgba(16, 185, 129, 0.55)"}`,
                color: "#f8fafc",
                boxShadow: "0 10px 26px rgba(0,0,0,0.45)",
                backdropFilter: "blur(16px)",
              }}
            >
              {toast.msg}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
