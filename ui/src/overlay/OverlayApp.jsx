import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowUp,
  Check,
  ChevronDown,
  ChevronUp,
  EyeOff,
  GripVertical,
  Maximize2,
  MessageSquare,
  Mic,
  MicOff,
  Minimize2,
  ScanEye,
  Settings,
  ShieldAlert,
  Square,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import StatusBeacon, { CompactStatusDot, resolveVisualState, STATE_CONFIG } from "../shared/StatusBeacon";
import { useNexoraSocket } from "../shared/useNexoraSocket";
import nexoraLogo from "../assets/nexora_logo.png";

const QUICK_PROMPTS = [
  "open calc and input 7789",
  "open downloads",
  "fill out this form",
  "open notepad and type Hello from NEXORA",
];

export default function OverlayApp() {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [dotMode, setDotMode] = useState(false);
  const [manualDotMode, setManualDotMode] = useState(false);
  const [expandedTraceIds, setExpandedTraceIds] = useState({});
  const [inputVal, setInputVal] = useState("");
  const [cmdHistory, setCmdHistory] = useState([]);
  const [histIdx, setHistIdx] = useState(-1);
  const [lightboxImage, setLightboxImage] = useState(null);

  const inputRef = useRef(null);
  const feedEndRef = useRef(null);
  const userExpandedRunRef = useRef(false);

  const {
    wsConnected,
    wsAuthed,
    agentState,
    activeCommand,
    health,
    messages,
    proposals,
    guardrailAlerts,
    perceiveBusy,
    micActive,
    micPhase,
    micLevel,
    speaking,
    autoSpeak,
    setAutoSpeak,
    setMessages,
    dismissGuardrailAlert,
    sendCommand,
    perceiveScreen,
    cancelActiveTask,
    triggerPanic,
    clearInterrupt,
    resolveProposal,
    toggleMic,
  } = useNexoraSocket({
    subscribeUiEvents: true,
    onActivity: (entry) => {
      if (entry.kind === "perception") {
        setDotMode(false);
        setManualDotMode(false);
        setDrawerOpen(true);
      } else if (entry.kind === "ask_user") {
        setDotMode(false);
        setManualDotMode(false);
        setDrawerOpen(true);
      } else if (entry.kind === "guardrail_blocked") {
        setDotMode(false);
        setManualDotMode(false);
      }
    },
  });

  const hasGuardrail = proposals.length > 0 || guardrailAlerts.length > 0;
  const visualState = useMemo(
    () =>
      resolveVisualState({
        connected: wsConnected,
        wsAuthed,
        healthReachable: Boolean(health),
        agentState,
        micActive,
        micPhase,
        speaking,
        perceiveBusy,
        hasGuardrail,
      }),
    [wsConnected, wsAuthed, health, agentState, micActive, micPhase, speaking, perceiveBusy, hasGuardrail]
  );

  const isWorking = ["observing", "thinking", "acting", "verifying"].includes(visualState);
  const isHalted = ["halted", "interrupted"].includes(visualState);
  const isDotView = dotMode && !hasGuardrail && !drawerOpen && !lightboxImage;

  // Expand automatically whenever a guardrail confirmation/block occurs
  useEffect(() => {
    if (hasGuardrail) {
      setDotMode(false);
      setManualDotMode(false);
    }
  }, [hasGuardrail]);

  // Compact into execution dot when voice/agent begins execution unless user clicked to expand
  useEffect(() => {
    if ((isWorking || micPhase === "processing") && !hasGuardrail && !userExpandedRunRef.current) {
      setDrawerOpen(false);
      setLightboxImage(null);
      setDotMode(true);
    }
  }, [isWorking, micPhase, hasGuardrail]);

  // Restore to compact pill (without opening drawer) once execution and speech settle
  useEffect(() => {
    if (dotMode && !manualDotMode && !isWorking && !speaking && micPhase === "idle" && !activeCommand && !hasGuardrail) {
      const timer = setTimeout(() => {
        setDotMode(false);
        userExpandedRunRef.current = false;
      }, 450);
      return () => clearTimeout(timer);
    }
  }, [dotMode, manualDotMode, isWorking, speaking, micPhase, activeCommand, hasGuardrail]);

  // Resize transparent Electron window cleanly while switching compact dot <-> pill <-> guardrail/drawer
  useEffect(() => {
    if (window.nexoraElectron?.setOverlayBounds) {
      if (isDotView) {
        window.nexoraElectron.setOverlayBounds({ width: 78, height: 78, focusable: false });
      } else if (lightboxImage) {
        window.nexoraElectron.setOverlayBounds({ width: 740, height: 540, focusable: true });
      } else if (drawerOpen) {
        window.nexoraElectron.setOverlayBounds({ width: 740, height: 490, focusable: true });
      } else if (hasGuardrail) {
        const cardRows = proposals.length + guardrailAlerts.length;
        const guardHeight = Math.min(340, 145 + cardRows * 68);
        window.nexoraElectron.setOverlayBounds({
          width: 740,
          height: guardHeight,
          focusable: true,
          activate: true,
        });
      } else {
        window.nexoraElectron.setOverlayBounds({ width: 740, height: 96, focusable: true });
      }
      return;
    }

    if (!window.nexoraElectron?.setOverlayHeight) return;
    let h = 96;
    if (lightboxImage) {
      h = 540;
    } else if (drawerOpen) {
      h = 490;
    } else if (hasGuardrail) {
      h = 260;
    }
    window.nexoraElectron.setOverlayHeight(h);
  }, [isDotView, drawerOpen, hasGuardrail, proposals.length, guardrailAlerts.length, lightboxImage]);

  // Auto-scroll chat drawer to latest item
  useEffect(() => {
    if (drawerOpen) {
      feedEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages.length, drawerOpen]);

  // Main/Tray hotkeys
  useEffect(() => {
    const offPerceive = window.nexoraElectron?.onTriggerPerceive?.(() => {
      perceiveScreen();
    });
    const offFocus = window.nexoraElectron?.onOverlayFocusInput?.(() => {
      setManualDotMode(false);
      setDotMode(false);
      setTimeout(() => inputRef.current?.focus(), 40);
    });
    return () => {
      if (offPerceive) offPerceive();
      if (offFocus) offFocus();
    };
  }, [perceiveScreen]);

  const dispatchCommandInDotMode = async (cmd) => {
    userExpandedRunRef.current = false;
    setManualDotMode(false);
    setLightboxImage(null);
    setDrawerOpen(false);
    setDotMode(true);
    await sendCommand(cmd);
  };

  const handleSubmit = async (e) => {
    e?.preventDefault?.();
    const cmd = inputVal.trim();
    if (!cmd) return;
    setCmdHistory((prev) => [cmd, ...prev.slice(0, 29)]);
    setHistIdx(-1);
    setInputVal("");
    await dispatchCommandInDotMode(cmd);
  };

  const handleKeyDown = (e) => {
    if (e.key === "ArrowUp" && cmdHistory.length > 0) {
      e.preventDefault();
      const next = Math.min(histIdx + 1, cmdHistory.length - 1);
      setHistIdx(next);
      setInputVal(cmdHistory[next]);
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      const next = Math.max(histIdx - 1, -1);
      setHistIdx(next);
      setInputVal(next >= 0 ? cmdHistory[next] : "");
    } else if (e.key === "Escape") {
      if (lightboxImage) setLightboxImage(null);
      else if (drawerOpen) setDrawerOpen(false);
      else window.nexoraElectron?.hideOverlay?.();
    }
  };

  const handleBeaconClick = () => {
    if (isHalted) {
      clearInterrupt();
    } else if (!wsAuthed) {
      window.nexoraElectron?.openSettings?.("system");
    } else {
      setDrawerOpen((v) => !v);
    }
  };

  const handlePerceiveClick = async () => {
    await perceiveScreen();
    setDrawerOpen(true);
  };

  const beamColor =
    visualState === "observing" || visualState === "listening"
      ? "linear-gradient(90deg, transparent, rgba(156, 200, 227, 0.92), transparent)"
      : visualState === "speaking"
      ? "linear-gradient(90deg, transparent, rgba(196, 181, 253, 0.85), transparent)"
      : visualState === "blocked" || visualState === "guardrail"
      ? "linear-gradient(90deg, transparent, rgba(248, 113, 113, 0.9), transparent)"
      : "linear-gradient(90deg, transparent, rgba(140, 184, 214, 0.95), transparent)";

  const stateMeta = STATE_CONFIG[visualState] || STATE_CONFIG.idle;

  if (isDotView) {
    return (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "grid",
          placeItems: "center",
        }}
      >
        <CompactStatusDot
          state={visualState}
          micLevel={micLevel}
          title={`${stateMeta.label}${activeCommand ? `: ${activeCommand}` : ""} · Click to expand`}
          onClick={() => {
            userExpandedRunRef.current = true;
            setManualDotMode(false);
            setDotMode(false);
          }}
        />
      </div>
    );
  }

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        padding: "14px 18px",
        display: "flex",
        flexDirection: "column",
        justifyContent: "flex-end",
        gap: 10,
        position: "relative",
      }}
    >
      {/* IMAGE LIGHTBOX */}
      <AnimatePresence>
        {lightboxImage && (
          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.96 }}
            transition={{ duration: 0.18 }}
            className="apple-glass-panel"
            style={{
              borderRadius: 20,
              padding: 12,
              display: "flex",
              flexDirection: "column",
              gap: 8,
              flex: 1,
              minHeight: 0,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span
                  style={{
                    width: 20,
                    height: 20,
                    borderRadius: 6,
                    overflow: "hidden",
                    border: "1px solid rgba(156, 200, 227, 0.34)",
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
                </span>
                <span className="nx-brand-wordmark" style={{ fontSize: "0.72rem", letterSpacing: "0.12em" }}>
                  NEXORA
                </span>
                <span style={{ fontSize: "0.75rem", fontWeight: 500, color: "rgba(226, 232, 240, 0.65)" }}>
                  · Set-of-Mark Perceived Screen
                </span>
              </div>
              <button
                type="button"
                className="apple-icon-btn ghost"
                onClick={() => setLightboxImage(null)}
                title="Close Preview"
                style={{ width: 26, height: 26 }}
              >
                <X size={14} />
              </button>
            </div>
            <div
              style={{
                flex: 1,
                minHeight: 0,
                background: "rgba(10, 12, 16, 0.84)",
                borderRadius: 12,
                overflow: "hidden",
                display: "grid",
                placeItems: "center",
                border: "1px solid rgba(255, 255, 255, 0.08)",
              }}
            >
              <img
                src={lightboxImage}
                alt="Perceived Screen"
                style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
              />
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* EXPANDABLE CHAT & ACTIVITY DRAWER */}
      <AnimatePresence>
        {!lightboxImage && drawerOpen && (
          <motion.div
            initial={{ opacity: 0, y: 14, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 12, scale: 0.985 }}
            transition={{ type: "spring", stiffness: 390, damping: 32 }}
            className="apple-glass-panel"
            style={{
              borderRadius: 22,
              display: "flex",
              flexDirection: "column",
              flex: 1,
              minHeight: 0,
              overflow: "hidden",
            }}
          >
            {/* Drawer Header */}
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                padding: "10px 14px",
                borderBottom: "1px solid rgba(255, 255, 255, 0.08)",
                background: "rgba(255, 255, 255, 0.025)",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                <span
                  style={{
                    width: 22,
                    height: 22,
                    borderRadius: 6,
                    overflow: "hidden",
                    border: "1px solid rgba(156, 200, 227, 0.36)",
                    boxShadow: "0 0 8px rgba(93, 143, 184, 0.2)",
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
                </span>
                <span className="nx-brand-wordmark" style={{ fontSize: "0.78rem", letterSpacing: "0.13em" }}>
                  NEXORA
                </span>
                <span style={{ fontSize: "0.74rem", fontWeight: 400, color: "rgba(226, 232, 240, 0.52)" }}>
                  Conversation
                </span>
                {activeCommand && (
                  <span
                    style={{
                      fontSize: "0.7rem",
                      fontFamily: "var(--mono)",
                      color: "#c4dfee",
                      background: "rgba(93, 143, 184, 0.16)",
                      border: "1px solid rgba(156, 200, 227, 0.26)",
                      padding: "2px 8px",
                      borderRadius: 999,
                      maxWidth: 230,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {activeCommand}
                  </span>
                )}
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <button
                  type="button"
                  onClick={() => setAutoSpeak(!autoSpeak)}
                  title="Toggle auto-speak responses"
                  className={`apple-pill-btn sm ${autoSpeak ? "active" : ""}`}
                >
                  {autoSpeak ? <Volume2 size={13} /> : <VolumeX size={13} />}
                  <span>{autoSpeak ? "Voice On" : "Muted"}</span>
                </button>
                <button
                  type="button"
                  onClick={triggerPanic}
                  title="Emergency Panic Halt (Ctrl+Shift+Space)"
                  className="apple-pill-btn danger sm"
                >
                  <ShieldAlert size={13} />
                  <span>Halt</span>
                </button>
                <button
                  type="button"
                  onClick={() => setMessages([])}
                  title="Clear conversation"
                  className="apple-icon-btn ghost"
                >
                  <Trash2 size={13} />
                </button>
                <button
                  type="button"
                  onClick={() => setDrawerOpen(false)}
                  title="Collapse Drawer"
                  className="apple-icon-btn ghost"
                >
                  <X size={14} />
                </button>
              </div>
            </div>

            {/* Conversation Feed */}
            <div
              style={{
                flex: 1,
                overflowY: "auto",
                padding: "12px 14px",
                display: "flex",
                flexDirection: "column",
                gap: 9,
              }}
            >
              {messages.length === 0 && (
                <div
                  style={{
                    margin: "auto",
                    textAlign: "center",
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    gap: 10,
                    padding: "18px 12px",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 2 }}>
                    <div
                      style={{
                        width: 40,
                        height: 40,
                        borderRadius: 11,
                        overflow: "hidden",
                        border: "1px solid rgba(156, 200, 227, 0.36)",
                        boxShadow: "0 8px 22px rgba(0, 0, 0, 0.4), 0 0 18px rgba(93, 143, 184, 0.25)",
                        flexShrink: 0,
                      }}
                    >
                      <img
                        src={nexoraLogo}
                        alt="NEXORA"
                        style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
                      />
                    </div>
                    <span className="nx-brand-wordmark" style={{ fontSize: "1.05rem", letterSpacing: "0.15em" }}>
                      NEXORA
                    </span>
                  </div>
                  <div style={{ fontSize: "0.8rem", color: "rgba(241, 245, 249, 0.92)", fontWeight: 600 }}>
                    Ready to assist on your desktop
                  </div>
                  <div style={{ fontSize: "0.71rem", color: "rgba(226, 232, 240, 0.52)", maxWidth: 420 }}>
                    Pass any command to compact into a live status dot, or click the mic to speak hands-free.
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6, justifyContent: "center", marginTop: 4 }}>
                    {QUICK_PROMPTS.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => dispatchCommandInDotMode(q)}
                        className="apple-pill-btn sm"
                        style={{ fontSize: "0.68rem", color: "rgba(226, 232, 240, 0.82)" }}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {messages.map((m) => {
                if (m.role === "user") {
                  return (
                    <motion.div
                      key={m.id}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      style={{
                        alignSelf: "flex-end",
                        maxWidth: "82%",
                        background: "rgba(93, 143, 184, 0.2)",
                        border: "1px solid rgba(156, 200, 227, 0.28)",
                        boxShadow: "inset 0 1px 0 rgba(214, 234, 248, 0.14)",
                        borderRadius: "16px 16px 5px 16px",
                        padding: "7px 12px",
                        fontSize: "0.74rem",
                        lineHeight: 1.4,
                        color: "#f5f7fa",
                      }}
                    >
                      {m.kind === "voice" && (
                        <div style={{ fontSize: "0.61rem", color: "#9cc8e3", fontWeight: 600, marginBottom: 2 }}>
                          VOICE
                        </div>
                      )}
                      <div className="selectable">{m.text}</div>
                    </motion.div>
                  );
                }

                if (m.role === "perception") {
                  return (
                    <motion.div
                      key={m.id}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      style={{
                        alignSelf: "flex-start",
                        width: "88%",
                        background: "rgba(255, 255, 255, 0.045)",
                        border: "1px solid rgba(156, 200, 227, 0.24)",
                        borderRadius: 14,
                        padding: 10,
                        display: "flex",
                        flexDirection: "column",
                        gap: 7,
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <div>
                          <div style={{ fontSize: "0.73rem", fontWeight: 600, color: "#9cc8e3" }}>{m.title}</div>
                          <div style={{ fontSize: "0.65rem", color: "rgba(226, 232, 240, 0.55)" }}>{m.text}</div>
                        </div>
                        {m.imageB64 && (
                          <button
                            type="button"
                            className="apple-pill-btn sm"
                            onClick={() => setLightboxImage(m.imageB64)}
                          >
                            <Maximize2 size={12} />
                            <span>Inspect</span>
                          </button>
                        )}
                      </div>
                      {m.imageB64 && (
                        <img
                          src={m.imageB64}
                          alt="Perceived screen"
                          onClick={() => setLightboxImage(m.imageB64)}
                          style={{
                            width: "100%",
                            maxHeight: 140,
                            objectFit: "cover",
                            borderRadius: 9,
                            border: "1px solid rgba(255, 255, 255, 0.09)",
                            cursor: "pointer",
                          }}
                        />
                      )}
                    </motion.div>
                  );
                }

                const isGuardrail = m.role === "guardrail";
                const steps = Array.isArray(m.steps) ? m.steps : [];
                const showSteps = Boolean(expandedTraceIds[m.id]);

                return (
                  <motion.div
                    key={m.id}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    style={{
                      alignSelf: "flex-start",
                      maxWidth: "88%",
                      background: isGuardrail
                        ? "rgba(239, 68, 68, 0.12)"
                        : m.ok === false
                        ? "rgba(239, 68, 68, 0.09)"
                        : "rgba(255, 255, 255, 0.048)",
                      border: `1px solid ${
                        isGuardrail || m.ok === false
                          ? "rgba(248, 113, 113, 0.34)"
                          : "rgba(255, 255, 255, 0.09)"
                      }`,
                      borderRadius: "16px 16px 16px 5px",
                      padding: "7px 12px",
                      fontSize: "0.73rem",
                      lineHeight: 1.44,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                        fontSize: "0.64rem",
                        fontWeight: 600,
                        color: isGuardrail || m.ok === false ? "#fca5a5" : "#6ee7b7",
                        marginBottom: 2,
                      }}
                    >
                      <span>
                        {m.title}
                        {m.duration_ms ? ` · ${Math.round(m.duration_ms)} ms` : ""}
                      </span>
                      {steps.length > 0 && (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedTraceIds((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                          }
                          style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 3,
                            background: "rgba(255,255,255,0.06)",
                            border: "1px solid rgba(255,255,255,0.09)",
                            borderRadius: 999,
                            padding: "1px 7px",
                            color: "rgba(226, 232, 240, 0.62)",
                            fontSize: "0.6rem",
                            cursor: "pointer",
                          }}
                        >
                          <span>{steps.length} step{steps.length > 1 ? "s" : ""}</span>
                          {showSteps ? <ChevronUp size={10} /> : <ChevronDown size={10} />}
                        </button>
                      )}
                    </div>
                    <div className="selectable" style={{ color: "rgba(245, 247, 250, 0.95)", whiteSpace: "pre-wrap" }}>
                      {m.text}
                    </div>
                    {showSteps && steps.length > 0 && (
                      <div
                        style={{
                          marginTop: 6,
                          paddingTop: 5,
                          borderTop: "1px solid rgba(255, 255, 255, 0.08)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 3,
                        }}
                      >
                        {steps.map((st, idx) => (
                          <div
                            key={`${m.id}_s_${idx}`}
                            style={{
                              fontSize: "0.64rem",
                              fontFamily: "var(--mono)",
                              color: st.ok === false ? "#fca5a5" : "rgba(226, 232, 240, 0.56)",
                            }}
                          >
                            · {st.title}{st.text ? ` — ${st.text}` : ""}
                          </div>
                        ))}
                      </div>
                    )}
                  </motion.div>
                );
              })}
              <div ref={feedEndRef} />
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* INLINE GUARDRAILS & PROPOSALS */}
      <AnimatePresence>
        {!lightboxImage && hasGuardrail && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 10 }}
            className={`apple-glass-panel ${guardrailAlerts.length > 0 ? "apple-guard-rose" : "apple-guard-amber"}`}
            style={{
              borderRadius: 18,
              padding: "10px 13px",
              display: "flex",
              flexDirection: "column",
              gap: 8,
              maxHeight: 195,
              overflowY: "auto",
            }}
          >
            {guardrailAlerts.map((alert) => (
              <div
                key={alert.id}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                }}
              >
                <div style={{ display: "flex", alignItems: "flex-start", gap: 8, minWidth: 0 }}>
                  <ShieldAlert size={16} color="#f87171" style={{ flexShrink: 0, marginTop: 2 }} />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: "0.73rem", fontWeight: 600, color: "#fecaca" }}>
                      Guardrail Triggered · {alert.actionType || "Blocked"}
                    </div>
                    <div style={{ fontSize: "0.69rem", color: "rgba(226, 232, 240, 0.8)", lineHeight: 1.35 }}>
                      {alert.reason}
                    </div>
                    {alert.command && (
                      <div style={{ fontSize: "0.63rem", fontFamily: "var(--mono)", color: "rgba(226, 232, 240, 0.52)", marginTop: 1 }}>
                        {alert.command}
                      </div>
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => dismissGuardrailAlert(alert.id)}
                  className="apple-pill-btn sm"
                  style={{ fontSize: "0.68rem", flexShrink: 0 }}
                >
                  Dismiss
                </button>
              </div>
            ))}

            {proposals.map((p) => {
              const isConfirm = p.category === "confirm";
              return (
                <div
                  key={p.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "flex-start", gap: 8, minWidth: 0 }}>
                    {isConfirm && <ShieldAlert size={15} color="#fbbf24" style={{ flexShrink: 0, marginTop: 2 }} />}
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontSize: "0.73rem", fontWeight: 600, color: "#fde68a" }}>
                        {p.title}
                      </div>
                      <div
                        style={{
                          fontSize: "0.69rem",
                          color: "rgba(226, 232, 240, 0.8)",
                          lineHeight: 1.35,
                        }}
                      >
                        {p.data?.guardrail_reason ||
                          p.data?.reason ||
                          p.data?.target_label ||
                          `${p.data?.key || ""} = ${p.data?.value || ""}`}
                      </div>
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                    <button
                      type="button"
                      onClick={() => resolveProposal(p, true)}
                      className="apple-pill-btn ok sm"
                      style={{ fontSize: "0.68rem" }}
                    >
                      <Check size={12} />
                      <span>Approve</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => resolveProposal(p, false)}
                      className="apple-pill-btn danger sm"
                      style={{ fontSize: "0.68rem" }}
                    >
                      <X size={12} />
                      <span>Deny</span>
                    </button>
                  </div>
                </div>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>

      {/* FLOATING COMMAND BAR PILL */}
      <motion.form
        onSubmit={handleSubmit}
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 360, damping: 28 }}
        className="apple-glass-pill"
        style={{
          height: 58,
          borderRadius: 999,
          padding: "0 10px 0 8px",
          display: "flex",
          alignItems: "center",
          gap: 6,
          position: "relative",
          overflow: "hidden",
          flexShrink: 0,
        }}
      >
        {/* Top Shimmer Activity Beam while working/listening */}
        {(isWorking || micActive || speaking) && (
          <div className="apple-activity-beam" style={{ background: beamColor }} />
        )}

        {/* Drag Handle + NEXORA Brand Lockup */}
        <div
          className="drag-region"
          title="Drag Nexora Command Bar"
          style={{
            display: "flex",
            alignItems: "center",
            gap: 5,
            cursor: "grab",
            flexShrink: 0,
          }}
        >
          <div
            style={{
              width: 12,
              height: 34,
              display: "grid",
              placeItems: "center",
              color: "rgba(255, 255, 255, 0.28)",
            }}
          >
            <GripVertical size={12} />
          </div>

          <div
            style={{
              width: 28,
              height: 28,
              borderRadius: "50%",
              overflow: "hidden",
              border: "1px solid rgba(156, 200, 227, 0.4)",
              boxShadow: "0 0 10px rgba(93, 143, 184, 0.24)",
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

          <span
            className="nx-brand-wordmark"
            style={{
              fontSize: "0.7rem",
              letterSpacing: "0.11em",
              paddingRight: 2,
            }}
          >
            NEXORA
          </span>
        </div>

        {/* Live Availability & Cognitive Status Beacon */}
        <StatusBeacon
          variant="apple"
          state={visualState}
          onClick={handleBeaconClick}
          title={
            isHalted
              ? "Halted — Click to Resume"
              : !wsAuthed
              ? "Offline / Auth Needed — Click to Open Settings"
              : `Status: ${visualState} — Click to toggle chat`
          }
        />

        {/* Chat / Command Input */}
        <input
          ref={inputRef}
          type="text"
          value={inputVal}
          onChange={(e) => setInputVal(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            micPhase === "speaking"
              ? "Hearing you... pause to auto-send"
              : micPhase === "listening"
              ? "Listening... start speaking anytime"
              : micPhase === "processing"
              ? "Transcribing speech..."
              : isWorking
              ? "Nexora is working..."
              : "Talk or chat with Nexora..."
          }
          className="no-drag apple-overlay-input"
          style={{
            flex: 1,
            minWidth: 110,
            background: "transparent",
            border: "none",
            outline: "none",
            color: "#f5f7fa",
            fontSize: "0.89rem",
            fontWeight: 400,
            letterSpacing: "-0.008em",
            padding: "8px 4px",
          }}
        />

        {/* Send or Stop Active Task */}
        {isWorking ? (
          <button
            type="button"
            onClick={cancelActiveTask}
            title="Stop active task"
            className="apple-pill-btn danger no-drag"
            style={{ width: 32, height: 32, padding: 0, borderRadius: "50%" }}
          >
            <Square size={12} fill="currentColor" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!inputVal.trim()}
            title="Send command (Enter)"
            className="apple-send-btn no-drag"
          >
            <ArrowUp size={15} strokeWidth={2.2} />
          </button>
        )}

        {/* Voice Mic Button with auto-VAD ring */}
        <motion.button
          type="button"
          onClick={toggleMic}
          title={
            micPhase === "speaking"
              ? "Recording speech (auto-sends on pause, or click to send now)"
              : micPhase === "listening"
              ? "Listening for speech (click to cancel)"
              : micPhase === "processing"
              ? "Transcribing speech..."
              : "Click to talk (auto-detects speech & silence)"
          }
          className="apple-icon-btn no-drag"
          animate={
            micPhase === "speaking"
              ? {
                  scale: 1 + micLevel * 0.2,
                  boxShadow: `0 0 ${12 + micLevel * 18}px rgba(239, 68, 68, 0.68)`,
                }
              : micPhase === "listening"
              ? {
                  scale: [1, 1.07, 1],
                  boxShadow: "0 0 12px rgba(140, 184, 214, 0.55)",
                }
              : { scale: 1, boxShadow: "none" }
          }
          transition={
            micPhase === "listening"
              ? { duration: 1.1, repeat: Infinity, ease: "easeInOut" }
              : { duration: 0.08 }
          }
          style={{
            background:
              micPhase === "speaking"
                ? "linear-gradient(180deg, #ef4444, #dc2626)"
                : micPhase === "listening"
                ? "linear-gradient(180deg, #749db9, #497598)"
                : micPhase === "processing"
                ? "linear-gradient(180deg, #f59e0b, #d97706)"
                : "rgba(255, 255, 255, 0.055)",
            borderColor: micActive ? "rgba(196, 223, 238, 0.45)" : "rgba(255, 255, 255, 0.09)",
            color: micActive || micPhase === "processing" ? "#ffffff" : "rgba(235, 240, 247, 0.78)",
          }}
        >
          {micPhase === "speaking" ? <MicOff size={15} /> : <Mic size={15} />}
        </motion.button>

        {/* Perceive Screen (Hide Bar -> Screenshot -> Reveal) */}
        <button
          type="button"
          onClick={handlePerceiveClick}
          disabled={perceiveBusy}
          title="Hide bar, capture clean screenshot & detect UI elements"
          className="apple-pill-btn no-drag"
        >
          <ScanEye size={14} color="#9cc8e3" />
          <span>{perceiveBusy ? "Scanning..." : "Perceive"}</span>
        </button>

        <span className="apple-divider" />

        {/* Chat Drawer Toggle */}
        <button
          type="button"
          onClick={() => {
            setLightboxImage(null);
            setDrawerOpen((v) => !v);
          }}
          title="Toggle Chat & Activity Drawer"
          className="apple-icon-btn ghost no-drag"
          style={{
            position: "relative",
            background: drawerOpen ? "rgba(93, 143, 184, 0.22)" : "transparent",
            borderColor: drawerOpen ? "rgba(156, 200, 227, 0.36)" : "transparent",
            color: drawerOpen ? "#c4dfee" : "rgba(235, 240, 247, 0.66)",
          }}
        >
          <MessageSquare size={14} />
          {(proposals.length > 0 || messages.length > 0) && !drawerOpen && (
            <span
              style={{
                position: "absolute",
                top: 4,
                right: 4,
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: proposals.length > 0 ? "#fbbf24" : "#9cc8e3",
                boxShadow: `0 0 6px ${proposals.length > 0 ? "#fbbf24" : "#9cc8e3"}`,
              }}
            />
          )}
        </button>

        {/* Settings Gear Icon -> Opens Full Settings Page */}
        <motion.button
          type="button"
          whileHover={{ rotate: 45 }}
          transition={{ type: "spring", stiffness: 300, damping: 18 }}
          onClick={() => window.nexoraElectron?.openSettings?.("brain")}
          title="Open Full Settings Workspace"
          className="apple-icon-btn ghost no-drag"
        >
          <Settings size={14} />
        </motion.button>

        {/* Collapse Pill into Floating Status Dot */}
        <button
          type="button"
          onClick={() => {
            setDrawerOpen(false);
            setLightboxImage(null);
            setManualDotMode(true);
            setDotMode(true);
          }}
          title="Minimize bar to compact status dot"
          className="apple-icon-btn ghost no-drag"
        >
          <Minimize2 size={13} />
        </button>

        {/* Quick Tuck / Hide Bar (Alt+Space to summon) */}
        <button
          type="button"
          onClick={() => window.nexoraElectron?.hideOverlay?.()}
          title="Hide Overlay (Alt+Space to summon)"
          className="apple-icon-btn ghost no-drag"
        >
          <EyeOff size={13} />
        </button>
      </motion.form>
    </div>
  );
}
