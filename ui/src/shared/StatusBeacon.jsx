import React from "react";
import { motion } from "framer-motion";
import nexoraLogo from "../assets/nexora_logo.png";

export const STATE_CONFIG = {
  idle: {
    label: "Ready",
    color: "#10b981",
    bg: "rgba(16, 185, 129, 0.14)",
    border: "rgba(16, 185, 129, 0.36)",
    mode: "breathe",
  },
  observing: {
    label: "Observing",
    color: "#38bdf8",
    bg: "rgba(56, 189, 248, 0.16)",
    border: "rgba(56, 189, 248, 0.45)",
    mode: "sonar",
  },
  listening: {
    label: "Listening",
    color: "#06b6d4",
    bg: "rgba(6, 182, 212, 0.18)",
    border: "rgba(6, 182, 212, 0.5)",
    mode: "sonarFast",
  },
  thinking: {
    label: "Thinking",
    color: "#f59e0b",
    bg: "rgba(245, 158, 11, 0.16)",
    border: "rgba(245, 158, 11, 0.45)",
    mode: "orbit",
  },
  acting: {
    label: "Executing",
    color: "#fb923c",
    bg: "rgba(251, 146, 60, 0.18)",
    border: "rgba(251, 146, 60, 0.52)",
    mode: "orbitFast",
  },
  verifying: {
    label: "Verifying",
    color: "#2dd4bf",
    bg: "rgba(45, 212, 191, 0.16)",
    border: "rgba(45, 212, 191, 0.45)",
    mode: "orbit",
  },
  speaking: {
    label: "Speaking",
    color: "#a78bfa",
    bg: "rgba(167, 139, 250, 0.17)",
    border: "rgba(167, 139, 250, 0.46)",
    mode: "sonar",
  },
  blocked: {
    label: "Blocked",
    color: "#ef4444",
    bg: "rgba(239, 68, 68, 0.19)",
    border: "rgba(239, 68, 68, 0.52)",
    mode: "alert",
  },
  guardrail: {
    label: "Guardrail",
    color: "#f43f5e",
    bg: "rgba(244, 63, 94, 0.19)",
    border: "rgba(244, 63, 94, 0.52)",
    mode: "alert",
  },
  paused: {
    label: "Guardrail",
    color: "#f43f5e",
    bg: "rgba(244, 63, 94, 0.18)",
    border: "rgba(244, 63, 94, 0.5)",
    mode: "alert",
  },
  interrupted: {
    label: "Halted",
    color: "#ef4444",
    bg: "rgba(239, 68, 68, 0.17)",
    border: "rgba(239, 68, 68, 0.46)",
    mode: "alert",
  },
  halted: {
    label: "Halted",
    color: "#ef4444",
    bg: "rgba(239, 68, 68, 0.17)",
    border: "rgba(239, 68, 68, 0.46)",
    mode: "alert",
  },
  error: {
    label: "Error",
    color: "#ef4444",
    bg: "rgba(239, 68, 68, 0.17)",
    border: "rgba(239, 68, 68, 0.46)",
    mode: "alert",
  },
  offline: {
    label: "Offline",
    color: "#ef4444",
    bg: "rgba(239, 68, 68, 0.14)",
    border: "rgba(239, 68, 68, 0.36)",
    mode: "alert",
  },
  connecting: {
    label: "Linking",
    color: "#f59e0b",
    bg: "rgba(245, 158, 11, 0.14)",
    border: "rgba(245, 158, 11, 0.36)",
    mode: "orbit",
  },
};

export function resolveVisualState({
  connected,
  wsAuthed,
  healthReachable = false,
  agentState,
  micActive,
  micPhase,
  speaking,
  perceiveBusy,
  hasGuardrail = false,
}) {
  if (!connected && !wsAuthed) {
    if (agentState === "error") return "error";
    if (agentState === "connecting" || healthReachable) return "connecting";
    return "offline";
  }
  if (hasGuardrail) return "guardrail";
  if (micActive || micPhase === "speaking" || micPhase === "listening") return "listening";
  if (micPhase === "processing") return "thinking";
  if (perceiveBusy) return "observing";
  if (speaking) return "speaking";
  const s = (agentState || "idle").toLowerCase();
  if (STATE_CONFIG[s]) return s;
  return "idle";
}

function AnimatedOrbCore({ cfg, size = 14, coreSize = 8 }) {
  const isSonar = cfg.mode === "sonar" || cfg.mode === "sonarFast";
  const isOrbit = cfg.mode === "orbit" || cfg.mode === "orbitFast";

  return (
    <span
      style={{
        position: "relative",
        width: size,
        height: size,
        display: "grid",
        placeItems: "center",
        flexShrink: 0,
      }}
    >
      {isSonar && (
        <>
          <motion.span
            style={{
              position: "absolute",
              inset: -2,
              borderRadius: "50%",
              border: `1.5px solid ${cfg.color}`,
            }}
            animate={{ scale: [0.8, 1.75], opacity: [0.9, 0] }}
            transition={{
              duration: cfg.mode === "sonarFast" ? 0.85 : 1.15,
              repeat: Infinity,
              ease: "easeOut",
            }}
          />
          <motion.span
            style={{
              position: "absolute",
              inset: -2,
              borderRadius: "50%",
              border: `1px solid ${cfg.color}`,
            }}
            animate={{ scale: [0.85, 1.95], opacity: [0.55, 0] }}
            transition={{
              duration: cfg.mode === "sonarFast" ? 0.85 : 1.15,
              delay: 0.32,
              repeat: Infinity,
              ease: "easeOut",
            }}
          />
        </>
      )}

      {isOrbit && (
        <>
          <motion.span
            style={{
              position: "absolute",
              inset: -2,
              borderRadius: "50%",
              border: `2px solid transparent`,
              borderTopColor: cfg.color,
              borderRightColor: `${cfg.color}99`,
            }}
            animate={{ rotate: 360 }}
            transition={{
              duration: cfg.mode === "orbitFast" ? 0.62 : 1.05,
              repeat: Infinity,
              ease: "linear",
            }}
          />
          {cfg.mode === "orbitFast" && (
            <motion.span
              style={{
                position: "absolute",
                inset: -5,
                borderRadius: "50%",
                border: `1.5px solid transparent`,
                borderBottomColor: `${cfg.color}aa`,
                borderLeftColor: `${cfg.color}44`,
              }}
              animate={{ rotate: -360 }}
              transition={{ duration: 1.05, repeat: Infinity, ease: "linear" }}
            />
          )}
        </>
      )}

      {cfg.mode === "alert" && (
        <motion.span
          style={{
            position: "absolute",
            inset: -3,
            borderRadius: "50%",
            border: `1.5px solid ${cfg.color}`,
          }}
          animate={{ scale: [0.95, 1.45, 0.95], opacity: [0.85, 0.15, 0.85] }}
          transition={{ duration: 0.9, repeat: Infinity, ease: "easeInOut" }}
        />
      )}

      <motion.span
        style={{
          width: coreSize,
          height: coreSize,
          borderRadius: "50%",
          backgroundColor: cfg.color,
          boxShadow: `0 0 ${Math.max(10, coreSize * 1.4)}px ${cfg.color}`,
        }}
        animate={
          cfg.mode === "breathe"
            ? { scale: [1, 0.86, 1], opacity: [1, 0.68, 1] }
            : cfg.mode === "alert"
            ? { scale: [1, 1.16, 0.9, 1], opacity: [1, 0.45, 1] }
            : { scale: [1, 1.12, 1] }
        }
        transition={{
          duration: cfg.mode === "breathe" ? 2.5 : 0.9,
          repeat: Infinity,
          ease: "easeInOut",
        }}
      />
    </span>
  );
}

export function CompactStatusDot({ state = "idle", micLevel = 0, onClick, title }) {
  const cfg = STATE_CONFIG[state] || STATE_CONFIG.idle;
  const audioBoost = state === "listening" ? 1 + Math.min(0.24, micLevel * 0.24) : 1;
  const isSonar = cfg.mode === "sonar" || cfg.mode === "sonarFast";
  const isOrbit = cfg.mode === "orbit" || cfg.mode === "orbitFast";
  const isAlert = cfg.mode === "alert";

  return (
    <div
      className="drag-region"
      style={{
        width: 78,
        height: 78,
        display: "grid",
        placeItems: "center",
      }}
    >
      <motion.button
        type="button"
        className="no-drag"
        onClick={onClick}
        title={title || `NEXORA · ${cfg.label} (Click to expand)`}
        aria-label={`NEXORA status: ${cfg.label}`}
        whileHover={{ scale: 1.07 }}
        whileTap={{ scale: 0.94 }}
        animate={{ scale: audioBoost }}
        transition={{ duration: 0.14 }}
        style={{
          position: "relative",
          width: 48,
          height: 48,
          borderRadius: "50%",
          border: "1px solid rgba(156, 200, 227, 0.44)",
          background:
            "linear-gradient(180deg, rgba(34, 37, 44, 0.86) 0%, rgba(16, 18, 22, 0.92) 100%)",
          boxShadow:
            "0 8px 20px rgba(0, 0, 0, 0.48), 0 0 14px rgba(93, 143, 184, 0.3), inset 0 1px 0 rgba(214, 234, 248, 0.28)",
          display: "grid",
          placeItems: "center",
          cursor: "pointer",
          padding: 0,
        }}
      >
        {isSonar && (
          <motion.span
            style={{
              position: "absolute",
              inset: -4,
              borderRadius: "50%",
              border: `1.5px solid ${cfg.color}`,
              pointerEvents: "none",
            }}
            animate={{ scale: [0.92, 1.32], opacity: [0.85, 0] }}
            transition={{
              duration: cfg.mode === "sonarFast" ? 0.85 : 1.15,
              repeat: Infinity,
              ease: "easeOut",
            }}
          />
        )}

        {isOrbit && (
          <motion.span
            style={{
              position: "absolute",
              inset: -3,
              borderRadius: "50%",
              border: "2px solid transparent",
              borderTopColor: cfg.color,
              borderRightColor: "rgba(156, 200, 227, 0.65)",
              pointerEvents: "none",
            }}
            animate={{ rotate: 360 }}
            transition={{
              duration: cfg.mode === "orbitFast" ? 0.65 : 1.05,
              repeat: Infinity,
              ease: "linear",
            }}
          />
        )}

        {isAlert && (
          <motion.span
            style={{
              position: "absolute",
              inset: -3,
              borderRadius: "50%",
              border: `1.5px solid ${cfg.color}`,
              pointerEvents: "none",
            }}
            animate={{ scale: [0.96, 1.18, 0.96], opacity: [0.9, 0.2, 0.9] }}
            transition={{ duration: 0.9, repeat: Infinity, ease: "easeInOut" }}
          />
        )}

        <span
          style={{
            width: 36,
            height: 36,
            borderRadius: "50%",
            overflow: "hidden",
            display: "grid",
            placeItems: "center",
            border: "1px solid rgba(156, 200, 227, 0.22)",
          }}
        >
          <img
            src={nexoraLogo}
            alt="NEXORA"
            style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
          />
        </span>

        {/* Live state indicator dot anchored on rim */}
        <motion.span
          style={{
            position: "absolute",
            right: -1,
            bottom: -1,
            width: 11,
            height: 11,
            borderRadius: "50%",
            backgroundColor: cfg.color,
            border: "2px solid #14171c",
            boxShadow: `0 0 8px ${cfg.color}`,
          }}
          animate={
            cfg.mode === "breathe"
              ? { scale: [1, 0.88, 1], opacity: [1, 0.72, 1] }
              : { scale: [1, 1.15, 1] }
          }
          transition={{
            duration: cfg.mode === "breathe" ? 2.4 : 0.9,
            repeat: Infinity,
            ease: "easeInOut",
          }}
        />
      </motion.button>
    </div>
  );
}

export default function StatusBeacon({
  state = "idle",
  showLabel = true,
  onClick,
  title,
  variant = "default",
}) {
  const cfg = STATE_CONFIG[state] || STATE_CONFIG.idle;
  const isApple = variant === "apple";

  return (
    <button
      type="button"
      onClick={onClick}
      title={title || `Nexora status: ${cfg.label}`}
      className="no-drag"
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: isApple ? 6 : 7,
        padding: showLabel
          ? isApple
            ? "4px 8px 4px 6px"
            : "4px 10px 4px 8px"
          : "5px",
        borderRadius: 999,
        background: isApple ? "rgba(255, 255, 255, 0.055)" : cfg.bg,
        border: `1px solid ${isApple ? "rgba(255, 255, 255, 0.09)" : cfg.border}`,
        color: isApple ? "rgba(241, 245, 249, 0.9)" : "#f1f5f9",
        fontSize: isApple ? "0.71rem" : "0.73rem",
        fontWeight: isApple ? 500 : 600,
        letterSpacing: isApple ? "-0.005em" : "0.01em",
        cursor: onClick ? "pointer" : "default",
        flexShrink: 0,
        transition: "background 0.22s ease, border-color 0.22s ease",
      }}
    >
      <AnimatedOrbCore
        cfg={cfg}
        size={isApple ? 11 : 14}
        coreSize={isApple ? 6.5 : 8}
      />
      {showLabel && <span>{cfg.label}</span>}
    </button>
  );
}
