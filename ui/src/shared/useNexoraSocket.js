import { useCallback, useEffect, useRef, useState } from "react";

const TOKEN_STORAGE_KEY = "nexora_session_token";
const URL_STORAGE_KEY = "nexora_server_url";
const AUTO_HIDE_KEY = "nexora_auto_hide_observe";
const AUTO_SPEAK_KEY = "nexora_auto_speak";

function float32ToBase64(float32Arr) {
  const bytes = new Uint8Array(float32Arr.buffer, float32Arr.byteOffset, float32Arr.byteLength);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function downsampleTo16k(float32Arr, inputSampleRate) {
  if (!float32Arr || float32Arr.length === 0) return new Float32Array(0);
  const targetRate = 16000;
  if (!inputSampleRate || Math.abs(inputSampleRate - targetRate) < 100) {
    return float32Arr;
  }
  const ratio = inputSampleRate / targetRate;
  const newLength = Math.max(1, Math.round(float32Arr.length / ratio));
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.min(float32Arr.length, Math.round((offsetResult + 1) * ratio));
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
      accum += float32Arr[i];
      count++;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

export function useNexoraSocket({ subscribeUiEvents = true, disableAutoTts = false, onActivity } = {}) {
  const [serverUrl, setServerUrl] = useState(
    () => localStorage.getItem(URL_STORAGE_KEY) || "http://127.0.0.1:8765"
  );
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_STORAGE_KEY) || "");
  const [autoHideOnObserve, setAutoHideOnObserveState] = useState(() => {
    const saved = localStorage.getItem(AUTO_HIDE_KEY);
    return saved === null ? true : saved === "true";
  });
  const [autoSpeak, setAutoSpeakState] = useState(
    () => localStorage.getItem(AUTO_SPEAK_KEY) === "true"
  );

  const [wsAuthed, setWsAuthed] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [latencyMs, setLatencyMs] = useState(null);
  const [agentState, setAgentState] = useState("connecting");
  const [activeCommand, setActiveCommand] = useState(null);
  const [health, setHealth] = useState(null);
  const [config, setConfig] = useState(null);

  const [messages, setMessages] = useState([]);
  const [liveTrace, setLiveTrace] = useState([]);
  const [proposals, setProposals] = useState([]);
  const [guardrailAlerts, setGuardrailAlerts] = useState([]);
  const [lastPerception, setLastPerception] = useState(null);
  const [perceiveBusy, setPerceiveBusy] = useState(false);

  const [micActive, setMicActive] = useState(false);
  const [micPhase, setMicPhase] = useState("idle"); // idle | listening | speaking | processing
  const [micLevel, setMicLevel] = useState(0);
  const [speaking, setSpeaking] = useState(false);

  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const reconnectDelayRef = useRef(1200);
  const pingTimerRef = useRef(null);
  const pingSentAtRef = useRef(0);
  const userDisconnectedRef = useRef(false);
  const autoSpeakRef = useRef(autoSpeak);
  const autoHideRef = useRef(autoHideOnObserve);
  const disableAutoTtsRef = useRef(disableAutoTts);
  const subscribeUiEventsRef = useRef(subscribeUiEvents);
  const onActivityRef = useRef(onActivity);
  const tokenRef = useRef(token);
  const serverUrlRef = useRef(serverUrl);
  const currentAudioRef = useRef(null);
  const activeTraceRef = useRef([]);
  const recentBlockedTaskRef = useRef(new Set());
  const wsAuthFailedRef = useRef(false);
  const envRetriedRef = useRef(false);
  const connectWSRef = useRef(null);

  // Mic + auto-VAD refs
  const micActiveRef = useRef(false);
  const micPhaseRef = useRef("idle");
  const micStreamRef = useRef(null);
  const audioCtxRef = useRef(null);
  const micProcessorRef = useRef(null);
  const micGainRef = useRef(null);
  const micPreRollRef = useRef([]);
  const micChunksRef = useRef([]);
  const micSampleRateRef = useRef(16000);
  const micWatchdogRef = useRef(null);
  const micNoiseFloorRef = useRef(0.008);
  const micSpeechFramesRef = useRef(0);
  const micSpeechDetectedRef = useRef(false);
  const micSpeechStartAtRef = useRef(0);
  const micLastVoiceAtRef = useRef(0);
  const micListenStartAtRef = useRef(0);
  const micFinalizingRef = useRef(false);

  autoSpeakRef.current = autoSpeak;
  autoHideRef.current = autoHideOnObserve;
  disableAutoTtsRef.current = disableAutoTts;
  subscribeUiEventsRef.current = subscribeUiEvents;
  onActivityRef.current = onActivity;
  tokenRef.current = token;
  serverUrlRef.current = serverUrl;

  const pushMessage = useCallback((entry) => {
    setMessages((prev) => {
      const next = [
        ...prev,
        {
          id: entry.id || `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          timestamp: entry.timestamp || Date.now(),
          ...entry,
        },
      ];
      return next.length > 80 ? next.slice(-80) : next;
    });
    if (onActivityRef.current) onActivityRef.current(entry);
  }, []);

  const apiFetch = useCallback(async (path, options = {}) => {
    const activeToken = tokenRef.current;
    const baseUrl = serverUrlRef.current.replace(/\/+$/, "");
    if (!activeToken) return null;
    const headers = {
      ...(options.headers || {}),
      Authorization: `Bearer ${activeToken}`,
      "Content-Type": "application/json",
    };
    try {
      const resp = await fetch(`${baseUrl}${path}`, { ...options, headers });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        return { __error: true, status: resp.status, detail: data.detail || "Request failed" };
      }
      return data;
    } catch (err) {
      return { __error: true, status: 0, detail: String(err) };
    }
  }, []);

  const pollHealth = useCallback(async () => {
    const baseUrl = serverUrlRef.current.replace(/\/+$/, "");
    try {
      const resp = await fetch(`${baseUrl}/health`);
      if (!resp.ok) throw new Error("offline");
      const h = await resp.json();
      setHealth(h);
      setActiveCommand(h.active_command || null);
      if (h.state && !wsAuthFailedRef.current) setAgentState(h.state);

      // Self-heal WebSocket if backend just came online after a disconnect
      const ws = wsRef.current;
      if (
        !userDisconnectedRef.current &&
        !wsAuthFailedRef.current &&
        tokenRef.current &&
        (!ws || ws.readyState === WebSocket.CLOSED) &&
        connectWSRef.current
      ) {
        connectWSRef.current(false);
      }
      return h;
    } catch {
      setHealth(null);
      setAgentState("offline");
      return null;
    }
  }, []);

  const loadConfig = useCallback(async () => {
    const cfg = await apiFetch("/config");
    if (cfg && !cfg.__error) setConfig(cfg);
    return cfg;
  }, [apiFetch]);

  const wsSend = useCallback((payload) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify(payload));
    return true;
  }, []);

  const playWavB64 = useCallback((b64, fallbackText = "") => {
    try {
      if (currentAudioRef.current) {
        currentAudioRef.current.pause();
        currentAudioRef.current = null;
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
      if (!b64) {
        if (fallbackText && typeof window !== "undefined" && "speechSynthesis" in window) {
          const utter = new SpeechSynthesisUtterance(fallbackText);
          setSpeaking(true);
          utter.onend = () => setSpeaking(false);
          utter.onerror = () => setSpeaking(false);
          window.speechSynthesis.speak(utter);
        }
        return;
      }
      const audio = new Audio(`data:audio/wav;base64,${b64}`);
      currentAudioRef.current = audio;
      setSpeaking(true);
      audio.onended = () => {
        if (currentAudioRef.current === audio) currentAudioRef.current = null;
        setSpeaking(false);
      };
      audio.onerror = () => {
        if (currentAudioRef.current === audio) currentAudioRef.current = null;
        setSpeaking(false);
      };
      audio.play().catch(() => setSpeaking(false));
    } catch {
      setSpeaking(false);
    }
  }, []);

  const connectWS = useCallback((manual = false) => {
    const activeToken = tokenRef.current;
    const baseUrl = serverUrlRef.current.replace(/\/+$/, "");
    if (!activeToken) {
      setWsConnected(false);
      setWsAuthed(false);
      return;
    }

    const existing = wsRef.current;
    if (existing && (existing.readyState === WebSocket.OPEN || existing.readyState === WebSocket.CONNECTING)) {
      if (!manual) return;
    }
    if (existing) {
      existing.onopen = null;
      existing.onmessage = null;
      existing.onerror = null;
      existing.onclose = null;
      try { existing.close(); } catch {}
      wsRef.current = null;
    }

    userDisconnectedRef.current = false;
    wsAuthFailedRef.current = false;
    clearTimeout(reconnectTimerRef.current);

    const wsUrl = baseUrl.replace(/^http/i, "ws") + `/ws/agent?token=${encodeURIComponent(activeToken)}`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    setWsAuthed(false);

    ws.onopen = () => {
      if (wsRef.current !== ws) return;
      setWsConnected(true);
      ws.send(JSON.stringify({ type: "auth", token: activeToken }));
    };

    ws.onmessage = (evt) => {
      if (wsRef.current !== ws) return;
      let msg;
      try {
        msg = JSON.parse(evt.data);
      } catch {
        return;
      }

      if (msg.type === "welcome") {
        setWsAuthed(true);
        wsAuthFailedRef.current = false;
        reconnectDelayRef.current = 1200;
        if (msg.state) setAgentState(msg.state);
        if (subscribeUiEventsRef.current) {
          ws.send(JSON.stringify({ type: "subscribe_telemetry", logs: false, ui_events: true }));
        }
        clearInterval(pingTimerRef.current);
        pingTimerRef.current = setInterval(() => {
          if (wsRef.current === ws && ws.readyState === WebSocket.OPEN) {
            pingSentAtRef.current = performance.now();
            ws.send(JSON.stringify({ type: "ping" }));
          }
        }, 12000);
        loadConfig();
        pollHealth();
      } else if (msg.type === "pong") {
        if (pingSentAtRef.current) {
          setLatencyMs(Math.round(performance.now() - pingSentAtRef.current));
        }
      } else if (msg.type === "state") {
        const s = (msg.state || "idle").toLowerCase();
        setAgentState(s);
        if (subscribeUiEvents && window.nexoraElectron && ["idle", "paused", "error", "complete", "interrupted"].includes(s)) {
          window.nexoraElectron.setObserveHidden(false);
        }
      } else if (msg.type === "observe_start") {
        if (subscribeUiEvents && window.nexoraElectron && autoHideRef.current) {
          window.nexoraElectron.setObserveHidden(true);
        }
      } else if (msg.type === "observe_end") {
        if (subscribeUiEvents && window.nexoraElectron) {
          window.nexoraElectron.setObserveHidden(false);
        }
      } else if (msg.type === "task_started") {
        setActiveCommand(msg.command || null);
        activeTraceRef.current = [];
        setLiveTrace([]);
      } else if (msg.type === "thought_ready") {
        const traceEntry = {
          kind: "thought",
          title: `${msg.action || "think"}`,
          text: msg.thought || "",
          iteration: msg.iteration,
          risk_level: msg.risk_level,
        };
        activeTraceRef.current = [...activeTraceRef.current.slice(-24), traceEntry];
        setLiveTrace(activeTraceRef.current);
      } else if (msg.type === "step_complete") {
        const traceEntry = {
          kind: "step",
          title: `Step ${msg.iteration || 1}: ${msg.action || "act"}`,
          text: msg.details || "",
          ok: Boolean(msg.success),
          verified: Boolean(msg.verified),
        };
        activeTraceRef.current = [...activeTraceRef.current.slice(-24), traceEntry];
        setLiveTrace(activeTraceRef.current);
      } else if (msg.type === "guardrail_blocked") {
        const taskKey = msg.task_id || `${msg.command || ""}_${Date.now()}`;
        recentBlockedTaskRef.current.add(taskKey);
        const reason = msg.guardrail_reason || msg.reason || "Blocked by safety guardrail.";
        const alertItem = {
          id: `guard_${taskKey}`,
          actionType: msg.action_type || "command",
          command: msg.command || "",
          reason,
          riskLevel: msg.risk_level || "blocked",
          timestamp: Date.now(),
        };
        setGuardrailAlerts((prev) => [...prev.filter((a) => a.id !== alertItem.id).slice(-4), alertItem]);
        pushMessage({
          role: "guardrail",
          kind: "guardrail_blocked",
          title: "Guardrail Blocked",
          text: reason,
          command: msg.command || "",
          ok: false,
        });
      } else if (msg.type === "task_finished") {
        setActiveCommand(null);
        if (subscribeUiEvents && window.nexoraElectron) {
          window.nexoraElectron.setObserveHidden(false);
        }
        const ok = ["complete", "paused_before_submit"].includes(msg.status);
        const isBlocked = msg.status === "blocked";
        const summary = msg.message || msg.final_message || msg.error || msg.reason || msg.status;
        const stepsSnapshot = activeTraceRef.current.slice();
        activeTraceRef.current = [];
        setLiveTrace([]);

        const wasAlreadyAlerted = isBlocked && msg.task_id && recentBlockedTaskRef.current.has(msg.task_id);
        if (isBlocked && !wasAlreadyAlerted) {
          const reason = msg.guardrail_reason || summary || "Blocked by safety guardrail.";
          const alertItem = {
            id: `guard_${msg.task_id || Date.now()}`,
            actionType: "command",
            command: msg.command || "",
            reason,
            riskLevel: "blocked",
            timestamp: Date.now(),
          };
          setGuardrailAlerts((prev) => [...prev.slice(-4), alertItem]);
        }

        if (!wasAlreadyAlerted) {
          pushMessage({
            role: isBlocked ? "guardrail" : "assistant",
            kind: isBlocked ? "guardrail_blocked" : "task_finished",
            title: isBlocked
              ? "Guardrail Blocked"
              : msg.status === "paused_before_submit"
              ? "Ready to Submit"
              : ok
              ? "Done"
              : String(msg.status || "Finished").toUpperCase(),
            text: summary,
            steps: stepsSnapshot,
            ok,
            duration_ms: msg.duration_ms,
            source: msg.source,
          });
        }

        if (
          !disableAutoTtsRef.current &&
          !msg.tts_dispatched &&
          summary &&
          (autoSpeakRef.current || msg.source === "voice" || msg.speak_result)
        ) {
          wsSend({ type: "voice_speak", text: String(summary), play_local: false, return_audio: true });
        }
      } else if (msg.type === "ask_user") {
        pushMessage({
          role: "assistant",
          kind: "ask_user",
          title: "Question",
          text: msg.question || msg.thought || "",
          ok: true,
        });
      } else if (msg.type === "perceive_result") {
        setLastPerception(msg);
      } else if (msg.type === "voice_transcript") {
        const txt = msg.cleaned_text || msg.text;
        if (micPhaseRef.current === "processing") {
          micPhaseRef.current = "idle";
          setMicPhase("idle");
        }
        if (txt) {
          pushMessage({ role: "user", kind: "voice", title: "Voice", text: txt });
        }
      } else if (msg.type === "voice_audio_ack") {
        if (micPhaseRef.current === "processing") {
          micPhaseRef.current = "idle";
          setMicPhase("idle");
        }
        if (!msg.dispatched && !(msg.cleaned_text || msg.text)) {
          pushMessage({
            role: "assistant",
            kind: "notice",
            title: "Voice",
            text: "No clear speech detected. Click the mic and speak clearly.",
            ok: false,
          });
        }
      } else if (msg.type === "voice_tts_audio") {
        if (!disableAutoTtsRef.current) {
          playWavB64(msg.audio_wav_b64 || msg.audio_base64 || "", msg.text || "");
        }
      } else if (msg.type === "confirm_required") {
        const reqId = msg.request_id || `conf_${Date.now()}`;
        setProposals((prev) =>
          prev.some((p) => p.id === reqId)
            ? prev
            : [
                ...prev,
                {
                  id: reqId,
                  category: "confirm",
                  title: msg.action_type === "submit" ? "Guardrail: Form Submit Approval" : "Guardrail Confirmation",
                  data: msg,
                },
              ]
        );
      } else if (msg.type === "confirm_resolved") {
        if (msg.request_id) {
          setProposals((prev) => prev.filter((p) => p.id !== msg.request_id));
        }
      } else if (msg.type === "memory_proposal") {
        setProposals((prev) =>
          prev.some((p) => p.id === msg.proposal_id)
            ? prev
            : [...prev, { id: msg.proposal_id, category: "memory", title: `Save Memory: ${msg.key}`, data: msg }]
        );
      } else if (msg.type === "memory_proposal_resolved") {
        if (msg.proposal_id) {
          setProposals((prev) => prev.filter((p) => p.id !== msg.proposal_id));
        }
      } else if (msg.type === "skill_proposal") {
        setProposals((prev) =>
          prev.some((p) => p.id === msg.proposal_id)
            ? prev
            : [...prev, { id: msg.proposal_id, category: "skill", title: `Learn Skill: ${msg.skill_name}`, data: msg }]
        );
      } else if (msg.type === "interrupt") {
        if (subscribeUiEvents && window.nexoraElectron) {
          window.nexoraElectron.setObserveHidden(false);
        }
        pushMessage({
          role: "system_step",
          kind: "interrupt",
          title: `Interrupted (${msg.source})`,
          text: msg.message || "Execution halted.",
          ok: false,
        });
      }
      pollHealth();
    };

    ws.onclose = async (evt) => {
      if (wsRef.current !== ws) return;
      wsRef.current = null;
      setWsConnected(false);
      setWsAuthed(false);
      clearInterval(pingTimerRef.current);
      if (evt.code === 4001) {
        wsAuthFailedRef.current = true;
        // If Electron has a newer token in .env (e.g. token rotated), refresh once automatically
        if (!envRetriedRef.current && window.nexoraElectron?.getBootstrapConfig) {
          envRetriedRef.current = true;
          try {
            const boot = await window.nexoraElectron.getBootstrapConfig();
            if (boot?.sessionToken && boot.sessionToken !== tokenRef.current) {
              localStorage.setItem(TOKEN_STORAGE_KEY, boot.sessionToken);
              setToken(boot.sessionToken);
              tokenRef.current = boot.sessionToken;
              wsAuthFailedRef.current = false;
              connectWSRef.current?.(true);
              return;
            }
          } catch {}
        }
        setAgentState("error");
        return;
      }
      if (!userDisconnectedRef.current && tokenRef.current) {
        reconnectTimerRef.current = setTimeout(() => connectWSRef.current?.(false), reconnectDelayRef.current);
        reconnectDelayRef.current = Math.min(reconnectDelayRef.current * 1.5, 10000);
      }
    };
  }, [loadConfig, playWavB64, pollHealth, pushMessage, wsSend]);

  connectWSRef.current = connectWS;

  // Bootstrap from Electron .env + localStorage + cross-window sync
  useEffect(() => {
    let mounted = true;
    (async () => {
      if (window.nexoraElectron?.getBootstrapConfig) {
        const boot = await window.nexoraElectron.getBootstrapConfig();
        if (!mounted) return;
        const storedToken = localStorage.getItem(TOKEN_STORAGE_KEY);
        const storedUrl = localStorage.getItem(URL_STORAGE_KEY);
        if (!storedToken && boot.sessionToken) {
          localStorage.setItem(TOKEN_STORAGE_KEY, boot.sessionToken);
          setToken(boot.sessionToken);
          tokenRef.current = boot.sessionToken;
        }
        if (!storedUrl && boot.serverUrl) {
          localStorage.setItem(URL_STORAGE_KEY, boot.serverUrl);
          setServerUrl(boot.serverUrl);
          serverUrlRef.current = boot.serverUrl;
        }
        window.nexoraElectron.setAutoHideOnObserve?.(autoHideRef.current);
      }
      await pollHealth();
      if (mounted && tokenRef.current) {
        connectWS(false);
      }
    })();

    const pollTimer = setInterval(pollHealth, 4500);
    const offSync = window.nexoraElectron?.onSync?.(({ channel, payload }) => {
      if (channel === "auth-updated") {
        if (payload.token !== undefined) {
          localStorage.setItem(TOKEN_STORAGE_KEY, payload.token);
          setToken(payload.token);
          tokenRef.current = payload.token;
          wsAuthFailedRef.current = false;
        }
        if (payload.serverUrl !== undefined) {
          localStorage.setItem(URL_STORAGE_KEY, payload.serverUrl);
          setServerUrl(payload.serverUrl);
          serverUrlRef.current = payload.serverUrl;
        }
        connectWS(true);
      } else if (channel === "auto-hide-updated") {
        localStorage.setItem(AUTO_HIDE_KEY, String(payload.enabled));
        setAutoHideOnObserveState(Boolean(payload.enabled));
      } else if (channel === "auto-speak-updated") {
        localStorage.setItem(AUTO_SPEAK_KEY, String(payload.enabled));
        setAutoSpeakState(Boolean(payload.enabled));
      } else if (channel === "config-updated") {
        loadConfig();
        pollHealth();
      }
    });

    return () => {
      mounted = false;
      clearInterval(pollTimer);
      clearTimeout(reconnectTimerRef.current);
      clearInterval(pingTimerRef.current);
      if (offSync) offSync();
      const activeWs = wsRef.current;
      if (activeWs) {
        activeWs.onopen = null;
        activeWs.onmessage = null;
        activeWs.onerror = null;
        activeWs.onclose = null;
        activeWs.close();
        wsRef.current = null;
      }
    };
  }, [connectWS, loadConfig, pollHealth]);

  const updateConnectionSettings = useCallback((nextUrl, nextToken) => {
    const cleanUrl = (nextUrl || "http://127.0.0.1:8765").trim().replace(/\/+$/, "");
    const cleanTok = (nextToken || "").trim();
    localStorage.setItem(URL_STORAGE_KEY, cleanUrl);
    localStorage.setItem(TOKEN_STORAGE_KEY, cleanTok);
    setServerUrl(cleanUrl);
    setToken(cleanTok);
    serverUrlRef.current = cleanUrl;
    tokenRef.current = cleanTok;
    window.nexoraElectron?.broadcastSync?.("auth-updated", { serverUrl: cleanUrl, token: cleanTok });
    connectWS(true);
  }, [connectWS]);

  const setAutoHideOnObserve = useCallback((enabled) => {
    const val = Boolean(enabled);
    localStorage.setItem(AUTO_HIDE_KEY, String(val));
    setAutoHideOnObserveState(val);
    window.nexoraElectron?.setAutoHideOnObserve?.(val);
    window.nexoraElectron?.broadcastSync?.("auto-hide-updated", { enabled: val });
  }, []);

  const setAutoSpeak = useCallback((enabled) => {
    const val = Boolean(enabled);
    localStorage.setItem(AUTO_SPEAK_KEY, String(val));
    setAutoSpeakState(val);
    window.nexoraElectron?.broadcastSync?.("auto-speak-updated", { enabled: val });
  }, []);

  const sendCommand = useCallback(async (rawText) => {
    const cmd = (rawText || "").trim();
    if (!cmd) return false;
    pushMessage({ role: "user", kind: "command", title: "You", text: cmd });

    if (wsAuthed && wsSend({ type: "command", command: cmd, payload: { speak_result: autoSpeakRef.current }, request_id: `ov_${Date.now()}` })) {
      return true;
    }

    const res = await apiFetch("/tasks/execute", {
      method: "POST",
      body: JSON.stringify({ command: cmd, payload: { speak_result: autoSpeakRef.current }, async_mode: false }),
    });
    if (res && !res.__error) {
      const r = res.result || {};
      const isBlocked = r.status === "blocked";
      const summary = r.message || r.final_message || r.error || JSON.stringify(r);
      if (isBlocked) {
        setGuardrailAlerts((prev) => [
          ...prev.slice(-4),
          {
            id: `guard_${r.task_id || Date.now()}`,
            actionType: "command",
            command: cmd,
            reason: r.guardrail_reason || summary,
            riskLevel: "blocked",
            timestamp: Date.now(),
          },
        ]);
      }
      pushMessage({
        role: isBlocked ? "guardrail" : "assistant",
        kind: isBlocked ? "guardrail_blocked" : "task_finished",
        title: isBlocked ? "Guardrail Blocked" : String(r.status || "Done").toUpperCase(),
        text: summary,
        ok: Boolean(res.success),
      });
      if (!disableAutoTtsRef.current && autoSpeakRef.current && !r.tts_dispatched && summary) {
        const ttsRes = await apiFetch("/voice/speak", {
          method: "POST",
          body: JSON.stringify({ text: String(summary), play_local: false, return_audio: true }),
        });
        if (ttsRes?.audio_wav_b64) {
          playWavB64(ttsRes.audio_wav_b64, String(summary));
        }
      }
      return true;
    }
    pushMessage({
      role: "assistant",
      kind: "error",
      title: "Connection Error",
      text: res?.detail || "Unable to reach NEXORA daemon.",
      ok: false,
    });
    return false;
  }, [apiFetch, pushMessage, wsAuthed, wsSend]);

  const perceiveScreen = useCallback(async () => {
    if (perceiveBusy) return null;
    setPerceiveBusy(true);
    try {
      if (window.nexoraElectron?.preparePerceive) {
        await window.nexoraElectron.preparePerceive();
      }
      const res = await apiFetch("/perceive?include_image=true", { method: "POST" });
      if (res && !res.__error) {
        setLastPerception(res);
        pushMessage({
          role: "perception",
          kind: "perception",
          title: `Perceived ${res.elements_count ?? 0} UI elements`,
          text: `${Math.round(res.total_time_ms || 0)} ms · ${res.window_title || "Desktop"}`,
          imageB64: res.annotated_image_b64 || "",
          elementsCount: res.elements_count ?? 0,
        });
        return res;
      }
      pushMessage({
        role: "assistant",
        kind: "error",
        title: "Perception Failed",
        text: res?.detail || "Ensure NEXORA backend is running and token is valid.",
        ok: false,
      });
      return null;
    } finally {
      if (window.nexoraElectron?.finishPerceive) {
        await window.nexoraElectron.finishPerceive();
      }
      setPerceiveBusy(false);
    }
  }, [apiFetch, perceiveBusy, pushMessage]);

  const cancelActiveTask = useCallback(async () => {
    if (!wsSend({ type: "cancel_task" })) {
      await apiFetch("/tasks/cancel", { method: "POST" });
    }
  }, [apiFetch, wsSend]);

  const triggerPanic = useCallback(async () => {
    await apiFetch("/interrupt/panic", { method: "POST" });
    pollHealth();
  }, [apiFetch, pollHealth]);

  const clearInterrupt = useCallback(async () => {
    if (!wsSend({ type: "interrupt_clear" })) {
      await apiFetch("/interrupt/clear", { method: "POST" });
    }
    pollHealth();
  }, [apiFetch, pollHealth, wsSend]);

  const resolveProposal = useCallback(async (proposal, accepted) => {
    setProposals((prev) => prev.filter((p) => p.id !== proposal.id));
    if (proposal.category === "confirm") {
      if (!wsSend({ type: "confirm_response", request_id: proposal.id, approved: accepted })) {
        await apiFetch(`/confirm/${encodeURIComponent(proposal.id)}`, {
          method: "POST",
          body: JSON.stringify({ approved: accepted }),
        });
      }
    } else if (proposal.category === "memory") {
      if (!wsSend({ type: "memory_proposal_response", proposal_id: proposal.id, accepted })) {
        await apiFetch(`/vault/proposals/${encodeURIComponent(proposal.id)}`, {
          method: "POST",
          body: JSON.stringify({ accepted }),
        });
      }
    } else if (proposal.category === "skill") {
      if (!wsSend({ type: "skill_proposal_response", proposal_id: proposal.id, accepted })) {
        await apiFetch(`/shadow/skill_proposals/${encodeURIComponent(proposal.id)}`, {
          method: "POST",
          body: JSON.stringify({ accepted }),
        });
      }
    }
  }, [apiFetch, wsSend]);

  const dismissGuardrailAlert = useCallback((id) => {
    setGuardrailAlerts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const cleanupMicResources = useCallback(async () => {
    micActiveRef.current = false;
    setMicActive(false);
    setMicLevel(0);
    if (micWatchdogRef.current) {
      clearInterval(micWatchdogRef.current);
      micWatchdogRef.current = null;
    }
    if (micProcessorRef.current) {
      try { micProcessorRef.current.disconnect(); } catch {}
      micProcessorRef.current.onaudioprocess = null;
      micProcessorRef.current = null;
    }
    if (micGainRef.current) {
      try { micGainRef.current.disconnect(); } catch {}
      micGainRef.current = null;
    }
    if (audioCtxRef.current) {
      await audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
  }, []);

  const cancelMic = useCallback(async () => {
    await cleanupMicResources();
    micPreRollRef.current = [];
    micChunksRef.current = [];
    micSpeechDetectedRef.current = false;
    micSpeechFramesRef.current = 0;
    micPhaseRef.current = "idle";
    setMicPhase("idle");
  }, [cleanupMicResources]);

  const finalizeAndSendMic = useCallback(async () => {
    if (micFinalizingRef.current) return;
    micFinalizingRef.current = true;
    try {
      const capturedChunks = micSpeechDetectedRef.current && micChunksRef.current.length > 0
        ? micChunksRef.current.slice()
        : [...micPreRollRef.current, ...micChunksRef.current];
      const capturedRate = micSampleRateRef.current || 16000;
      const hadSpeech = micSpeechDetectedRef.current;

      await cleanupMicResources();
      micPreRollRef.current = [];
      micChunksRef.current = [];
      micSpeechDetectedRef.current = false;
      micSpeechFramesRef.current = 0;

      const totalLen = capturedChunks.reduce((acc, c) => acc + c.length, 0);
      if (!hadSpeech && totalLen < Math.round(capturedRate * 0.25)) {
        micPhaseRef.current = "idle";
        setMicPhase("idle");
        return;
      }

      micPhaseRef.current = "processing";
      setMicPhase("processing");

      const merged = new Float32Array(totalLen);
      let offset = 0;
      for (const c of capturedChunks) {
        merged.set(c, offset);
        offset += c.length;
      }

      const audio16k = downsampleTo16k(merged, capturedRate);
      if (audio16k.length < 1600) {
        micPhaseRef.current = "idle";
        setMicPhase("idle");
        return;
      }

      const b64 = float32ToBase64(audio16k);
      if (!wsSend({ type: "voice_audio", audio_b64: b64, sample_rate: 16000, format: "pcm_f32" })) {
        const res = await apiFetch("/voice/audio", {
          method: "POST",
          body: JSON.stringify({ audio_b64: b64, sample_rate: 16000, format: "pcm_f32" }),
        });
        micPhaseRef.current = "idle";
        setMicPhase("idle");
        if (res?.cleaned_text) {
          pushMessage({ role: "user", kind: "voice", title: "Voice", text: res.cleaned_text });
        } else {
          pushMessage({
            role: "assistant",
            kind: "notice",
            title: "Voice",
            text: "Could not detect a spoken command. Please speak clearly.",
            ok: false,
          });
        }
      } else {
        // Safety fallback in case WS ack is delayed or connection drops
        setTimeout(() => {
          if (micPhaseRef.current === "processing") {
            micPhaseRef.current = "idle";
            setMicPhase("idle");
          }
        }, 8000);
      }
    } finally {
      micFinalizingRef.current = false;
    }
  }, [apiFetch, cleanupMicResources, pushMessage, wsSend]);

  const startMic = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      pushMessage({ role: "assistant", kind: "error", title: "Mic Unavailable", text: "Microphone access was denied or unavailable.", ok: false });
      return;
    }
    try {
      await cleanupMicResources();
      if (currentAudioRef.current) {
        try { currentAudioRef.current.pause(); } catch {}
        currentAudioRef.current = null;
        setSpeaking(false);
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      let ctx;
      try {
        ctx = new AudioCtx({ sampleRate: 16000 });
      } catch {
        ctx = new AudioCtx();
      }
      if (ctx.state === "suspended") {
        await ctx.resume().catch(() => {});
      }

      const sampleRate = ctx.sampleRate || 16000;
      micStreamRef.current = stream;
      audioCtxRef.current = ctx;
      micSampleRateRef.current = sampleRate;

      const source = ctx.createMediaStreamSource(stream);
      const bufferSize = sampleRate >= 32000 ? 2048 : 1024;
      const processor = ctx.createScriptProcessor(bufferSize, 1, 1);
      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;

      micProcessorRef.current = processor;
      micGainRef.current = silentGain;
      micPreRollRef.current = [];
      micChunksRef.current = [];
      micNoiseFloorRef.current = 0.008;
      micSpeechFramesRef.current = 0;
      micSpeechDetectedRef.current = false;
      micSpeechStartAtRef.current = 0;
      micLastVoiceAtRef.current = 0;
      micListenStartAtRef.current = performance.now();
      micFinalizingRef.current = false;

      micActiveRef.current = true;
      micPhaseRef.current = "listening";
      setMicActive(true);
      setMicPhase("listening");

      const maxPreRollFrames = Math.max(6, Math.round((0.5 * sampleRate) / bufferSize));

      processor.onaudioprocess = (e) => {
        if (!micActiveRef.current || micFinalizingRef.current) return;
        const input = e.inputBuffer.getChannelData(0);
        const chunk = new Float32Array(input);
        let sum = 0;
        for (let i = 0; i < chunk.length; i++) sum += chunk[i] * chunk[i];
        const rms = Math.sqrt(sum / chunk.length);
        const now = performance.now();
        setMicLevel(Math.min(1, rms * 5.5));

        const floor = micNoiseFloorRef.current;
        const startThresh = Math.min(0.065, Math.max(0.011, floor * 2.35));
        const contThresh = Math.min(0.045, Math.max(0.0075, floor * 1.65));

        if (!micSpeechDetectedRef.current) {
          micPreRollRef.current.push(chunk);
          if (micPreRollRef.current.length > maxPreRollFrames) {
            micPreRollRef.current.shift();
          }
          if (rms >= startThresh) {
            micSpeechFramesRef.current += 1;
            if (micSpeechFramesRef.current >= 2) {
              micSpeechDetectedRef.current = true;
              micSpeechStartAtRef.current = now;
              micLastVoiceAtRef.current = now;
              micChunksRef.current = [...micPreRollRef.current];
              micPreRollRef.current = [];
              micPhaseRef.current = "speaking";
              setMicPhase("speaking");
            }
          } else {
            micSpeechFramesRef.current = 0;
            if (rms < 0.08) {
              micNoiseFloorRef.current = floor * 0.92 + rms * 0.08;
            }
          }
          return;
        }

        micChunksRef.current.push(chunk);
        if (rms >= contThresh) {
          micLastVoiceAtRef.current = now;
        }
        const silenceElapsed = now - micLastVoiceAtRef.current;
        const speechElapsed = now - micSpeechStartAtRef.current;
        if ((silenceElapsed >= 1000 && speechElapsed >= 350) || speechElapsed >= 14000) {
          finalizeAndSendMic();
        }
      };

      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(ctx.destination);

      micWatchdogRef.current = setInterval(() => {
        if (!micActiveRef.current || micFinalizingRef.current) return;
        const now = performance.now();
        if (micSpeechDetectedRef.current) {
          const silenceElapsed = now - micLastVoiceAtRef.current;
          const speechElapsed = now - micSpeechStartAtRef.current;
          if ((silenceElapsed >= 1050 && speechElapsed >= 350) || speechElapsed >= 14500) {
            finalizeAndSendMic();
          }
        } else if (now - micListenStartAtRef.current >= 12000) {
          cancelMic();
        }
      }, 120);
    } catch (err) {
      await cancelMic();
      pushMessage({ role: "assistant", kind: "error", title: "Mic Error", text: String(err), ok: false });
    }
  }, [cancelMic, cleanupMicResources, finalizeAndSendMic, pushMessage]);

  const toggleMic = useCallback(async () => {
    if (micActiveRef.current) {
      if (micSpeechDetectedRef.current && micChunksRef.current.length > 0) {
        await finalizeAndSendMic();
      } else {
        await cancelMic();
      }
    } else if (micPhaseRef.current !== "processing") {
      await startMic();
    }
  }, [cancelMic, finalizeAndSendMic, startMic]);

  useEffect(() => {
    return () => {
      cleanupMicResources();
    };
  }, [cleanupMicResources]);

  return {
    serverUrl,
    token,
    wsConnected,
    wsAuthed,
    latencyMs,
    agentState,
    activeCommand,
    health,
    config,
    messages,
    liveTrace,
    proposals,
    guardrailAlerts,
    lastPerception,
    perceiveBusy,
    micActive,
    micPhase,
    micLevel,
    speaking,
    autoHideOnObserve,
    autoSpeak,
    setAutoHideOnObserve,
    setAutoSpeak,
    setMessages,
    dismissGuardrailAlert,
    updateConnectionSettings,
    connectWS,
    apiFetch,
    wsSend,
    pollHealth,
    loadConfig,
    sendCommand,
    perceiveScreen,
    cancelActiveTask,
    triggerPanic,
    clearInterrupt,
    resolveProposal,
    toggleMic,
    playWavB64,
  };
}
