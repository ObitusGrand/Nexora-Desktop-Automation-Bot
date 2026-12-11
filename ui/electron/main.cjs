const { app, BrowserWindow, globalShortcut, ipcMain, screen, shell, Tray, Menu, nativeImage } = require("electron");
const path = require("path");
const fs = require("fs");

const IS_SMOKE_CHECK = process.argv.includes("--smoke-check");
const IS_DEV = process.env.NEXORA_UI_DEV === "1" || !app.isPackaged && fs.existsSync(path.join(__dirname, "..", "node_modules")) && process.argv.includes("--dev");
const VITE_DEV_URL = "http://127.0.0.1:5173";
const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const ENV_PATH = path.join(PROJECT_ROOT, ".env");
const ICON_PATH = path.join(__dirname, "nexora_logo.png");

const OVERLAY_WIDTH = 740;
const COMPACT_HEIGHT = 96;
const MIN_OVERLAY_SIZE = 64;

let overlayWin = null;
let settingsWin = null;
let tray = null;
let autoHideOnObserve = true;
let observeRestoreTimer = null;
let settingsWasVisibleBeforePerceive = false;
let isQuitting = false;

function readEnvBootstrap() {
  const result = {
    serverUrl: "http://127.0.0.1:8765",
    sessionToken: "",
    autoHideOnObserve: true,
    summonShortcut: "Alt+Space",
  };
  try {
    if (!fs.existsSync(ENV_PATH)) return result;
    const raw = fs.readFileSync(ENV_PATH, "utf-8");
    const envMap = {};
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eq = trimmed.indexOf("=");
      if (eq <= 0) continue;
      const key = trimmed.slice(0, eq).trim();
      let val = trimmed.slice(eq + 1).trim();
      if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
        val = val.slice(1, -1);
      }
      envMap[key] = val;
    }
    const token = envMap.NEXORA_SESSION_TOKEN || envMap.SESSION_TOKEN || "";
    const host = envMap.HOST || "127.0.0.1";
    const port = envMap.PORT || "8765";
    result.serverUrl = `http://${host}:${port}`;
    result.sessionToken = token;
  } catch {
    // Graceful fallback to manual entry
  }
  return result;
}

function getAppUrl(page) {
  const useDev = process.env.VITE_DEV_SERVER === "1" || process.argv.includes("--dev");
  if (useDev) {
    return { type: "url", target: `${VITE_DEV_URL}/${page}` };
  }
  const distFile = path.join(__dirname, "..", "dist", page);
  if (fs.existsSync(distFile)) {
    return { type: "file", target: distFile };
  }
  return { type: "url", target: `${VITE_DEV_URL}/${page}` };
}

function loadPage(win, page) {
  const loc = getAppUrl(page);
  if (loc.type === "file") {
    win.loadFile(loc.target);
  } else {
    win.loadURL(loc.target);
  }
}

function createOverlayWindow() {
  const primary = screen.getPrimaryDisplay();
  const wa = primary.workArea;
  const x = Math.round(wa.x + (wa.width - OVERLAY_WIDTH) / 2);
  const y = Math.round(wa.y + wa.height - COMPACT_HEIGHT - 14);

  overlayWin = new BrowserWindow({
    width: OVERLAY_WIDTH,
    height: COMPACT_HEIGHT,
    x,
    y,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: false,
    resizable: false,
    maximizable: false,
    minimizable: false,
    skipTaskbar: false,
    alwaysOnTop: true,
    icon: fs.existsSync(ICON_PATH) ? ICON_PATH : undefined,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  });

  overlayWin.setAlwaysOnTop(true, "screen-saver");
  overlayWin.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  loadPage(overlayWin, "overlay.html");

  overlayWin.on("close", (e) => {
    if (!isQuitting) {
      e.preventDefault();
      overlayWin.hide();
    }
  });
}

function createSettingsWindow(initialSection = "brain") {
  if (settingsWin && !settingsWin.isDestroyed()) {
    if (settingsWin.isMinimized()) settingsWin.restore();
    settingsWin.show();
    settingsWin.focus();
    settingsWin.webContents.send("nexora:navigate-section", initialSection);
    return;
  }

  const primary = screen.getPrimaryDisplay();
  const wa = primary.workArea;
  const width = Math.min(1040, wa.width - 40);
  const height = Math.min(720, wa.height - 40);

  settingsWin = new BrowserWindow({
    width,
    height,
    minWidth: 820,
    minHeight: 580,
    center: true,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: false,
    resizable: true,
    icon: fs.existsSync(ICON_PATH) ? ICON_PATH : undefined,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  loadPage(settingsWin, "settings.html");
  settingsWin.webContents.once("did-finish-load", () => {
    if (settingsWin && !settingsWin.isDestroyed()) {
      settingsWin.webContents.send("nexora:navigate-section", initialSection);
    }
  });

  settingsWin.on("closed", () => {
    settingsWin = null;
  });
}

function toggleOverlayVisibility() {
  if (!overlayWin || overlayWin.isDestroyed()) return;
  if (overlayWin.isVisible() && overlayWin.isFocused()) {
    overlayWin.hide();
  } else {
    overlayWin.setFocusable(true);
    overlayWin.show();
    overlayWin.focus();
    overlayWin.setAlwaysOnTop(true, "screen-saver");
    overlayWin.webContents.send("nexora:focus-input");
  }
}

function createTray() {
  let img = fs.existsSync(ICON_PATH)
    ? nativeImage.createFromPath(ICON_PATH)
    : nativeImage.createEmpty();
  if (!img.isEmpty()) {
    img = img.resize({ width: 16, height: 16 });
  }
  tray = new Tray(img);
  tray.setToolTip("NEXORA Desktop Automation");
  const contextMenu = Menu.buildFromTemplate([
    {
      label: "Toggle Command Bar (Alt+Space)",
      click: () => toggleOverlayVisibility(),
    },
    {
      label: "Perceive Screen",
      click: () => {
        if (overlayWin && !overlayWin.isDestroyed()) {
          overlayWin.webContents.send("nexora:trigger-perceive");
        }
      },
    },
    {
      label: "Open Settings Workspace",
      click: () => createSettingsWindow("brain"),
    },
    {
      label: "Open Master Debug Console (Browser)",
      click: () => {
        const cfg = readEnvBootstrap();
        const url = cfg.sessionToken
          ? `${cfg.serverUrl}/#token=${encodeURIComponent(cfg.sessionToken)}`
          : cfg.serverUrl;
        shell.openExternal(url);
      },
    },
    { type: "separator" },
    {
      label: "Quit NEXORA UI",
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(contextMenu);
  tray.on("click", () => toggleOverlayVisibility());
}

// IPC Handlers
ipcMain.handle("nexora:get-bootstrap-config", () => readEnvBootstrap());

function applyOverlayBounds(targetWidth, targetHeight, options = {}) {
  if (!overlayWin || overlayWin.isDestroyed()) return;
  const bounds = overlayWin.getBounds();
  const nextWidth = Math.max(
    MIN_OVERLAY_SIZE,
    Math.min(1200, Math.round(Number(targetWidth) || OVERLAY_WIDTH)),
  );
  const nextHeight = Math.max(
    MIN_OVERLAY_SIZE,
    Math.min(620, Math.round(Number(targetHeight) || COMPACT_HEIGHT)),
  );
  const display = screen.getDisplayMatching(bounds);
  const wa = display.workArea;

  // Keep horizontal center and bottom edge anchored while switching pill <-> compact dot
  const centerX = bounds.x + bounds.width / 2;
  const bottomEdge = bounds.y + bounds.height;

  let nextX = Math.round(centerX - nextWidth / 2);
  let nextY = Math.round(bottomEdge - nextHeight);
  nextX = Math.max(wa.x + 8, Math.min(wa.x + wa.width - nextWidth - 8, nextX));
  nextY = Math.max(wa.y + 8, Math.min(wa.y + wa.height - nextHeight - 6, nextY));

  const focusable = options.focusable;
  if (focusable === false) {
    const wasFocused = overlayWin.isFocused();
    if (wasFocused) {
      overlayWin.blur();
    }
    overlayWin.setFocusable(false);
    // Momentary hide + showInactive returns Windows foreground focus to the target app cleanly
    if (overlayWin.isVisible() && (wasFocused || bounds.width > nextWidth + 40)) {
      overlayWin.hide();
      overlayWin.setBounds({ x: nextX, y: nextY, width: nextWidth, height: nextHeight }, false);
      overlayWin.showInactive();
      overlayWin.setAlwaysOnTop(true, "screen-saver");
      return;
    }
    overlayWin.setBounds({ x: nextX, y: nextY, width: nextWidth, height: nextHeight }, false);
    overlayWin.setAlwaysOnTop(true, "screen-saver");
    return;
  }

  overlayWin.setFocusable(true);
  overlayWin.setBounds({ x: nextX, y: nextY, width: nextWidth, height: nextHeight }, false);
  if (options.activate && !overlayWin.isVisible()) {
    overlayWin.showInactive();
  }
  overlayWin.setAlwaysOnTop(true, "screen-saver");
}

ipcMain.handle("nexora:set-overlay-height", (_evt, targetHeight) => {
  applyOverlayBounds(OVERLAY_WIDTH, Math.max(COMPACT_HEIGHT, Number(targetHeight) || COMPACT_HEIGHT), {
    focusable: true,
  });
});

ipcMain.handle("nexora:set-overlay-bounds", (_evt, opts = {}) => {
  applyOverlayBounds(opts.width ?? OVERLAY_WIDTH, opts.height ?? COMPACT_HEIGHT, {
    focusable: opts.focusable,
    activate: Boolean(opts.activate),
  });
});

ipcMain.handle("nexora:yield-overlay-focus", () => {
  if (!overlayWin || overlayWin.isDestroyed()) return;
  if (overlayWin.isFocused()) {
    overlayWin.blur();
  }
});

ipcMain.handle("nexora:prepare-perceive", async () => {
  settingsWasVisibleBeforePerceive = Boolean(settingsWin && !settingsWin.isDestroyed() && settingsWin.isVisible());
  if (settingsWasVisibleBeforePerceive) {
    settingsWin.hide();
  }
  if (overlayWin && !overlayWin.isDestroyed()) {
    overlayWin.hide();
  }
  // Allow Windows DWM compositor to finish hiding windows and restore focus to underlying app
  await new Promise((resolve) => setTimeout(resolve, 170));
  return { ok: true };
});

ipcMain.handle("nexora:finish-perceive", async () => {
  if (settingsWasVisibleBeforePerceive && settingsWin && !settingsWin.isDestroyed()) {
    settingsWin.showInactive();
  }
  settingsWasVisibleBeforePerceive = false;
  if (overlayWin && !overlayWin.isDestroyed()) {
    overlayWin.showInactive();
    overlayWin.setAlwaysOnTop(true, "screen-saver");
  }
  return { ok: true };
});

ipcMain.handle("nexora:set-observe-hidden", (_evt, hidden) => {
  if (!overlayWin || overlayWin.isDestroyed()) return;
  clearTimeout(observeRestoreTimer);
  if (hidden) {
    if (!autoHideOnObserve) return;
    overlayWin.hide();
    // Safety guard: never leave overlay stranded hidden for more than 6s
    observeRestoreTimer = setTimeout(() => {
      if (overlayWin && !overlayWin.isDestroyed() && !overlayWin.isVisible()) {
        overlayWin.showInactive();
        overlayWin.setAlwaysOnTop(true, "screen-saver");
      }
    }, 6000);
  } else {
    if (!overlayWin.isVisible()) {
      overlayWin.showInactive();
      overlayWin.setAlwaysOnTop(true, "screen-saver");
    }
  }
});

ipcMain.handle("nexora:hide-overlay", () => {
  if (overlayWin && !overlayWin.isDestroyed()) overlayWin.hide();
});

ipcMain.handle("nexora:show-overlay", () => {
  if (overlayWin && !overlayWin.isDestroyed()) {
    overlayWin.setFocusable(true);
    overlayWin.show();
    overlayWin.focus();
    overlayWin.setAlwaysOnTop(true, "screen-saver");
  }
});

ipcMain.handle("nexora:open-settings", (_evt, section) => {
  createSettingsWindow(section || "brain");
});

ipcMain.handle("nexora:close-settings", () => {
  if (settingsWin && !settingsWin.isDestroyed()) settingsWin.close();
});

ipcMain.handle("nexora:minimize-settings", () => {
  if (settingsWin && !settingsWin.isDestroyed()) settingsWin.minimize();
});

ipcMain.handle("nexora:open-debug-console", (_evt, token) => {
  const cfg = readEnvBootstrap();
  const tok = token || cfg.sessionToken;
  const url = tok ? `${cfg.serverUrl}/#token=${encodeURIComponent(tok)}` : cfg.serverUrl;
  shell.openExternal(url);
});

ipcMain.handle("nexora:set-auto-hide", (_evt, enabled) => {
  autoHideOnObserve = Boolean(enabled);
});

ipcMain.on("nexora:sync-broadcast", (evt, data) => {
  for (const win of [overlayWin, settingsWin]) {
    if (win && !win.isDestroyed() && win.webContents.id !== evt.sender.id) {
      win.webContents.send("nexora:sync-event", data);
    }
  }
});

app.whenReady().then(() => {
  createOverlayWindow();
  createTray();

  if (IS_SMOKE_CHECK) {
    let overlayLoaded = false;
    let settingsLoaded = false;
    const errors = [];
    const finishIfReady = () => {
      if (overlayLoaded && settingsLoaded) {
        setTimeout(() => {
          const resultFile = path.join(__dirname, "..", ".smoke_result.json");
          fs.writeFileSync(resultFile, JSON.stringify({ ok: errors.length === 0, errors }, null, 2));
          isQuitting = true;
          app.quit();
        }, 400);
      }
    };
    const hookErrors = (wc, name) => {
      wc.on("did-fail-load", (_e, code, desc) => errors.push(`${name} load: ${code} ${desc}`));
      wc.on("render-process-gone", (_e, details) => errors.push(`${name} crashed: ${details.reason}`));
      wc.on("console-message", (_e, level, message) => {
        if (level >= 3 && !String(message).includes("ERR_CONNECTION_REFUSED")) {
          errors.push(`${name} console error: ${message}`);
        }
      });
    };
    hookErrors(overlayWin.webContents, "overlay");
    overlayWin.webContents.once("did-finish-load", () => {
      overlayLoaded = true;
      finishIfReady();
    });
    createSettingsWindow("brain");
    hookErrors(settingsWin.webContents, "settings");
    settingsWin.webContents.once("did-finish-load", () => {
      settingsLoaded = true;
      finishIfReady();
    });
    setTimeout(() => {
      errors.push("timeout");
      isQuitting = true;
      app.quit();
    }, 10000);
    return;
  }

  try {
    globalShortcut.register("Alt+Space", () => toggleOverlayVisibility());
  } catch {
    // Fallback if Alt+Space is reserved by OS/another app
    try {
      globalShortcut.register("CommandOrControl+Shift+O", () => toggleOverlayVisibility());
    } catch {}
  }

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createOverlayWindow();
  });
});

app.on("before-quit", () => {
  isQuitting = true;
  globalShortcut.unregisterAll();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    if (isQuitting) app.quit();
  }
});
