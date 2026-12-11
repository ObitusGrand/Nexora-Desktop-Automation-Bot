const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("nexoraElectron", {
  isElectron: true,
  getBootstrapConfig: () => ipcRenderer.invoke("nexora:get-bootstrap-config"),
  setOverlayHeight: (height) => ipcRenderer.invoke("nexora:set-overlay-height", height),
  setOverlayBounds: (bounds) => ipcRenderer.invoke("nexora:set-overlay-bounds", bounds),
  yieldOverlayFocus: () => ipcRenderer.invoke("nexora:yield-overlay-focus"),
  preparePerceive: () => ipcRenderer.invoke("nexora:prepare-perceive"),
  finishPerceive: () => ipcRenderer.invoke("nexora:finish-perceive"),
  setObserveHidden: (hidden) => ipcRenderer.invoke("nexora:set-observe-hidden", hidden),
  hideOverlay: () => ipcRenderer.invoke("nexora:hide-overlay"),
  showOverlay: () => ipcRenderer.invoke("nexora:show-overlay"),
  openSettings: (section) => ipcRenderer.invoke("nexora:open-settings", section || "brain"),
  closeSettings: () => ipcRenderer.invoke("nexora:close-settings"),
  minimizeSettings: () => ipcRenderer.invoke("nexora:minimize-settings"),
  openDebugConsole: (token) => ipcRenderer.invoke("nexora:open-debug-console", token || ""),
  setAutoHideOnObserve: (enabled) => ipcRenderer.invoke("nexora:set-auto-hide", Boolean(enabled)),
  broadcastSync: (channel, payload) => ipcRenderer.send("nexora:sync-broadcast", { channel, payload }),
  onSync: (callback) => {
    const listener = (_evt, data) => callback(data);
    ipcRenderer.on("nexora:sync-event", listener);
    return () => ipcRenderer.removeListener("nexora:sync-event", listener);
  },
  onNavigateSection: (callback) => {
    const listener = (_evt, section) => callback(section);
    ipcRenderer.on("nexora:navigate-section", listener);
    return () => ipcRenderer.removeListener("nexora:navigate-section", listener);
  },
  onTriggerPerceive: (callback) => {
    const listener = () => callback();
    ipcRenderer.on("nexora:trigger-perceive", listener);
    return () => ipcRenderer.removeListener("nexora:trigger-perceive", listener);
  },
  onOverlayFocusInput: (callback) => {
    const listener = () => callback();
    ipcRenderer.on("nexora:focus-input", listener);
    return () => ipcRenderer.removeListener("nexora:focus-input", listener);
  },
});
