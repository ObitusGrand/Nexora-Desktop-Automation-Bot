#!/usr/bin/env python
"""
NEXORA Full-Stack Launcher
==========================
Starts the NEXORA FastAPI backend daemon (127.0.0.1:8765), waits for /health,
and launches the Electron Glass Overlay & Settings Desktop UI.
"""

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"


def _wait_for_health(url: str = "http://127.0.0.1:8765/health", timeout_s: float = 25.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.35)
    return False


def main() -> int:
    npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
    dist_overlay = UI_DIR / "dist" / "overlay.html"

    if not (UI_DIR / "node_modules").exists():
        print("[NEXORA] Installing UI dependencies in ui/...")
        subprocess.run([npm_cmd, "install"], cwd=str(UI_DIR), check=True)

    if not dist_overlay.exists() or "--rebuild-ui" in sys.argv:
        print("[NEXORA] Building desktop overlay UI...")
        subprocess.run([npm_cmd, "run", "build"], cwd=str(UI_DIR), check=True)

    print("[NEXORA] Starting backend daemon (http://127.0.0.1:8765)...")
    server_proc = subprocess.Popen(
        [sys.executable, str(ROOT / "start_server.py")],
        cwd=str(ROOT),
    )

    try:
        if not _wait_for_health():
            print("[NEXORA] Warning: backend /health did not respond within timeout; launching overlay anyway.")
        else:
            print("[NEXORA] Backend healthy. Launching Glass Overlay...")

        env = dict(os.environ)
        env.pop("ELECTRON_RUN_AS_NODE", None)
        ui_proc = subprocess.Popen(
            [npm_cmd, "start"],
            cwd=str(UI_DIR),
            env=env,
        )
        return ui_proc.wait()
    except KeyboardInterrupt:
        print("\n[NEXORA] Shutting down...")
        return 0
    finally:
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
