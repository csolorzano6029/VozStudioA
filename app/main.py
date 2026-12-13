"""Native Windows desktop entrypoint for VozStudio AI (FastAPI + pywebview + pystray)."""
from __future__ import annotations

import argparse
import ctypes
import os
import socket
import sys
import threading
import time
from typing import Any

import uvicorn

from app.config import CONFIG_DIR, PRESETS, apply_preset_to_config, save_config
from app.icon import ensure_icon_files, render_app_icon
from app.server import AppController, create_app


def _find_free_port(preferred: int = 18472) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _set_windows_app_id() -> None:
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VozStudioAI.App.1")
    except Exception:
        pass


def _ensure_stdio() -> None:
    """pythonw.exe leaves sys.stdout/stderr as None; redirect them safely so logging/uvicorn never crash."""
    if sys.stdout is None or sys.stderr is None:
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            log_stream = open(CONFIG_DIR / "vozstudio.log", "w", encoding="utf-8", buffering=1)
        except OSError:
            log_stream = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = log_stream
        if sys.stderr is None:
            sys.stderr = log_stream


def main() -> None:
    _ensure_stdio()
    _set_windows_app_id()
    ico_path, _ = ensure_icon_files()

    parser = argparse.ArgumentParser(description="VozStudio AI Desktop")
    parser.add_argument("--minimized", action="store_true", help="Iniciar minimizado en bandeja.")
    parser.add_argument("--browser-only", action="store_true", help="Ejecutar solo servidor web sin ventana.")
    parser.add_argument("--port", type=int, default=0, help="Puerto HTTP local.")
    args = parser.parse_args()

    port = args.port or _find_free_port()
    controller = AppController(start_audio=True)
    fastapi_app = create_app(controller=controller, start_audio=True)

    uv_config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    # Wait briefly until uvicorn binds
    deadline = time.time() + 5.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    url = f"http://127.0.0.1:{port}"
    if args.browser_only:
        print(f"VozStudio AI ejecutándose en {url}")
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            controller.engine.stop()
            server.should_exit = True
        return

    import pystray
    import webview

    window_ref: dict[str, Any] = {"window": None, "quitting": False}

    def show_window() -> None:
        win = window_ref["window"]
        if win is not None:
            try:
                win.show()
                win.restore()
            except Exception:
                pass

    def toggle_bypass() -> None:
        controller.cfg["processing_enabled"] = not bool(controller.cfg.get("processing_enabled", True))
        controller.cfg = save_config(controller.cfg)
        controller.engine.update_config(controller.cfg, restart_if_routing_changed=False)

    def select_preset_tray(preset_id: str):
        def _cb() -> None:
            controller.cfg = save_config(apply_preset_to_config(controller.cfg, preset_id))
            controller.engine.update_config(controller.cfg, restart_if_routing_changed=False)
        return _cb

    def quit_app(icon: pystray.Icon) -> None:
        window_ref["quitting"] = True
        try:
            icon.stop()
        except Exception:
            pass
        controller.engine.stop()
        server.should_exit = True
        win = window_ref["window"]
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass

    preset_items = [
        pystray.MenuItem(
            meta["name"],
            select_preset_tray(pid),
            checked=lambda item, p=pid: controller.cfg.get("active_preset") == p,
        )
        for pid, meta in PRESETS.items()
    ]

    tray_menu = pystray.Menu(
        pystray.MenuItem("Abrir VozStudio AI", lambda icon, item: show_window(), default=True),
        pystray.MenuItem(
            "Mejora de Voz Activa",
            lambda icon, item: toggle_bypass(),
            checked=lambda item: bool(controller.cfg.get("processing_enabled", True)),
        ),
        pystray.MenuItem("Presets", pystray.Menu(*preset_items)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Salir", lambda icon, item: quit_app(icon)),
    )

    tray_icon = pystray.Icon("VozStudioAI", render_app_icon(64), "VozStudio AI", tray_menu)
    tray_icon.run_detached()

    window = webview.create_window(
        "VozStudio AI — Estudio de Voz con IA",
        url,
        width=1200,
        height=840,
        min_size=(960, 680),
        background_color="#0b0f17",
        hidden=bool(args.minimized),
    )
    window_ref["window"] = window

    def on_closing() -> bool:
        if not window_ref["quitting"] and bool(controller.cfg.get("minimize_to_tray", True)):
            try:
                window.hide()
            except Exception:
                pass
            return False  # Cancel close -> stay running in tray
        return True

    window.events.closing += on_closing

    try:
        webview.start(gui="edgechromium", icon=str(ico_path))
    finally:
        window_ref["quitting"] = True
        try:
            tray_icon.stop()
        except Exception:
            pass
        controller.engine.stop()
        server.should_exit = True


if __name__ == "__main__":
    main()
