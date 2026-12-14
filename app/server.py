"""FastAPI + WebSocket backend for VozStudio AI."""
from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.audio.engine import AudioEngine
from app.config import (
    HELP_INFO,
    apply_preset_to_config,
    get_presets_payload,
    load_config,
    save_config,
)
from app.startup import get_startup_command, is_startup_enabled, set_startup_enabled

WEB_DIR = Path(__file__).resolve().parent / "web"


class StartupUpdate(BaseModel):
    enabled: bool | None = None
    start_minimized: bool | None = None
    prompt_answered: bool | None = None
    ask_on_launch_if_disabled: bool | None = None


def _deep_update(target: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(target)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class AppController:
    """Shared application state bridging FastAPI, AudioEngine, and Tray."""

    def __init__(self, start_audio: bool = True) -> None:
        self.cfg = load_config()
        # Synchronize registry state on startup without modifying registry
        reg_enabled = is_startup_enabled()
        self.cfg.setdefault("startup", {})["enabled"] = reg_enabled
        self.engine = AudioEngine(self.cfg)
        if start_audio:
            self.engine.start()

    def build_state_payload(self) -> dict[str, Any]:
        reg_enabled = is_startup_enabled()
        self.cfg.setdefault("startup", {})["enabled"] = reg_enabled
        return {
            "config": self.cfg,
            "presets": get_presets_payload(self.cfg),
            "help": HELP_INFO,
            "devices": self.engine.devices_info,
            "engine": self.engine.get_status_snapshot(),
            "startup": {
                **self.cfg["startup"],
                "enabled": reg_enabled,
                "command": get_startup_command(),
            },
        }


def create_app(controller: AppController | None = None, start_audio: bool = True) -> FastAPI:
    app = FastAPI(title="VozStudio AI", version="1.0.0")
    ctrl = controller or AppController(start_audio=start_audio)
    app.state.controller = ctrl

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return ctrl.build_state_payload()

    @app.post("/api/config")
    async def update_config(patch: dict[str, Any]) -> dict[str, Any]:
        merged = _deep_update(ctrl.cfg, patch)
        # If modules changed manually without explicitly setting active_preset, switch to personalizado
        if "modules" in patch and "active_preset" not in patch:
            merged["active_preset"] = "personalizado"
        ctrl.cfg = save_config(merged)
        ctrl.engine.update_config(ctrl.cfg, restart_if_routing_changed=True)
        return ctrl.build_state_payload()

    @app.post("/api/preset/{preset_id}")
    async def select_preset(preset_id: str) -> dict[str, Any]:
        try:
            updated = apply_preset_to_config(ctrl.cfg, preset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        ctrl.cfg = save_config(updated)
        ctrl.engine.update_config(ctrl.cfg, restart_if_routing_changed=False)
        return ctrl.build_state_payload()

    @app.post("/api/preset/custom/save")
    async def save_custom_preset() -> dict[str, Any]:
        updated = copy.deepcopy(ctrl.cfg)
        updated["custom_preset"] = copy.deepcopy(updated["modules"])
        updated["active_preset"] = "personalizado"
        ctrl.cfg = save_config(updated)
        return ctrl.build_state_payload()

    @app.post("/api/devices/refresh")
    async def refresh_devices() -> dict[str, Any]:
        ctrl.engine.refresh_devices()
        return ctrl.build_state_payload()

    @app.post("/api/engine/restart")
    async def restart_engine() -> dict[str, Any]:
        ctrl.engine.restart()
        return ctrl.build_state_payload()

    @app.post("/api/startup")
    async def update_startup(body: StartupUpdate) -> dict[str, Any]:
        startup_cfg = copy.deepcopy(ctrl.cfg.get("startup", {}))
        if body.start_minimized is not None:
            startup_cfg["start_minimized"] = bool(body.start_minimized)
        if body.prompt_answered is not None:
            startup_cfg["prompt_answered"] = bool(body.prompt_answered)
        if body.ask_on_launch_if_disabled is not None:
            startup_cfg["ask_on_launch_if_disabled"] = bool(body.ask_on_launch_if_disabled)

        target_enabled = (
            bool(body.enabled)
            if body.enabled is not None
            else bool(startup_cfg.get("enabled", False))
        )
        res = set_startup_enabled(
            enabled=target_enabled,
            minimized=bool(startup_cfg.get("start_minimized", True)),
        )
        if res.get("error"):
            raise HTTPException(status_code=500, detail=res["error"])

        startup_cfg["enabled"] = bool(res["enabled"])
        ctrl.cfg["startup"] = startup_cfg
        ctrl.cfg = save_config(ctrl.cfg)
        return ctrl.build_state_payload()

    @app.post("/api/test-audio/record")
    async def start_ab_test() -> dict[str, Any]:
        if not ctrl.engine.stream_active:
            raise HTTPException(
                status_code=409,
                detail="El flujo de audio está detenido. Selecciona un micrófono válido primero.",
            )
        return ctrl.engine.start_ab_recording(duration_sec=5.0)

    @app.get("/api/test-audio/status")
    async def ab_test_status() -> dict[str, Any]:
        return ctrl.engine.get_ab_status()

    @app.get("/api/test-audio/{kind}")
    async def get_ab_audio(kind: str) -> Response:
        if kind not in ("raw", "processed"):
            raise HTTPException(status_code=400, detail="Tipo debe ser 'raw' o 'processed'.")
        wav_bytes = ctrl.engine.get_ab_wav(kind)
        if wav_bytes is None:
            raise HTTPException(status_code=404, detail="No hay grabación de prueba disponible.")
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                payload = ctrl.engine.get_status_snapshot()
                payload["processing_enabled"] = bool(ctrl.cfg.get("processing_enabled", True))
                payload["active_preset"] = ctrl.cfg.get("active_preset", "voz_cristalina")
                await websocket.send_json(payload)
                await asyncio.sleep(0.04)  # ~25 fps
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app
