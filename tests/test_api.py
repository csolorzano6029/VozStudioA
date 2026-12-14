"""API, preset, help catalog, and Windows startup tests for VozStudio AI."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import startup
from app.config import HELP_INFO, PRESETS
from app.server import create_app


def test_help_catalog_completeness() -> None:
    expected_keys = {
        "master_bypass",
        "routing",
        "presets",
        "monitor",
        "ab_test",
        "noise_suppression",
        "echo_cancellation",
        "ai_tail_gate",
        "voice_clarity",
        "anti_canned",
        "adaptive_ai",
        "voice_enhancement",
        "warmth",
        "compressor",
        "de_esser",
        "de_plosive",
        "gain_boost",
        "auto_gain",
        "limiter",
        "compute_device",
        "windows_startup",
    }
    assert expected_keys.issubset(set(HELP_INFO.keys()))
    for key, entry in HELP_INFO.items():
        assert entry["title"].strip(), f"Empty title for {key}"
        assert entry["what"].strip(), f"Empty what for {key}"
        assert entry["when_on"].strip(), f"Empty when_on for {key}"
        assert entry["when_off"].strip(), f"Empty when_off for {key}"


def test_api_state_presets_and_config_persistence(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "config.json"
    monkeypatch.setenv("VOZSTUDIO_CONFIG_PATH", str(cfg_file))

    with patch("app.server.is_startup_enabled", return_value=False), patch(
        "app.server.get_startup_command", return_value=None
    ):
        app = create_app(start_audio=False)
        client = TestClient(app)

        res = client.get("/api/state")
        assert res.status_code == 200
        data = res.json()
        assert len(data["presets"]) == len(PRESETS) == 7
        assert data["devices"]["vb_cable_installed"] is True

        # Switch preset
        res2 = client.post("/api/preset/streaming")
        assert res2.status_code == 200
        assert res2.json()["config"]["active_preset"] == "streaming"

        # Patch module manually -> switches active_preset to personalizado and persists
        res3 = client.post(
            "/api/config",
            json={"modules": {"gain_boost": {"gain_db": 12.5}}},
        )
        assert res3.status_code == 200
        body3 = res3.json()
        assert body3["config"]["active_preset"] == "personalizado"
        assert body3["config"]["modules"]["gain_boost"]["gain_db"] == 12.5

        saved = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert saved["modules"]["gain_boost"]["gain_db"] == 12.5


def test_startup_registry_mocked_and_endpoint(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "config.json"
    monkeypatch.setenv("VOZSTUDIO_CONFIG_PATH", str(cfg_file))

    fake_store: dict[str, str] = {}

    class FakeKey:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeWinreg:
        HKEY_CURRENT_USER = object()
        KEY_READ = 1
        KEY_SET_VALUE = 2
        REG_SZ = 1

        @staticmethod
        def CreateKeyEx(root, subkey, reserved, access):
            return FakeKey()

        @staticmethod
        def OpenKey(root, subkey, reserved, access):
            return FakeKey()

        @staticmethod
        def SetValueEx(key, name, reserved, typ, val):
            fake_store[name] = val

        @staticmethod
        def QueryValueEx(key, name):
            if name not in fake_store:
                raise FileNotFoundError(name)
            return fake_store[name], 1

        @staticmethod
        def DeleteValue(key, name):
            if name not in fake_store:
                raise FileNotFoundError(name)
            del fake_store[name]

    monkeypatch.setattr(startup, "winreg", FakeWinreg)

    with patch("app.server.is_startup_enabled", side_effect=startup.is_startup_enabled), patch(
        "app.server.get_startup_command", side_effect=startup.get_startup_command
    ), patch("app.server.set_startup_enabled", side_effect=startup.set_startup_enabled):
        app = create_app(start_audio=False)
        client = TestClient(app)

        res = client.post(
            "/api/startup",
            json={"enabled": True, "start_minimized": True, "prompt_answered": True},
        )
        assert res.status_code == 200
        assert res.json()["startup"]["enabled"] is True
        assert "--minimized" in fake_store["VozStudioAI"]

        res_off = client.post("/api/startup", json={"enabled": False})
        assert res_off.status_code == 200
        assert res_off.json()["startup"]["enabled"] is False
        assert "VozStudioAI" not in fake_store


def test_brand_icons_generated_and_served(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image
    from app.icon import ensure_icon_files

    ico_path, png_path = ensure_icon_files()
    assert ico_path.exists()
    assert png_path.exists()

    with Image.open(png_path) as im_png:
        assert im_png.size == (256, 256)
    with Image.open(ico_path) as im_ico:
        assert (64, 64) in im_ico.info.get("sizes", set())

    monkeypatch.setenv("VOZSTUDIO_CONFIG_PATH", str(tmp_path / "config.json"))
    with patch("app.server.is_startup_enabled", return_value=False), patch(
        "app.server.get_startup_command", return_value=None
    ):
        app = create_app(start_audio=False)
        client = TestClient(app)
        res = client.get("/static/icon.png")
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("image/png")


def test_ab_record_returns_409_when_stream_inactive(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VOZSTUDIO_CONFIG_PATH", str(tmp_path / "config.json"))
    with patch("app.server.is_startup_enabled", return_value=False), patch(
        "app.server.get_startup_command", return_value=None
    ):
        app = create_app(start_audio=False)
        client = TestClient(app)
        res = client.post("/api/test-audio/record")
        assert res.status_code == 409


def test_original_ganancia_preset_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VOZSTUDIO_CONFIG_PATH", str(tmp_path / "config.json"))
    with patch("app.server.is_startup_enabled", return_value=False), patch(
        "app.server.get_startup_command", return_value=None
    ):
        app = create_app(start_audio=False)
        client = TestClient(app)
        res = client.post("/api/preset/original_ganancia")
        assert res.status_code == 200
        cfg = res.json()["config"]
        assert cfg["active_preset"] == "original_ganancia"
        mods = cfg["modules"]
        assert mods["noise_suppression"]["enabled"] is False
        assert mods["echo_cancellation"]["enabled"] is False
        assert mods["voice_clarity"]["enabled"] is False
        assert mods["voice_enhancement"]["enabled"] is False
        assert mods["gain_boost"]["enabled"] is True
