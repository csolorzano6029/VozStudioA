"""Windows user-level startup registration via HKCU Run key."""
from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import winreg
except ImportError:  # pragma: no cover
    winreg = None  # type: ignore[assignment]

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_VALUE_NAME = "VozStudioAI"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_startup_command(minimized: bool = True, project_root: Path | None = None) -> str:
    root = project_root or PROJECT_ROOT
    suffix = " --minimized" if minimized else ""
    exe_path = root / "VozStudioAI.exe"
    if exe_path.exists():
        return f'"{exe_path}"{suffix}'
    vbs_path = root / "VozStudioAI.vbs"
    return f'wscript.exe "{vbs_path}"{suffix}'


def is_startup_enabled() -> bool:
    if winreg is None:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, APP_VALUE_NAME)
            return bool(value)
    except FileNotFoundError:
        return False
    except OSError:
        return False


def get_startup_command() -> str | None:
    if winreg is None:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, APP_VALUE_NAME)
            return str(value)
    except OSError:
        return None


def set_startup_enabled(
    enabled: bool,
    minimized: bool = True,
    project_root: Path | None = None,
) -> dict[str, Any]:
    if winreg is None:
        return {
            "enabled": False,
            "command": None,
            "error": "Registro de Windows no disponible en esta plataforma.",
        }
    try:
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            RUN_KEY_PATH,
            0,
            winreg.KEY_SET_VALUE | winreg.KEY_READ,
        ) as key:
            if enabled:
                cmd = build_startup_command(minimized=minimized, project_root=project_root)
                winreg.SetValueEx(key, APP_VALUE_NAME, 0, winreg.REG_SZ, cmd)
                return {"enabled": True, "command": cmd, "error": None}
            try:
                winreg.DeleteValue(key, APP_VALUE_NAME)
            except FileNotFoundError:
                pass
            return {"enabled": False, "command": None, "error": None}
    except OSError as exc:
        return {"enabled": is_startup_enabled(), "command": get_startup_command(), "error": str(exc)}
