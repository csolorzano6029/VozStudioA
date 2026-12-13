"""Windows audio device enumeration, deduplication, and safe virtual-cable auto-routing."""
from __future__ import annotations

from typing import Any

import sounddevice as sd

HOSTAPI_PRIORITY = {
    "Windows WASAPI": 0,
    "Windows DirectSound": 1,
    "MME": 2,
}

VIRTUAL_INPUT_HINTS = ("cable output", "virtual", "vb-audio", "sonar", "voicemeeter")
MAPPER_HINTS = ("asignador de sonido", "controlador primario", "microsoft sound mapper", "primary sound")


def _clean_key(name: str) -> str:
    return " ".join(name.lower().split())


def list_audio_devices() -> dict[str, Any]:
    """Enumerate deduplicated input & output devices preferring WASAPI > DirectSound > MME."""
    hostapis = sd.query_hostapis()
    raw_devices = sd.query_devices()

    inputs_by_key: dict[str, dict[str, Any]] = {}
    outputs_by_key: dict[str, dict[str, Any]] = {}
    vb_cable_installed = False

    for idx, dev in enumerate(raw_devices):
        api_name = hostapis[dev["hostapi"]]["name"]
        if api_name not in HOSTAPI_PRIORITY:
            continue
        name = str(dev["name"]).strip()
        low = name.lower()
        if any(h in low for h in MAPPER_HINTS):
            continue
        if "cable input" in low or "cable output" in low or "vb-audio" in low:
            vb_cable_installed = True

        prio = HOSTAPI_PRIORITY[api_name]
        entry = {
            "id": idx,
            "name": name,
            "hostapi": api_name,
            "priority": prio,
            "max_input_channels": int(dev["max_input_channels"]),
            "max_output_channels": int(dev["max_output_channels"]),
            "default_samplerate": float(dev["default_samplerate"]),
        }

        key = _clean_key(name)
        if entry["max_input_channels"] > 0:
            existing = inputs_by_key.get(key)
            if existing is None or prio < existing["priority"]:
                inputs_by_key[key] = entry

        if entry["max_output_channels"] > 0:
            existing = outputs_by_key.get(key)
            if existing is None or prio < existing["priority"]:
                outputs_by_key[key] = entry

    inputs = sorted(inputs_by_key.values(), key=lambda d: (d["priority"], d["name"].lower()))
    outputs = sorted(outputs_by_key.values(), key=lambda d: (d["priority"], d["name"].lower()))

    return {
        "inputs": inputs,
        "outputs": outputs,
        "vb_cable_installed": vb_cable_installed,
    }


def detect_default_input(inputs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick physical microphone, preferring USB/Fifine and avoiding virtual loopback inputs."""
    if not inputs:
        return None
    physical = [
        d for d in inputs if not any(h in d["name"].lower() for h in VIRTUAL_INPUT_HINTS)
    ]
    pool = physical or inputs
    for d in pool:
        if "fifine" in d["name"].lower():
            return d
    try:
        def_in = sd.default.device[0]
        if def_in is not None and def_in >= 0:
            def_name = str(sd.query_devices(def_in)["name"]).strip().lower()
            for d in pool:
                if d["name"].lower() == def_name:
                    return d
    except Exception:
        pass
    return pool[0]


def detect_virtual_output(outputs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick VB-Audio Virtual Cable input endpoint so apps capture CABLE Output."""
    for d in outputs:
        if "cable input" in d["name"].lower() and "16ch" not in d["name"].lower():
            return d
    for d in outputs:
        if "cable input" in d["name"].lower():
            return d
    for d in outputs:
        if "vb-audio" in d["name"].lower() or "virtual" in d["name"].lower():
            return d
    return outputs[0] if outputs else None


def detect_monitor_output(outputs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick physical headphones/speakers for optional live monitoring (never CABLE Input)."""
    non_virtual = [
        d
        for d in outputs
        if "cable in" not in d["name"].lower() and "vb-audio" not in d["name"].lower()
    ]
    pool = non_virtual or outputs
    try:
        def_out = sd.default.device[1]
        if def_out is not None and def_out >= 0:
            def_name = str(sd.query_devices(def_out)["name"]).strip().lower()
            for d in pool:
                if d["name"].lower() == def_name:
                    return d
    except Exception:
        pass
    for d in pool:
        if "altavoces" in d["name"].lower() or "speakers" in d["name"].lower() or "headphones" in d["name"].lower():
            return d
    return pool[0] if pool else None


def resolve_device_by_name(
    devices: list[dict[str, Any]],
    preferred_name: str | None,
    fallback: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if preferred_name:
        target = preferred_name.strip().lower()
        for d in devices:
            if d["name"].lower() == target:
                return d
        for d in devices:
            if target in d["name"].lower():
                return d
    return fallback
