"""Full-band 48 kHz AI + Studio DSP audio processing pipeline."""
from __future__ import annotations

import copy
import time
from collections import deque
from typing import Any

import numpy as np

from app.audio.ai_denoiser import AIDenoiser
from app.audio.ai_vad import AIVad
from app.audio.dsp_modules import (
    DePlosiveProcessor,
    EchoDereverbProcessor,
    PreConditioner,
    SmartGainLimiterProcessor,
    VoiceClarityProcessor,
    VoiceEnhancementProcessor,
)
from app.config import FRAME_SIZE, SAMPLE_RATE, default_config


def _to_dbfs(val: float) -> float:
    return float(max(-90.0, min(0.0, 20.0 * np.log10(max(val, 1e-5)))))


class AudioPipeline:
    """Thread-safe frame-by-frame 48 kHz voice enhancement pipeline."""

    NUM_SPECTRUM_BANDS = 24

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self._cfg = copy.deepcopy(cfg) if cfg is not None else default_config()
        compute_dev = str(self._cfg.get("compute_device", "auto"))

        self.pre_conditioner = PreConditioner()
        self.de_plosive = DePlosiveProcessor()
        self.ai_denoiser = AIDenoiser(compute_device=compute_dev)  # type: ignore[arg-type]
        self.ai_vad = AIVad()
        self.echo_dereverb = EchoDereverbProcessor()
        self.voice_clarity = VoiceClarityProcessor()
        self.voice_enhancement = VoiceEnhancementProcessor()
        self.gain_limiter = SmartGainLimiterProcessor()

        # 4-frame lookahead alignment (3 frames AIDenoiser + 1 frame EchoDereverb OLA) for click-free A/B bypass
        self._bypass_delay: deque[np.ndarray] = deque(
            [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(4)], maxlen=4
        )
        self.last_raw_aligned: np.ndarray = np.zeros(FRAME_SIZE, dtype=np.float32)
        self._prev_master_blend = 1.0 if self._cfg.get("processing_enabled", True) else 0.0

        # Precompute 24 log-spaced frequency bin edges for the live spectrum visualizer (80 Hz - 16 kHz)
        freqs = np.fft.rfftfreq(FRAME_SIZE, d=1.0 / SAMPLE_RATE)
        edges = np.geomspace(80.0, 16000.0, self.NUM_SPECTRUM_BANDS + 1)
        self._band_masks: list[np.ndarray] = []
        for i in range(self.NUM_SPECTRUM_BANDS):
            mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
            if not np.any(mask):
                nearest = int(np.argmin(np.abs(freqs - 0.5 * (edges[i] + edges[i + 1]))))
                mask[nearest] = True
            self._band_masks.append(mask)
        self._spec_win = np.hanning(FRAME_SIZE).astype(np.float32)
        self._spec_ema = np.zeros(self.NUM_SPECTRUM_BANDS, dtype=np.float32)

        self._process_ms_ema = 0.0
        self.telemetry: dict[str, Any] = {
            "input_rms_db": -90.0,
            "input_peak_db": -90.0,
            "output_rms_db": -90.0,
            "output_peak_db": -90.0,
            "speech_prob": 0.0,
            "noise_reduction_db": 0.0,
            "auto_gain_db": 0.0,
            "process_ms": 0.0,
            "spectrum": [0.0] * self.NUM_SPECTRUM_BANDS,
        }

    def update_config(self, cfg: dict[str, Any]) -> None:
        self._cfg = copy.deepcopy(cfg)

    def reload_compute_device(self, compute_device: str) -> None:
        self.ai_denoiser = AIDenoiser(compute_device=compute_device)  # type: ignore[arg-type]

    def reset(self) -> None:
        self.pre_conditioner.reset()
        self.de_plosive.reset()
        self.ai_denoiser.reset()
        self.ai_vad.reset()
        self.echo_dereverb.reset()
        self.voice_clarity.reset()
        self.voice_enhancement.reset()
        self.gain_limiter.reset()
        for arr in self._bypass_delay:
            arr.fill(0.0)
        self.last_raw_aligned.fill(0.0)

    def process_frame(self, raw_frame: np.ndarray) -> np.ndarray:
        """Process exactly 512 float32 samples at 48 kHz and update telemetry."""
        t0 = time.perf_counter()
        cfg = self._cfg
        mods = cfg.get("modules", {})
        master_on = bool(cfg.get("processing_enabled", True))

        frame = np.ascontiguousarray(raw_frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != FRAME_SIZE:
            raise ValueError(f"Expected {FRAME_SIZE} samples, got {frame.shape[0]}")

        raw_aligned = self._bypass_delay[0].copy()
        self.last_raw_aligned = raw_aligned
        self._bypass_delay.append(frame.copy())

        in_rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        in_peak = float(np.max(np.abs(frame)))

        # 1. Sub-audible rumble & DC removal + Anti-Pop de-plosive + clean pre-AI gain staging
        x = self.pre_conditioner.process(frame)
        enh_cfg = mods.get("voice_enhancement", {})
        enh_on = bool(enh_cfg.get("enabled", True)) and master_on
        x = self.de_plosive.process(
            x,
            enabled=enh_on and bool(enh_cfg.get("de_plosive", True)),
            strength=float(enh_cfg.get("strength", 60)),
        )
        gain_cfg = mods.get("gain_boost", {})
        gain_on = bool(gain_cfg.get("enabled", True)) and master_on
        gain_db = float(gain_cfg.get("gain_db", 8.0))
        x = self.gain_limiter.apply_pre_gain(x, enabled=gain_on, gain_db=gain_db)

        # 2. AI Full-Band Noise Suppression (DeepFilterNet3)
        ns_cfg = mods.get("noise_suppression", {})
        x = self.ai_denoiser.process(
            x,
            enabled=bool(ns_cfg.get("enabled", True)) and master_on,
            strength=float(ns_cfg.get("strength", 75)),
        )

        # 3. Neural Voice Activity Detection sidechain (Silero VAD)
        speech_prob = self.ai_vad.update(x)

        # 4. Spectral Dereverberation + AI Echo Tail Gate
        echo_cfg = mods.get("echo_cancellation", {})
        x = self.echo_dereverb.process(
            x,
            enabled=bool(echo_cfg.get("enabled", True)) and master_on,
            strength=float(echo_cfg.get("strength", 55)),
            ai_tail_gate=bool(echo_cfg.get("ai_tail_gate", True)),
            speech_prob=speech_prob,
        )

        # 5. Anti-Muffled / Anti-Canned Clarity + Adaptive AI
        clar_cfg = mods.get("voice_clarity", {})
        x = self.voice_clarity.process(
            x,
            enabled=bool(clar_cfg.get("enabled", True)) and master_on,
            strength=float(clar_cfg.get("strength", 75)),
            anti_canned=bool(clar_cfg.get("anti_canned", True)),
            adaptive_ai=bool(clar_cfg.get("adaptive_ai", True)),
            speech_prob=speech_prob,
        )

        # 6. Studio Broadcast Voice Enhancement (Warmth, Compressor, De-Esser)
        x = self.voice_enhancement.process(
            x,
            enabled=enh_on,
            strength=float(enh_cfg.get("strength", 60)),
            warmth=bool(enh_cfg.get("warmth", True)),
            compressor=bool(enh_cfg.get("compressor", True)),
            de_esser=bool(enh_cfg.get("de_esser", True)),
        )

        # 7. Remaining Clean Gain Boost + Silero-VAD Auto-Gain + Clip-Guard Limiter
        x = self.gain_limiter.process(
            x,
            enabled=gain_on,
            gain_db=gain_db,
            auto_gain=bool(gain_cfg.get("auto_gain", True)),
            target_dbfs=float(gain_cfg.get("target_dbfs", -14.0)),
            limiter=bool(gain_cfg.get("limiter", True)),
            speech_prob=speech_prob,
        )

        # Smooth Master Bypass crossfade
        target_master = 1.0 if master_on else 0.0
        if abs(target_master - self._prev_master_blend) > 1e-4:
            ramp = np.linspace(self._prev_master_blend, target_master, FRAME_SIZE, dtype=np.float32)
            out = (1.0 - ramp) * raw_aligned + ramp * x
        else:
            out = x if master_on else raw_aligned
        self._prev_master_blend = target_master

        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        out_peak = float(np.max(np.abs(out)))

        # 24-band spectrum telemetry
        mag = np.abs(np.fft.rfft(out * self._spec_win)) / (FRAME_SIZE * 0.25)
        bands = np.array([float(np.mean(mag[m])) for m in self._band_masks], dtype=np.float32)
        bands_norm = np.clip((20.0 * np.log10(bands + 1e-5) + 68.0) / 62.0, 0.0, 1.0)
        self._spec_ema = 0.55 * self._spec_ema + 0.45 * bands_norm

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._process_ms_ema = 0.90 * self._process_ms_ema + 0.10 * dt_ms if self._process_ms_ema > 0 else dt_ms

        self.telemetry = {
            "input_rms_db": round(_to_dbfs(in_rms), 1),
            "input_peak_db": round(_to_dbfs(in_peak), 1),
            "output_rms_db": round(_to_dbfs(out_rms), 1),
            "output_peak_db": round(_to_dbfs(out_peak), 1),
            "speech_prob": round(float(speech_prob), 3),
            "noise_reduction_db": round(float(self.ai_denoiser.noise_reduction_db if master_on else 0.0), 1),
            "auto_gain_db": round(float(self.gain_limiter.auto_gain_db if master_on else 0.0), 1),
            "process_ms": round(float(self._process_ms_ema), 2),
            "spectrum": [round(float(v), 3) for v in self._spec_ema],
        }
        return out.astype(np.float32, copy=False)
