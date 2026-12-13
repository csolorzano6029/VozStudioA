"""DeepFilterNet3 48 kHz real-time ONNX streaming noise suppressor."""
from __future__ import annotations

import subprocess
from collections import deque
from typing import Literal

import numpy as np
import onnxruntime as ort
from deepfilter_stream import DeepFilterModel

from app.config import FRAME_SIZE, SAMPLE_RATE


def detect_nvidia_gpu_name() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


class AIDenoiser:
    """Real-time 48 kHz DeepFilterNet3 wrapper with phase-aligned strength blending."""

    def __init__(self, compute_device: Literal["auto", "cuda", "cpu"] = "auto") -> None:
        self.gpu_name = detect_nvidia_gpu_name()
        self.cuda_available = False
        try:
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            self.cuda_available = "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            self.cuda_available = False

        self.compute_device = compute_device
        self.active_provider = "CPUExecutionProvider"
        self.provider_label = "CPU Multi-Core (Ryzen/x64)"
        self.fallback_reason: str | None = None

        self._model = self._load_model(compute_device)
        self._stream = self._model.new_stream(atten_lim_db=None)

        # DeepFilterNet3 has an exact 3-frame (1536-sample = 32 ms) algorithmic delay.
        # Delaying the dry signal by 3 frames guarantees phase-aligned, comb-free wet/dry blending.
        self._dry_delay: deque[np.ndarray] = deque(
            [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(3)], maxlen=3
        )
        self._prev_alpha = 0.75
        self.noise_reduction_db = 0.0
        self._nr_smooth = 0.0

    def _load_model(self, compute_device: str) -> DeepFilterModel:
        if compute_device == "cuda" and self.cuda_available:
            try:
                model = DeepFilterModel(
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    intra_op_num_threads=2,
                )
                active = model.session.get_providers()[0]
                self.active_provider = active
                if active == "CUDAExecutionProvider":
                    gpu = self.gpu_name or "NVIDIA GPU"
                    self.provider_label = f"{gpu} (CUDA)"
                else:
                    self.provider_label = "CPU Multi-Core (Fallback)"
                return model
            except Exception as exc:
                # DeepFilterNet3's ONNX graph uses FusedConv(Sigmoid) which ORT CUDA rejects;
                # fall back cleanly to 2-thread CPU (~0.56 ms/frame on Ryzen 9 5900X).
                self.fallback_reason = str(exc)

        model = DeepFilterModel(
            providers=["CPUExecutionProvider"],
            intra_op_num_threads=2,
            inter_op_num_threads=1,
        )
        self.active_provider = "CPUExecutionProvider"
        if self.gpu_name and self.cuda_available and compute_device == "auto":
            self.provider_label = f"CPU 2-Hilos (<0.6 ms) · {self.gpu_name} Lista"
        else:
            self.provider_label = "CPU Optimizado (ONNX 2-Hilos)"
        return model

    def reset(self) -> None:
        self._stream.reset()
        for arr in self._dry_delay:
            arr.fill(0.0)
        self.noise_reduction_db = 0.0
        self._nr_smooth = 0.0

    def process(self, frame: np.ndarray, enabled: bool, strength: float) -> np.ndarray:
        """Process one 512-sample 48 kHz float32 frame with exact 1536-sample phase-aligned blending."""
        dry_aligned = self._dry_delay[0].copy()
        self._dry_delay.append(frame.copy())

        target_alpha = float(np.clip(strength / 100.0, 0.0, 1.0)) if enabled else 0.0

        # Always step the recurrent GRU model when enabled (or ramping down) so hidden states stay warm.
        if target_alpha > 0.0 or self._prev_alpha > 0.001:
            enhanced = self._stream.process_frame(frame)
        else:
            self._prev_alpha = 0.0
            self._nr_smooth *= 0.9
            self.noise_reduction_db = self._nr_smooth
            return dry_aligned

        if abs(target_alpha - self._prev_alpha) > 1e-4:
            alpha = np.linspace(self._prev_alpha, target_alpha, FRAME_SIZE, dtype=np.float32)
            out = (1.0 - alpha) * dry_aligned + alpha * enhanced
        else:
            out = (1.0 - target_alpha) * dry_aligned + target_alpha * enhanced
        self._prev_alpha = target_alpha

        dry_rms = float(np.sqrt(np.mean(dry_aligned * dry_aligned) + 1e-12))
        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        delta_db = max(0.0, min(30.0, 20.0 * float(np.log10((dry_rms + 1e-6) / (out_rms + 1e-6)))))
        self._nr_smooth = 0.90 * self._nr_smooth + 0.10 * delta_db
        self.noise_reduction_db = self._nr_smooth
        return out.astype(np.float32, copy=False)

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE
