"""Silero VAD 16 kHz ONNX sidechain detector fed by anti-aliased 48->16 kHz decimation."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import butter, sosfilt, sosfilt_zi

from app.config import SAMPLE_RATE


def _find_silero_onnx() -> Path:
    spec = importlib.util.find_spec("silero_vad")
    if spec and spec.submodule_search_locations:
        pkg_dir = Path(spec.submodule_search_locations[0])
        matches = list(pkg_dir.rglob("silero_vad.onnx"))
        if matches:
            return matches[0]
    raise FileNotFoundError("No se encontró silero_vad.onnx en el entorno.")


class AIVad:
    """Sidechain neural voice activity detector (main 48 kHz audio stays untouched)."""

    VAD_SR = 16000
    VAD_WINDOW = 512
    CONTEXT_SIZE = 64

    def __init__(self) -> None:
        onnx_path = _find_silero_onnx()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        # Anti-alias low-pass at 7.2 kHz before 48->16 kHz (3:1) decimation
        self._aa_sos = butter(4, 7200.0, btype="low", fs=SAMPLE_RATE, output="sos")
        self._aa_zi = sosfilt_zi(self._aa_sos) * 0.0
        self._decim_phase = 0
        self._buf = np.zeros(0, dtype=np.float32)

        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SIZE), dtype=np.float32)
        self._sr_tensor = np.array(self.VAD_SR, dtype=np.int64)
        self.speech_prob = 0.0

    def reset(self) -> None:
        self._aa_zi = sosfilt_zi(self._aa_sos) * 0.0
        self._decim_phase = 0
        self._buf = np.zeros(0, dtype=np.float32)
        self._state.fill(0.0)
        self._context.fill(0.0)
        self.speech_prob = 0.0

    def update(self, frame_48k: np.ndarray) -> float:
        """Feed a 48 kHz frame and return smoothed neural speech probability [0.0, 1.0]."""
        filtered, self._aa_zi = sosfilt(self._aa_sos, frame_48k, zi=self._aa_zi)
        decimated = filtered[self._decim_phase :: 3].astype(np.float32, copy=False)
        self._decim_phase = (self._decim_phase - len(filtered)) % 3

        if self._buf.size:
            self._buf = np.concatenate([self._buf, decimated])
        else:
            self._buf = decimated

        while self._buf.size >= self.VAD_WINDOW:
            chunk = self._buf[: self.VAD_WINDOW].reshape(1, self.VAD_WINDOW)
            self._buf = self._buf[self.VAD_WINDOW :]

            x = np.concatenate([self._context, chunk], axis=1)
            out, new_state = self._session.run(
                None,
                {
                    "input": x,
                    "state": self._state,
                    "sr": self._sr_tensor,
                },
            )
            self._state = new_state
            self._context = x[:, -self.CONTEXT_SIZE :]
            raw_prob = float(out[0][0])
            # Fast rise, smooth decay so short consonant gaps don't drop VAD prematurely
            if raw_prob >= self.speech_prob:
                self.speech_prob = 0.65 * raw_prob + 0.35 * self.speech_prob
            else:
                self.speech_prob = 0.25 * raw_prob + 0.75 * self.speech_prob

        return self.speech_prob
