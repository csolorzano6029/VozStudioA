"""Real-time Windows audio streaming engine, live monitor, and 5s A/B recorder."""
from __future__ import annotations

import copy
import io
import queue
import threading
import time
import wave
from typing import Any

import numpy as np
import sounddevice as sd
import soxr

from app.audio.devices import (
    detect_default_input,
    detect_monitor_output,
    detect_virtual_output,
    list_audio_devices,
    resolve_device_by_name,
)
from app.audio.pipeline import AudioPipeline
from app.config import FRAME_SIZE, SAMPLE_RATE


def _encode_wav_int16(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _rms_dbfs(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2) + 1e-12))
    return round(float(max(-90.0, min(0.0, 20.0 * np.log10(max(rms, 1e-5))))), 1)


class AudioEngine:
    """Manages full-duplex audio routing from physical mic to virtual output cable."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self._cfg = cfg
        self.pipeline = AudioPipeline(cfg)

        self._lock = threading.RLock()
        self._stream: sd.Stream | None = None
        self._monitor_stream: sd.OutputStream | None = None
        self._monitor_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=10)
        self._monitor_channels = 2

        self._in_resampler: soxr.ResampleStream | None = None
        self._out_resampler: soxr.ResampleStream | None = None
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)

        self.devices_info: dict[str, Any] = {"inputs": [], "outputs": [], "vb_cable_installed": False}
        self.active_input: dict[str, Any] | None = None
        self.active_output: dict[str, Any] | None = None
        self.active_monitor: dict[str, Any] | None = None

        self.stream_active = False
        self.stream_error: str | None = None
        self.stream_samplerate = SAMPLE_RATE
        self.xruns = 0

        # 5-second simultaneous A/B recording buffers
        self._ab_lock = threading.Lock()
        self._ab_recording = False
        self._ab_processing = False
        self._ab_bypass_detected = False
        self._ab_gen = 0
        self._ab_target_samples = SAMPLE_RATE * 5
        self._ab_collected = 0
        self._ab_raw_chunks: list[np.ndarray] = []
        self._ab_raw_aligned_chunks: list[np.ndarray] = []
        self._ab_proc_chunks: list[np.ndarray] = []
        self._ab_raw_wav: bytes | None = None
        self._ab_proc_wav: bytes | None = None
        self._ab_raw_rms_db: float | None = None
        self._ab_proc_rms_db: float | None = None

        self.refresh_devices()

    def refresh_devices(self) -> dict[str, Any]:
        self.devices_info = list_audio_devices()
        inputs = self.devices_info["inputs"]
        outputs = self.devices_info["outputs"]

        def_in = detect_default_input(inputs)
        def_out = detect_virtual_output(outputs)
        def_mon = detect_monitor_output(outputs)

        self.active_input = resolve_device_by_name(inputs, self._cfg.get("input_device"), def_in)
        self.active_output = resolve_device_by_name(outputs, self._cfg.get("output_device"), def_out)
        self.active_monitor = resolve_device_by_name(outputs, self._cfg.get("monitor_device"), def_mon)
        return self.devices_info

    def update_config(self, cfg: dict[str, Any], restart_if_routing_changed: bool = True) -> None:
        old_in = self._cfg.get("input_device")
        old_out = self._cfg.get("output_device")
        old_mon_on = bool(self._cfg.get("monitor_enabled", False))
        old_mon_dev = self._cfg.get("monitor_device")
        old_compute = self._cfg.get("compute_device", "auto")

        self._cfg = cfg
        self.pipeline.update_config(cfg)

        if cfg.get("compute_device", "auto") != old_compute:
            self.pipeline.reload_compute_device(str(cfg.get("compute_device", "auto")))

        routing_changed = (
            cfg.get("input_device") != old_in or cfg.get("output_device") != old_out
        )
        monitor_changed = (
            bool(cfg.get("monitor_enabled", False)) != old_mon_on
            or cfg.get("monitor_device") != old_mon_dev
        )

        if restart_if_routing_changed and (routing_changed or monitor_changed):
            self.refresh_devices()
            if routing_changed:
                self.restart()
            elif monitor_changed:
                self._restart_monitor()

    def start(self) -> bool:
        with self._lock:
            self.stop()
            self.refresh_devices()
            if not self.active_input or not self.active_output:
                self.stream_error = "No se detectaron dispositivos de entrada o salida de audio."
                self.stream_active = False
                return False

            in_dev = self.active_input
            out_dev = self.active_output
            in_ch = min(2, max(1, int(in_dev["max_input_channels"])))
            out_ch = min(2, max(1, int(out_dev["max_output_channels"])))

            # Guard against feedback loop if user somehow picked the same loopback pair
            if (
                "cable output" in in_dev["name"].lower()
                and "cable input" in out_dev["name"].lower()
            ):
                self.stream_error = (
                    "Advertencia: CABLE Output está conectado a CABLE Input. Selecciona tu micrófono físico en Entrada."
                )

            # Try 48 kHz direct first; fall back to device default samplerate + soxr if required
            candidates = [SAMPLE_RATE]
            fallback_sr = int(in_dev.get("default_samplerate", SAMPLE_RATE))
            if fallback_sr not in candidates and fallback_sr in (44100, 48000, 96000):
                candidates.append(fallback_sr)

            last_err: Exception | None = None
            for sr in candidates:
                try:
                    self.pipeline.reset()
                    self._in_buf = np.zeros(0, dtype=np.float32)
                    self._out_buf = np.zeros(0, dtype=np.float32)
                    if sr != SAMPLE_RATE:
                        self._in_resampler = soxr.ResampleStream(sr, SAMPLE_RATE, 1, dtype="float32")
                        self._out_resampler = soxr.ResampleStream(SAMPLE_RATE, sr, 1, dtype="float32")
                        blk = 512
                    else:
                        self._in_resampler = None
                        self._out_resampler = None
                        blk = FRAME_SIZE

                    self._stream = sd.Stream(
                        samplerate=sr,
                        blocksize=blk,
                        device=(in_dev["id"], out_dev["id"]),
                        channels=(in_ch, out_ch),
                        dtype="float32",
                        latency=0.04,
                        callback=self._audio_callback,
                    )
                    self._stream.start()
                    self.stream_samplerate = sr
                    self.stream_active = True
                    self.stream_error = None
                    self._restart_monitor()
                    return True
                except Exception as exc:
                    last_err = exc
                    self._stream = None

            self.stream_active = False
            self.stream_error = f"Error al iniciar flujo de audio: {last_err}"
            return False

    def stop(self) -> None:
        with self._lock:
            self._stop_monitor()
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            self.stream_active = False
            with self._ab_lock:
                if self._ab_recording:
                    self._ab_recording = False
                    self._ab_raw_chunks.clear()
                    self._ab_raw_aligned_chunks.clear()
                    self._ab_proc_chunks.clear()

    def restart(self) -> bool:
        return self.start()

    def _stop_monitor(self) -> None:
        if self._monitor_stream is not None:
            try:
                self._monitor_stream.stop()
                self._monitor_stream.close()
            except Exception:
                pass
            self._monitor_stream = None
        while not self._monitor_queue.empty():
            try:
                self._monitor_queue.get_nowait()
            except queue.Empty:
                break

    def _restart_monitor(self) -> None:
        self._stop_monitor()
        if not bool(self._cfg.get("monitor_enabled", False)):
            return
        mon = self.active_monitor
        if not mon:
            return
        # Never monitor directly onto VB-Cable Input
        if "cable input" in mon["name"].lower():
            return
        try:
            self._monitor_channels = min(2, max(1, int(mon["max_output_channels"])))
            self._monitor_stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                blocksize=FRAME_SIZE,
                device=mon["id"],
                channels=self._monitor_channels,
                dtype="float32",
                latency="low",
                callback=self._monitor_callback,
            )
            self._monitor_stream.start()
        except Exception:
            self._monitor_stream = None

    def _monitor_callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        try:
            chunk = self._monitor_queue.get_nowait()
            vol = float(np.clip(self._cfg.get("monitor_volume", 0.7), 0.0, 1.5))
            mono = chunk[:frames] * vol
            if mono.shape[0] < frames:
                mono = np.pad(mono, (0, frames - mono.shape[0]))
            for ch in range(outdata.shape[1]):
                outdata[:, ch] = mono
        except queue.Empty:
            outdata.fill(0.0)

    def _audio_callback(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if status.input_overflow or status.output_underflow:
            self.xruns += 1

        try:
            mono_in = np.mean(indata, axis=1, dtype=np.float32) if indata.ndim == 2 else indata.astype(np.float32)

            if self._in_resampler is not None:
                mono_48k = self._in_resampler.process(mono_in)
            else:
                mono_48k = mono_in

            if mono_48k.shape[0] == FRAME_SIZE and self._in_buf.size == 0 and self._out_resampler is None:
                raw_48k = mono_48k
                proc_48k = self.pipeline.process_frame(raw_48k)
                self._record_ab_if_active(raw_48k, self.pipeline.last_raw_aligned, proc_48k)
                self._push_monitor(proc_48k)
                for ch in range(outdata.shape[1]):
                    outdata[:, ch] = proc_48k
                return

            # Buffered path when device frame size != 512 or resampled
            self._in_buf = np.concatenate([self._in_buf, mono_48k]) if self._in_buf.size else mono_48k
            processed_chunks: list[np.ndarray] = []
            while self._in_buf.size >= FRAME_SIZE:
                raw_chunk = self._in_buf[:FRAME_SIZE]
                self._in_buf = self._in_buf[FRAME_SIZE:]
                proc_chunk = self.pipeline.process_frame(raw_chunk)
                self._record_ab_if_active(raw_chunk, self.pipeline.last_raw_aligned, proc_chunk)
                self._push_monitor(proc_chunk)
                processed_chunks.append(proc_chunk)

            if processed_chunks:
                cat = np.concatenate(processed_chunks)
                if self._out_resampler is not None:
                    cat = self._out_resampler.process(cat)
                self._out_buf = np.concatenate([self._out_buf, cat]) if self._out_buf.size else cat

            if self._out_buf.size >= frames:
                out_mono = self._out_buf[:frames]
                self._out_buf = self._out_buf[frames:]
            else:
                out_mono = np.zeros(frames, dtype=np.float32)

            for ch in range(outdata.shape[1]):
                outdata[:, ch] = out_mono
        except Exception:
            outdata.fill(0.0)

    def _push_monitor(self, proc_48k: np.ndarray) -> None:
        if self._monitor_stream is None or not bool(self._cfg.get("monitor_enabled", False)):
            return
        try:
            self._monitor_queue.put_nowait(proc_48k.copy())
        except queue.Full:
            pass

    def _record_ab_if_active(
        self,
        raw_48k: np.ndarray,
        raw_aligned_48k: np.ndarray,
        proc_48k: np.ndarray,
    ) -> None:
        if not self._ab_recording:
            return
        finalize_args: tuple[Any, ...] | None = None
        with self._ab_lock:
            if not self._ab_recording:
                return
            if not bool(self._cfg.get("processing_enabled", True)):
                self._ab_bypass_detected = True
            self._ab_raw_chunks.append(raw_48k.copy())
            self._ab_raw_aligned_chunks.append(raw_aligned_48k.copy())
            self._ab_proc_chunks.append(proc_48k.copy())
            self._ab_collected += raw_48k.shape[0]
            if self._ab_collected >= self._ab_target_samples:
                self._ab_recording = False
                self._ab_processing = True
                finalize_args = (
                    self._ab_gen,
                    list(self._ab_raw_chunks),
                    list(self._ab_raw_aligned_chunks),
                    list(self._ab_proc_chunks),
                    self._ab_target_samples,
                    self._ab_bypass_detected,
                    copy.deepcopy(self._cfg),
                )
                self._ab_raw_chunks.clear()
                self._ab_raw_aligned_chunks.clear()
                self._ab_proc_chunks.clear()
        if finalize_args is not None:
            threading.Thread(
                target=self._finalize_ab_recording,
                args=finalize_args,
                daemon=True,
            ).start()

    def _finalize_ab_recording(
        self,
        gen: int,
        raw_chunks: list[np.ndarray],
        raw_aligned_chunks: list[np.ndarray],
        proc_chunks: list[np.ndarray],
        target_samples: int,
        bypass_detected: bool,
        cfg_snapshot: dict[str, Any],
    ) -> None:
        try:
            if not bypass_detected:
                raw_all = np.concatenate(raw_aligned_chunks)[:target_samples]
                proc_all = np.concatenate(proc_chunks)[:target_samples]
            else:
                raw_all = np.concatenate(raw_chunks)[:target_samples]
                sim_cfg = copy.deepcopy(cfg_snapshot)
                sim_cfg["processing_enabled"] = True
                sim_pipe = AudioPipeline(sim_cfg)
                delay_samples = 4 * FRAME_SIZE
                total_len = raw_all.shape[0] + delay_samples
                rem = total_len % FRAME_SIZE
                pad_len = delay_samples + ((FRAME_SIZE - rem) if rem else 0)
                padded = np.concatenate([raw_all, np.zeros(pad_len, dtype=np.float32)])
                sim_frames = [
                    sim_pipe.process_frame(padded[i : i + FRAME_SIZE])
                    for i in range(0, padded.shape[0], FRAME_SIZE)
                ]
                sim_out = np.concatenate(sim_frames) if sim_frames else np.zeros(0, dtype=np.float32)
                proc_all = sim_out[delay_samples : delay_samples + raw_all.shape[0]]

            raw_rms_db = _rms_dbfs(raw_all)
            proc_rms_db = _rms_dbfs(proc_all)
            raw_wav = _encode_wav_int16(raw_all, SAMPLE_RATE)
            proc_wav = _encode_wav_int16(proc_all, SAMPLE_RATE)

            with self._ab_lock:
                if self._ab_gen == gen:
                    self._ab_raw_wav = raw_wav
                    self._ab_proc_wav = proc_wav
                    self._ab_raw_rms_db = raw_rms_db
                    self._ab_proc_rms_db = proc_rms_db
                    self._ab_processing = False
        except Exception:
            pass
        finally:
            with self._ab_lock:
                if self._ab_gen == gen and self._ab_processing:
                    self._ab_processing = False

    def start_ab_recording(self, duration_sec: float = 5.0) -> dict[str, Any]:
        with self._ab_lock:
            self._ab_gen += 1
            self._ab_target_samples = int(max(1.0, min(10.0, duration_sec)) * SAMPLE_RATE)
            self._ab_collected = 0
            self._ab_raw_chunks.clear()
            self._ab_raw_aligned_chunks.clear()
            self._ab_proc_chunks.clear()
            self._ab_raw_wav = None
            self._ab_proc_wav = None
            self._ab_raw_rms_db = None
            self._ab_proc_rms_db = None
            self._ab_bypass_detected = not bool(self._cfg.get("processing_enabled", True))
            self._ab_processing = False
            self._ab_recording = True
        return self.get_ab_status()

    def get_ab_status(self) -> dict[str, Any]:
        with self._ab_lock:
            if self._ab_recording:
                progress = min(1.0, self._ab_collected / max(1, self._ab_target_samples))
            elif self._ab_processing or self._ab_raw_wav is not None:
                progress = 1.0
            else:
                progress = 0.0
            return {
                "recording": self._ab_recording,
                "processing": self._ab_processing,
                "ready": (
                    not self._ab_recording
                    and not self._ab_processing
                    and self._ab_raw_wav is not None
                    and self._ab_proc_wav is not None
                ),
                "progress": round(progress, 3),
                "duration_sec": round(self._ab_target_samples / SAMPLE_RATE, 1),
                "bypass_active_during_test": self._ab_bypass_detected,
                "raw_rms_db": self._ab_raw_rms_db,
                "proc_rms_db": self._ab_proc_rms_db,
            }

    def get_ab_wav(self, kind: str) -> bytes | None:
        with self._ab_lock:
            if kind == "raw":
                return self._ab_raw_wav
            if kind == "processed":
                return self._ab_proc_wav
            return None

    def get_status_snapshot(self) -> dict[str, Any]:
        return {
            "stream_active": self.stream_active,
            "stream_error": self.stream_error,
            "samplerate": self.stream_samplerate,
            "xruns": self.xruns,
            "active_input": self.active_input,
            "active_output": self.active_output,
            "active_monitor": self.active_monitor,
            "ai_hardware": {
                "provider": self.pipeline.ai_denoiser.active_provider,
                "label": self.pipeline.ai_denoiser.provider_label,
                "gpu_name": self.pipeline.ai_denoiser.gpu_name,
                "cuda_available": self.pipeline.ai_denoiser.cuda_available,
            },
            "ab_test": self.get_ab_status(),
            "telemetry": self.pipeline.telemetry,
        }
