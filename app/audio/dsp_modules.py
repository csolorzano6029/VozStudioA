"""Stateful, zero-artifact 48 kHz studio DSP processors for VozStudio AI."""
from __future__ import annotations

from collections import deque

import numpy as np
from pedalboard import Compressor, HighShelfFilter, Limiter, LowShelfFilter, PeakFilter
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.signal.windows import hann

from app.config import FRAME_SIZE, SAMPLE_RATE


class PreConditioner:
    """2nd-order 75 Hz Butterworth high-pass filter to remove DC offset and desk rumble."""

    def __init__(self) -> None:
        self._sos = butter(2, 75.0, btype="high", fs=SAMPLE_RATE, output="sos")
        self._zi = sosfilt_zi(self._sos) * 0.0

    def reset(self) -> None:
        self._zi = sosfilt_zi(self._sos) * 0.0

    def process(self, frame: np.ndarray) -> np.ndarray:
        out, self._zi = sosfilt(self._sos, frame, zi=self._zi)
        return out.astype(np.float32, copy=False)


class DePlosiveProcessor:
    """Zero-latency Anti-Pop / De-Plosive processor: 95 Hz 24 dB/oct HPF + dynamic 60-185 Hz burst guard."""

    def __init__(self) -> None:
        self._hpf_sos = butter(4, 95.0, btype="high", fs=SAMPLE_RATE, output="sos")
        self._hpf_zi = sosfilt_zi(self._hpf_sos) * 0.0
        self._low_sos = butter(2, [60.0, 185.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        self._low_zi = sosfilt_zi(self._low_sos) * 0.0
        self._mid_sos = butter(2, [280.0, 3500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        self._mid_zi = sosfilt_zi(self._mid_sos) * 0.0
        self._smooth_en = 0.0
        self._pop_gain = 1.0

    def reset(self) -> None:
        self._hpf_zi = sosfilt_zi(self._hpf_sos) * 0.0
        self._low_zi = sosfilt_zi(self._low_sos) * 0.0
        self._mid_zi = sosfilt_zi(self._mid_sos) * 0.0
        self._smooth_en = 0.0
        self._pop_gain = 1.0

    def process(self, frame: np.ndarray, enabled: bool, strength: float = 60.0) -> np.ndarray:
        # Always advance HPF state for click-free toggling
        hpf_out, self._hpf_zi = sosfilt(self._hpf_sos, frame, zi=self._hpf_zi)
        hpf_out = hpf_out.astype(np.float32, copy=False)

        target_en = 1.0 if enabled else 0.0
        alpha = 1.0 - np.exp(-FRAME_SIZE / (0.025 * SAMPLE_RATE))
        new_en = self._smooth_en + alpha * (target_en - self._smooth_en)
        if abs(new_en - self._smooth_en) > 1e-4:
            blend = np.linspace(self._smooth_en, new_en, FRAME_SIZE, dtype=np.float32)
            y = (1.0 - blend) * frame + blend * hpf_out
        else:
            y = hpf_out if new_en > 0.5 else frame.copy()
        self._smooth_en = float(new_en)

        # Always advance low & mid sidechain filters on y
        low_band, self._low_zi = sosfilt(self._low_sos, y, zi=self._low_zi)
        mid_band, self._mid_zi = sosfilt(self._mid_sos, y, zi=self._mid_zi)
        low_band_f32 = low_band.astype(np.float32, copy=False)

        if enabled and self._smooth_en > 0.05:
            low_rms = float(np.sqrt(np.mean(low_band_f32 * low_band_f32) + 1e-12))
            mid_rms = float(np.sqrt(np.mean(mid_band * mid_band) + 1e-12))
            ratio = low_rms / (mid_rms + 1e-6)
            if low_rms > 0.004 and ratio > 1.45:
                eff = 0.65 + 0.35 * float(np.clip(strength / 100.0, 0.0, 1.0))
                min_g = 10.0 ** ((-14.0 * eff) / 20.0)
                target_g = max(min_g, (1.45 / ratio) ** 1.35)
            else:
                target_g = 1.0

            coeff = 0.85 if target_g < self._pop_gain else 0.30
            new_g = self._pop_gain + coeff * (target_g - self._pop_gain)
            ramp = np.linspace(self._pop_gain, new_g, FRAME_SIZE, dtype=np.float32)
            self._pop_gain = float(new_g)
            y = y - (1.0 - ramp) * low_band_f32
        elif abs(1.0 - self._pop_gain) > 1e-4:
            new_g = self._pop_gain + 0.30 * (1.0 - self._pop_gain)
            ramp = np.linspace(self._pop_gain, new_g, FRAME_SIZE, dtype=np.float32)
            self._pop_gain = float(new_g)
            y = y - (1.0 - ramp) * low_band_f32
        else:
            self._pop_gain = 1.0

        return y.astype(np.float32, copy=False)


class EchoDereverbProcessor:
    """Zero-aliasing 2048-pt FFT decay-only dereverberation + smooth Silero VAD tail gate."""

    WIN_LEN = 1024
    N_FFT = 2048  # 2x zero-padding eliminates circular convolution aliasing/ringing
    HOP = FRAME_SIZE  # 512 samples -> 50% overlap

    def __init__(self) -> None:
        self._win = np.sqrt(hann(self.WIN_LEN, sym=False)).astype(np.float32)
        self._in_prev = np.zeros(self.HOP, dtype=np.float32)
        self._ola_tail = np.zeros(self.HOP, dtype=np.float32)
        self._dry_delay = np.zeros(self.HOP, dtype=np.float32)

        n_bins = self.N_FFT // 2 + 1
        # 6-frame (~64 ms) delayed PSD avoids attenuating direct speech or sustained vowels
        self._psd_history: deque[np.ndarray] = deque(
            [np.zeros(n_bins, dtype=np.float32) for _ in range(6)], maxlen=6
        )
        self._reverb_psd = np.zeros(n_bins, dtype=np.float32)
        self._peak_psd = np.zeros(n_bins, dtype=np.float32)
        self._prev_spec_gain = np.ones(n_bins, dtype=np.float32)

        self._gate_gain = 1.0
        self._prev_blend = 0.0

    def reset(self) -> None:
        self._in_prev.fill(0.0)
        self._ola_tail.fill(0.0)
        self._dry_delay.fill(0.0)
        for arr in self._psd_history:
            arr.fill(0.0)
        self._reverb_psd.fill(0.0)
        self._peak_psd.fill(0.0)
        self._prev_spec_gain.fill(1.0)
        self._gate_gain = 1.0
        self._prev_blend = 0.0

    def process(
        self,
        frame: np.ndarray,
        enabled: bool,
        strength: float,
        ai_tail_gate: bool,
        speech_prob: float,
    ) -> np.ndarray:
        dry_aligned = self._dry_delay.copy()
        self._dry_delay[:] = frame

        # Always maintain input history so enabling mid-stream is seamless
        block = np.concatenate([self._in_prev, frame])
        self._in_prev[:] = frame

        s_norm = float(np.clip(strength / 100.0, 0.0, 1.0)) if enabled else 0.0

        # Zero-padded 2048-pt FFT prevents circular wrap-around distortion
        padded = np.zeros(self.N_FFT, dtype=np.float32)
        padded[: self.WIN_LEN] = block * self._win
        spec = np.fft.rfft(padded)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

        delayed_psd = self._psd_history[0]
        self._psd_history.append(mag2)
        self._reverb_psd = 0.88 * self._reverb_psd + 0.12 * delayed_psd
        # Fast-attack, moderate-decay peak envelope per bin to distinguish sustained vowels from reverb decay
        self._peak_psd = np.maximum(mag2, 0.86 * self._peak_psd)

        if s_norm > 0.01:
            # Vowel-protection rule: only dereverb bins that are decaying below recent peak energy
            decay_mask = np.clip(1.0 - mag2 / (0.65 * self._peak_psd + 1e-10), 0.0, 1.0)
            alpha = 0.60 * s_norm * decay_mask
            min_gain = 0.45 + 0.40 * (1.0 - s_norm)

            raw_gain = (mag2 - alpha * self._reverb_psd) / (mag2 + 1e-10)
            raw_gain = np.clip(raw_gain, min_gain, 1.0)

            # Frequency + temporal smoothing prevents musical noise
            bin_smooth = raw_gain.copy()
            bin_smooth[1:-1] = 0.25 * raw_gain[:-2] + 0.50 * raw_gain[1:-1] + 0.25 * raw_gain[2:]
            spec_gain = 0.60 * self._prev_spec_gain + 0.40 * bin_smooth
            self._prev_spec_gain = spec_gain
        else:
            spec_gain = np.ones_like(self._prev_spec_gain)
            self._prev_spec_gain = 0.7 * self._prev_spec_gain + 0.3

        spec_clean = spec * spec_gain
        time_full = np.fft.irfft(spec_clean, n=self.N_FFT).astype(np.float32)
        time_block = time_full[: self.WIN_LEN] * self._win

        wet = self._ola_tail + time_block[: self.HOP]
        self._ola_tail = time_block[self.HOP :]

        # Smooth Silero VAD AI tail gate: only softens lingering room tail during pauses
        if enabled and ai_tail_gate and s_norm > 0.01:
            floor = 10.0 ** ((-12.0 * s_norm) / 20.0)
            target_gate = 1.0 if speech_prob >= 0.35 else floor
            if target_gate > self._gate_gain:
                coeff = 1.0 - np.exp(-self.HOP / (0.005 * SAMPLE_RATE))
            else:
                coeff = 1.0 - np.exp(-self.HOP / (0.220 * SAMPLE_RATE))
            new_gate = self._gate_gain + coeff * (target_gate - self._gate_gain)
            gate_ramp = np.linspace(self._gate_gain, new_gate, self.HOP, dtype=np.float32)
            self._gate_gain = float(new_gate)
            wet = wet * gate_ramp
        else:
            self._gate_gain = 1.0

        target_blend = s_norm if enabled else 0.0
        if abs(target_blend - self._prev_blend) > 1e-4:
            blend = np.linspace(self._prev_blend, target_blend, self.HOP, dtype=np.float32)
            out = (1.0 - blend) * dry_aligned + blend * wet
        else:
            out = wet if target_blend > 0.0 else dry_aligned
        self._prev_blend = target_blend
        return out.astype(np.float32, copy=False)


class VoiceClarityProcessor:
    """Zero-phase-cancellation series studio parametric EQ + adaptive AI trim."""

    def __init__(self) -> None:
        self._mud_300 = PeakFilter(cutoff_frequency_hz=300.0, q=1.2, gain_db=0.0)
        self._nasal_720 = PeakFilter(cutoff_frequency_hz=720.0, q=1.5, gain_db=0.0)
        self._pres_3k = PeakFilter(cutoff_frequency_hz=3000.0, q=0.9, gain_db=0.0)
        self._air_8k5 = HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=0.0, q=0.7)

        self._smooth_scale = 0.0
        self._smooth_canned = 0.0
        self._adaptive_trim_db = 0.0
        self._spectral_ratio_ema = 0.45

    def reset(self) -> None:
        for flt in (self._mud_300, self._nasal_720, self._pres_3k, self._air_8k5):
            flt.reset()
        self._smooth_scale = 0.0
        self._smooth_canned = 0.0
        self._adaptive_trim_db = 0.0
        self._spectral_ratio_ema = 0.45

    def process(
        self,
        frame: np.ndarray,
        enabled: bool,
        strength: float,
        anti_canned: bool,
        adaptive_ai: bool,
        speech_prob: float,
    ) -> np.ndarray:
        target_scale = float(np.clip(strength / 100.0, 0.0, 1.0)) if enabled else 0.0
        target_canned = target_scale if anti_canned else 0.0

        # Smooth ~25 ms parameter interpolation prevents slider/toggle clicks without parallel phasing
        alpha = 1.0 - np.exp(-FRAME_SIZE / (0.025 * SAMPLE_RATE))
        self._smooth_scale += alpha * (target_scale - self._smooth_scale)
        self._smooth_canned += alpha * (target_canned - self._smooth_canned)

        # Adaptive AI tracks low-mid vs presence ratio during active speech (tau ~ 600 ms)
        if enabled and adaptive_ai and speech_prob > 0.55:
            spec = np.abs(np.fft.rfft(frame))
            low_mid = float(np.mean(spec[2:6]) + 1e-6)
            presence = float(np.mean(spec[26:85]) + 1e-6)
            ratio = presence / low_mid
            self._spectral_ratio_ema = 0.96 * self._spectral_ratio_ema + 0.04 * ratio
            target_trim = float(np.clip((0.45 - self._spectral_ratio_ema) * 3.5, -1.5, 1.5))
            adapt_alpha = 1.0 - np.exp(-FRAME_SIZE / (0.600 * SAMPLE_RATE))
            self._adaptive_trim_db += adapt_alpha * (target_trim - self._adaptive_trim_db)
        elif not enabled or not adaptive_ai:
            self._adaptive_trim_db *= 0.95

        self._mud_300.gain_db = -4.0 * self._smooth_canned
        self._nasal_720.gain_db = -1.8 * self._smooth_canned
        self._pres_3k.gain_db = 4.2 * self._smooth_scale + 0.7 * self._adaptive_trim_db * self._smooth_scale
        self._air_8k5.gain_db = 3.2 * self._smooth_scale + 0.5 * self._adaptive_trim_db * self._smooth_scale

        x = frame.reshape(1, -1)
        x = self._mud_300.process(x, SAMPLE_RATE, reset=False)
        x = self._nasal_720.process(x, SAMPLE_RATE, reset=False)
        x = self._pres_3k.process(x, SAMPLE_RATE, reset=False)
        x = self._air_8k5.process(x, SAMPLE_RATE, reset=False)
        return x.reshape(-1).astype(np.float32, copy=False)


class VoiceEnhancementProcessor:
    """Broadcast studio chain: tube harmonic warmth, dual-stage serial compressor, and dynamic de-esser."""

    def __init__(self) -> None:
        self._warmth_filter = LowShelfFilter(cutoff_frequency_hz=150.0, gain_db=0.0, q=0.7)
        self._warm_band_sos = butter(2, [100.0, 4200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        self._warm_band_zi = sosfilt_zi(self._warm_band_sos) * 0.0
        self._warm_dc_sos = butter(2, 90.0, btype="high", fs=SAMPLE_RATE, output="sos")
        self._warm_dc_zi = sosfilt_zi(self._warm_dc_sos) * 0.0

        # Dual-stage serial compression: fast 1176-style peak catcher + smooth LA-2A-style leveler
        self._peak_comp = Compressor(
            threshold_db=-14.0,
            ratio=1.0,
            attack_ms=3.0,
            release_ms=60.0,
        )
        self._level_comp = Compressor(
            threshold_db=-24.0,
            ratio=1.0,
            attack_ms=22.0,
            release_ms=180.0,
        )

        self._sibilant_sos = butter(2, [5500.0, 9500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        self._sibilant_zi = sosfilt_zi(self._sibilant_sos) * 0.0
        self._deess_gain = 1.0
        self._smooth_scale = 0.0
        self._smooth_warmth = 0.0
        self._smooth_comp = 0.0

    def reset(self) -> None:
        self._warmth_filter.reset()
        self._warm_band_zi = sosfilt_zi(self._warm_band_sos) * 0.0
        self._warm_dc_zi = sosfilt_zi(self._warm_dc_sos) * 0.0
        self._peak_comp.reset()
        self._level_comp.reset()
        self._sibilant_zi = sosfilt_zi(self._sibilant_sos) * 0.0
        self._deess_gain = 1.0
        self._smooth_scale = 0.0
        self._smooth_warmth = 0.0
        self._smooth_comp = 0.0

    def process(
        self,
        frame: np.ndarray,
        enabled: bool,
        strength: float,
        warmth: bool,
        compressor: bool,
        de_esser: bool,
    ) -> np.ndarray:
        target_scale = float(np.clip(strength / 100.0, 0.0, 1.0)) if enabled else 0.0
        alpha = 1.0 - np.exp(-FRAME_SIZE / (0.025 * SAMPLE_RATE))
        self._smooth_scale += alpha * (target_scale - self._smooth_scale)
        self._smooth_warmth += alpha * ((target_scale if warmth else 0.0) - self._smooth_warmth)
        self._smooth_comp += alpha * ((target_scale if compressor else 0.0) - self._smooth_comp)

        # 1. Analog tube harmonic warmth (Low-Shelf + band-limited parallel asymmetric tanh saturation)
        self._warmth_filter.gain_db = 2.2 * self._smooth_warmth
        x = frame.reshape(1, -1)
        x = self._warmth_filter.process(x, SAMPLE_RATE, reset=False)
        y_warm = x.reshape(-1).astype(np.float32, copy=False)

        warm_band, self._warm_band_zi = sosfilt(self._warm_band_sos, y_warm, zi=self._warm_band_zi)
        warm_band = warm_band.astype(np.float32, copy=False)
        if self._smooth_warmth > 1e-4:
            drive = 1.0 + 2.2 * self._smooth_warmth
            bias = 0.14 * self._smooth_warmth
            tb = float(np.tanh(bias))
            slope = drive * (1.0 - tb * tb)
            sat_norm = (np.tanh(drive * warm_band + bias) - tb) / slope
            harm_delta = (sat_norm - warm_band).astype(np.float32, copy=False)
            harm_clean, self._warm_dc_zi = sosfilt(self._warm_dc_sos, harm_delta, zi=self._warm_dc_zi)
            y_warm = y_warm + (0.55 * self._smooth_warmth) * harm_clean.astype(np.float32, copy=False)
        else:
            _, self._warm_dc_zi = sosfilt(
                self._warm_dc_sos, np.zeros(FRAME_SIZE, dtype=np.float32), zi=self._warm_dc_zi
            )

        # 2. Dual-stage serial compression (fast peak catcher -> smooth optical leveler)
        self._peak_comp.ratio = 1.0 + 3.0 * self._smooth_comp
        self._level_comp.ratio = 1.0 + 1.2 * self._smooth_comp
        x_comp = y_warm.reshape(1, -1)
        x_comp = self._peak_comp.process(x_comp, SAMPLE_RATE, reset=False)
        x_comp = self._level_comp.process(x_comp, SAMPLE_RATE, reset=False)
        y = x_comp.reshape(-1).astype(np.float32, copy=False)

        # Proportional clean makeup gain (+1.8 dB at 100% compressor)
        if self._smooth_comp > 1e-4:
            y = y * (10.0 ** ((1.8 * self._smooth_comp) / 20.0))

        # 3. Refined dynamic de-esser (5.5-9.5 kHz, sensitive enough for dynamic mics before AGC)
        sib_band, self._sibilant_zi = sosfilt(self._sibilant_sos, y, zi=self._sibilant_zi)
        if enabled and de_esser and self._smooth_scale > 0.01:
            sib_rms = float(np.sqrt(np.mean(sib_band * sib_band) + 1e-12))
            total_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            sib_ratio = sib_rms / (total_rms + 1e-6)
            if sib_rms > 0.006 and sib_ratio > 0.24:
                min_g = 10.0 ** ((-6.5 * self._smooth_scale) / 20.0)
                target_g = max(min_g, (0.24 / sib_ratio) ** 1.15)
            else:
                target_g = 1.0
            coeff = 0.55 if target_g < self._deess_gain else 0.18
            new_g = self._deess_gain + coeff * (target_g - self._deess_gain)
            ramp = np.linspace(self._deess_gain, new_g, FRAME_SIZE, dtype=np.float32)
            self._deess_gain = float(new_g)
            y = y - (1.0 - ramp) * sib_band.astype(np.float32, copy=False)
        elif abs(1.0 - self._deess_gain) > 1e-4:
            new_g = self._deess_gain + 0.25 * (1.0 - self._deess_gain)
            ramp = np.linspace(self._deess_gain, new_g, FRAME_SIZE, dtype=np.float32)
            self._deess_gain = float(new_g)
            y = y - (1.0 - ramp) * sib_band.astype(np.float32, copy=False)
        else:
            self._deess_gain = 1.0

        return y.astype(np.float32, copy=False)


class SmartGainLimiterProcessor:
    """Split Pre-AI Preamp + Silero-VAD Auto-Gain + Look-Ahead Clip Guard."""

    MAX_PRE_GAIN_DB = 12.0

    def __init__(self) -> None:
        self._limiter = Limiter(threshold_db=-1.0, release_ms=80.0)
        self._prev_pre_gain = 1.0
        self._prev_post_gain = 1.0
        self.auto_gain_db = 0.0
        self._last_pre_gain_db = 0.0

    def reset(self) -> None:
        self._limiter.reset()
        self._prev_pre_gain = 1.0
        self._prev_post_gain = 1.0
        self.auto_gain_db = 0.0
        self._last_pre_gain_db = 0.0

    def apply_pre_gain(self, frame: np.ndarray, enabled: bool, gain_db: float) -> np.ndarray:
        """Apply up to +12 dB clean preamp before DeepFilterNet3 so quiet mics feed optimal levels."""
        if not enabled:
            target_pre_db = 0.0
        else:
            target_pre_db = float(np.clip(gain_db, 0.0, self.MAX_PRE_GAIN_DB))
            peak = float(np.max(np.abs(frame)) + 1e-9)
            # Keep pre-AI peaks safely below 0.65 (-3.7 dBFS) to avoid overdriving the neural model
            max_safe_db = 20.0 * float(np.log10(0.65 / peak))
            target_pre_db = min(target_pre_db, max(0.0, max_safe_db))

        self._last_pre_gain_db = target_pre_db
        target_lin = 10.0 ** (target_pre_db / 20.0)
        if abs(target_lin - self._prev_pre_gain) > 1e-4:
            ramp = np.linspace(self._prev_pre_gain, target_lin, FRAME_SIZE, dtype=np.float32)
            out = frame * ramp
        else:
            out = frame * target_lin
        self._prev_pre_gain = float(target_lin)
        return out.astype(np.float32, copy=False)

    def process(
        self,
        frame: np.ndarray,
        enabled: bool,
        gain_db: float,
        auto_gain: bool,
        target_dbfs: float,
        limiter: bool,
        speech_prob: float,
    ) -> np.ndarray:
        if not enabled:
            self.auto_gain_db *= 0.9
            target_gain = 1.0
        else:
            rem_manual_db = float(np.clip(gain_db - self._last_pre_gain_db, -6.0, 24.0))
            if auto_gain:
                manual_lin = 10.0 ** (rem_manual_db / 20.0)
                rms = float(np.sqrt(np.mean((frame * manual_lin) ** 2) + 1e-12))
                rms_dbfs = 20.0 * float(np.log10(rms + 1e-9))
                if speech_prob > 0.60 and rms_dbfs > -50.0:
                    needed_db = float(np.clip(target_dbfs - rms_dbfs, -6.0, 14.0))
                    # Smooth 180 ms attack / 500 ms release avoids pumping on syllables
                    tau = 0.18 if needed_db < self.auto_gain_db else 0.50
                    coeff = 1.0 - np.exp(-FRAME_SIZE / (tau * SAMPLE_RATE))
                    self.auto_gain_db = self.auto_gain_db + coeff * (needed_db - self.auto_gain_db)
            else:
                self.auto_gain_db *= 0.85
                if abs(self.auto_gain_db) < 0.05:
                    self.auto_gain_db = 0.0

            total_post_db = float(np.clip(rem_manual_db + self.auto_gain_db, -12.0, 24.0))
            target_gain = 10.0 ** (total_post_db / 20.0)

        if abs(target_gain - self._prev_post_gain) > 1e-4:
            ramp = np.linspace(self._prev_post_gain, target_gain, FRAME_SIZE, dtype=np.float32)
            out = frame * ramp
        else:
            out = frame * target_gain
        self._prev_post_gain = float(target_gain)

        if enabled and limiter:
            out = self._limiter.process(out.reshape(1, -1), SAMPLE_RATE, reset=False).reshape(-1)
            out = np.clip(out, -0.99, 0.99)
        else:
            out = np.clip(out, -1.0, 1.0)

        return np.nan_to_num(out, nan=0.0, posinf=0.99, neginf=-0.99).astype(np.float32, copy=False)
