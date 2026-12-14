"""Tests for the 48 kHz AI + Studio DSP voice enhancement pipeline."""
from __future__ import annotations

import copy
import io
import time
import wave

import numpy as np
from scipy.signal import butter, sosfilt

from app.audio.pipeline import AudioPipeline
from app.config import FRAME_SIZE, SAMPLE_RATE, default_config


def _make_bypass_cfg() -> dict:
    cfg = default_config()
    cfg["processing_enabled"] = True
    for mod in cfg["modules"].values():
        mod["enabled"] = False
    return cfg


def _synth_voice(duration_sec: float = 1.5, amp: float = 0.2) -> np.ndarray:
    n = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Fundamental 140 Hz + speech harmonics up to 4.5 kHz, amplitude-modulated like syllables
    sig = (
        0.55 * np.sin(2 * np.pi * 140 * t)
        + 0.35 * np.sin(2 * np.pi * 280 * t)
        + 0.25 * np.sin(2 * np.pi * 700 * t)
        + 0.20 * np.sin(2 * np.pi * 2400 * t)
        + 0.15 * np.sin(2 * np.pi * 3800 * t)
    )
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.2 * t)
    return (amp * sig * env).astype(np.float32)


def _run_frames(pipe: AudioPipeline, signal: np.ndarray) -> np.ndarray:
    n_frames = len(signal) // FRAME_SIZE
    out = []
    for i in range(n_frames):
        chunk = signal[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
        out.append(pipe.process_frame(chunk))
    return np.concatenate(out)


def test_noise_suppression_improves_snr() -> None:
    cfg = _make_bypass_cfg()
    cfg["modules"]["noise_suppression"] = {"enabled": True, "strength": 95}
    pipe = AudioPipeline(cfg)

    rng = np.random.default_rng(42)
    # 0.6s pure noise then 1.0s voice + noise
    noise_only = rng.normal(0.0, 0.04, int(SAMPLE_RATE * 0.6)).astype(np.float32)
    voice = _synth_voice(1.0, amp=0.22) + rng.normal(0.0, 0.04, int(SAMPLE_RATE * 1.0)).astype(np.float32)
    full = np.concatenate([noise_only, voice])

    out = _run_frames(pipe, full)
    # Measure tail of noise-only segment (after initial convergence) vs input noise RMS
    in_noise_rms = float(np.sqrt(np.mean(noise_only[int(SAMPLE_RATE * 0.25) :] ** 2)))
    out_noise_rms = float(np.sqrt(np.mean(out[int(SAMPLE_RATE * 0.25) : int(SAMPLE_RATE * 0.55)] ** 2)))
    assert out_noise_rms < in_noise_rms * 0.45


def test_ai_denoiser_dry_wet_phase_alignment() -> None:
    from app.audio.ai_denoiser import AIDenoiser

    voice = _synth_voice(1.2, amp=0.25)
    n_frames = len(voice) // FRAME_SIZE
    for strength in (50.0, 75.0):
        dn = AIDenoiser("cpu")
        out = np.concatenate(
            [dn.process(voice[i * FRAME_SIZE : (i + 1) * FRAME_SIZE], True, strength) for i in range(n_frames)]
        )
        # Skip initial 6 frames; verify exact 1536-sample lag correlation > 0.90 (and far above old 512-lag)
        lag = FRAME_SIZE * 3
        a = voice[FRAME_SIZE * 6 : n_frames * FRAME_SIZE - lag]
        b = out[FRAME_SIZE * 6 + lag : n_frames * FRAME_SIZE]
        corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        assert corr > 0.90, f"Phase mismatch at strength={strength}: corr={corr:.4f}"


def test_echo_cancellation_reduces_reverb_tail() -> None:
    cfg = _make_bypass_cfg()
    cfg["modules"]["echo_cancellation"] = {"enabled": True, "strength": 90, "ai_tail_gate": True}
    pipe = AudioPipeline(cfg)

    speech = _synth_voice(0.8, amp=0.25)
    silence = np.zeros(int(SAMPLE_RATE * 0.8), dtype=np.float32)
    dry = np.concatenate([speech, silence])

    # Create synthetic exponential room reverb tail extending past 0.8s into [0.85s .. 1.15s]
    reverb = dry.copy()
    delays = [
        int(0.05 * SAMPLE_RATE),
        int(0.11 * SAMPLE_RATE),
        int(0.22 * SAMPLE_RATE),
        int(0.32 * SAMPLE_RATE),
    ]
    gains = [0.45, 0.35, 0.25, 0.18]
    for d, g in zip(delays, gains):
        shifted = np.pad(dry, (d, 0))[: len(dry)]
        reverb += g * shifted

    out = _run_frames(pipe, reverb)
    # Check reverb tail during the post-speech tail window [0.88s .. 1.14s]
    s0, s1 = int(SAMPLE_RATE * 0.88), int(SAMPLE_RATE * 1.14)
    in_tail_rms = float(np.sqrt(np.mean(reverb[s0:s1] ** 2)))
    out_tail_rms = float(np.sqrt(np.mean(out[s0:s1] ** 2)))
    assert in_tail_rms > 0.01
    assert out_tail_rms < in_tail_rms * 0.6


def test_voice_clarity_boosts_presence_and_cuts_mud() -> None:
    cfg = _make_bypass_cfg()
    cfg["modules"]["voice_clarity"] = {
        "enabled": True,
        "strength": 90,
        "anti_canned": True,
        "adaptive_ai": False,
    }
    pipe = AudioPipeline(cfg)

    rng = np.random.default_rng(7)
    raw = rng.normal(0.0, 0.08, int(SAMPLE_RATE * 1.0)).astype(np.float32)
    # Muffle it with a low-pass filter at 1200 Hz like a dark/canned mic
    lp = butter(2, 1200.0, btype="low", fs=SAMPLE_RATE, output="sos")
    muffled = sosfilt(lp, raw).astype(np.float32)

    out = _run_frames(pipe, muffled)
    # Compare spectral energy in 300 Hz mud band vs 2.5-6 kHz presence band
    tail_in = muffled[SAMPLE_RATE // 2 :]
    tail_out = out[SAMPLE_RATE // 2 : len(muffled)]
    n = min(len(tail_in), len(tail_out))
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    spec_in = np.abs(np.fft.rfft(tail_in[:n]))
    spec_out = np.abs(np.fft.rfft(tail_out[:n]))

    mud_mask = (freqs >= 240) & (freqs <= 380)
    pres_mask = (freqs >= 2500) & (freqs <= 6000)

    mud_in = float(np.mean(spec_in[mud_mask]))
    mud_out = float(np.mean(spec_out[mud_mask]))
    pres_in = float(np.mean(spec_in[pres_mask]))
    pres_out = float(np.mean(spec_out[pres_mask]))

    assert mud_out < mud_in
    assert pres_out > pres_in * 1.25


def test_gain_boost_lifts_quiet_speech_and_limiter_prevents_clipping() -> None:
    cfg = _make_bypass_cfg()
    cfg["modules"]["gain_boost"] = {
        "enabled": True,
        "gain_db": 18.0,
        "auto_gain": False,
        "target_dbfs": -14.0,
        "limiter": True,
    }
    pipe = AudioPipeline(cfg)

    quiet = _synth_voice(0.5, amp=0.02)
    out_quiet = _run_frames(pipe, quiet)
    in_rms = float(np.sqrt(np.mean(quiet[: len(out_quiet)] ** 2)))
    out_rms = float(np.sqrt(np.mean(out_quiet[FRAME_SIZE * 4 :] ** 2)))
    assert out_rms > in_rms * 4.0

    # Sudden loud burst must never clip beyond 0.99
    loud = _synth_voice(0.5, amp=0.95)
    out_loud = _run_frames(pipe, loud)
    assert float(np.max(np.abs(out_loud))) <= 0.995


def test_midstream_toggling_and_realtime_performance() -> None:
    cfg = default_config()
    pipe = AudioPipeline(cfg)
    frame = _synth_voice(0.02, amp=0.15)[:FRAME_SIZE]

    # Warmup
    for _ in range(60):
        y = pipe.process_frame(frame)
        assert np.all(np.isfinite(y))

    # Toggle modules mid-stream
    for i in range(40):
        mod_cfg = copy.deepcopy(cfg)
        mod_cfg["processing_enabled"] = (i % 5) != 0
        mod_cfg["modules"]["noise_suppression"]["enabled"] = (i % 2) == 0
        mod_cfg["modules"]["echo_cancellation"]["enabled"] = (i % 3) == 0
        mod_cfg["modules"]["voice_clarity"]["enabled"] = (i % 2) == 1
        mod_cfg["modules"]["voice_enhancement"]["enabled"] = (i % 4) != 0
        pipe.update_config(mod_cfg)
        y = pipe.process_frame(frame)
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) <= 1.0

    # Sustained 200-frame RTF benchmark (10.67 ms real-time budget per frame)
    pipe.update_config(cfg)
    t0 = time.perf_counter()
    for _ in range(200):
        _ = pipe.process_frame(frame)
    avg_ms = (time.perf_counter() - t0) / 200.0 * 1000.0
    assert avg_ms < 8.0, f"Pipeline too slow for real-time: {avg_ms:.2f} ms/frame"


def _feed_ab_frames(engine, signal: np.ndarray) -> dict:
    n_frames = len(signal) // FRAME_SIZE
    for i in range(n_frames):
        raw_chunk = signal[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
        proc_chunk = engine.pipeline.process_frame(raw_chunk)
        engine._record_ab_if_active(raw_chunk, engine.pipeline.last_raw_aligned, proc_chunk)
    deadline = time.time() + 5.0
    while time.time() < deadline:
        st = engine.get_ab_status()
        if st["ready"]:
            return st
        time.sleep(0.02)
    return engine.get_ab_status()


def _decode_wav_samples(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def test_ab_recording_enhances_even_when_master_bypass_active() -> None:
    from app.audio.engine import AudioEngine

    cfg = default_config()
    cfg["processing_enabled"] = False
    cfg["modules"]["gain_boost"]["enabled"] = True
    cfg["modules"]["gain_boost"]["gain_db"] = 8.0
    cfg["modules"]["gain_boost"]["auto_gain"] = True
    engine = AudioEngine(cfg)

    quiet_speech = _synth_voice(1.1, amp=0.03)
    engine.start_ab_recording(duration_sec=1.0)
    status = _feed_ab_frames(engine, quiet_speech)

    assert status["ready"] is True
    assert status["bypass_active_during_test"] is True
    assert status["raw_rms_db"] is not None
    assert status["proc_rms_db"] is not None
    assert status["proc_rms_db"] > status["raw_rms_db"] + 6.0

    raw_pcm = _decode_wav_samples(engine.get_ab_wav("raw"))
    proc_pcm = _decode_wav_samples(engine.get_ab_wav("processed"))
    assert len(raw_pcm) == len(proc_pcm) == SAMPLE_RATE
    assert not np.array_equal(raw_pcm, proc_pcm)


def test_ab_recording_normal_mode_aligned_and_enhanced() -> None:
    from app.audio.engine import AudioEngine

    cfg = default_config()
    cfg["processing_enabled"] = True
    cfg["modules"]["gain_boost"]["enabled"] = True
    cfg["modules"]["gain_boost"]["gain_db"] = 8.0
    cfg["modules"]["gain_boost"]["auto_gain"] = True
    engine = AudioEngine(cfg)

    quiet_speech = _synth_voice(1.1, amp=0.03)
    engine.start_ab_recording(duration_sec=1.0)
    status = _feed_ab_frames(engine, quiet_speech)

    assert status["ready"] is True
    assert status["bypass_active_during_test"] is False
    assert status["raw_rms_db"] is not None
    assert status["proc_rms_db"] is not None
    assert status["proc_rms_db"] > status["raw_rms_db"] + 6.0

    raw_pcm = _decode_wav_samples(engine.get_ab_wav("raw"))
    proc_pcm = _decode_wav_samples(engine.get_ab_wav("processed"))
    assert len(raw_pcm) == len(proc_pcm) == SAMPLE_RATE
    assert not np.array_equal(raw_pcm, proc_pcm)


def _run_enhancer_frames(
    proc,
    signal: np.ndarray,
    *,
    enabled: bool = True,
    strength: float = 100.0,
    warmth: bool = False,
    compressor: bool = False,
    de_esser: bool = False,
) -> np.ndarray:
    n_frames = len(signal) // FRAME_SIZE
    out = []
    for i in range(n_frames):
        chunk = signal[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
        out.append(
            proc.process(
                chunk,
                enabled=enabled,
                strength=strength,
                warmth=warmth,
                compressor=compressor,
                de_esser=de_esser,
            )
        )
    return np.concatenate(out)


def test_voice_enhancement_warmth_adds_subtle_harmonics_without_dc() -> None:
    from app.audio.dsp_modules import VoiceEnhancementProcessor

    proc = VoiceEnhancementProcessor()
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sine_300 = (0.15 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)

    out = _run_enhancer_frames(proc, sine_300, warmth=True)
    tail = out[n // 2 :]
    assert abs(float(np.mean(tail))) < 1e-3

    win = np.hanning(len(tail)).astype(np.float32)
    spec = np.abs(np.fft.rfft(tail * win))
    freqs = np.fft.rfftfreq(len(tail), 1.0 / SAMPLE_RATE)

    def band_peak(f0: float) -> float:
        mask = (freqs >= f0 - 15.0) & (freqs <= f0 + 15.0)
        return float(np.max(spec[mask]))

    f1 = band_peak(300.0)
    f2 = band_peak(600.0)
    f3 = band_peak(900.0)
    harm_ratio = (f2 + f3) / (f1 + 1e-9)
    assert 0.003 < harm_ratio < 0.10, f"Unexpected harmonic ratio: {harm_ratio:.5f}"


def test_voice_enhancement_dual_compressor_tames_peaks_and_levels() -> None:
    from app.audio.dsp_modules import VoiceEnhancementProcessor

    proc = VoiceEnhancementProcessor()
    quiet = _synth_voice(0.5, amp=0.05)
    loud = _synth_voice(0.5, amp=0.55)
    full = np.concatenate([quiet, loud])

    out = _run_enhancer_frames(proc, full, compressor=True)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0

    # Measure steady-state halves of quiet and loud segments
    q_s0, q_s1 = int(0.15 * SAMPLE_RATE), int(0.45 * SAMPLE_RATE)
    l_s0, l_s1 = int(0.65 * SAMPLE_RATE), int(0.95 * SAMPLE_RATE)

    in_q_rms = float(np.sqrt(np.mean(full[q_s0:q_s1] ** 2)))
    in_l_rms = float(np.sqrt(np.mean(full[l_s0:l_s1] ** 2)))
    out_q_rms = float(np.sqrt(np.mean(out[q_s0:q_s1] ** 2)))
    out_l_rms = float(np.sqrt(np.mean(out[l_s0:l_s1] ** 2)))

    in_ratio = in_l_rms / (in_q_rms + 1e-9)
    out_ratio = out_l_rms / (out_q_rms + 1e-9)
    assert out_ratio < in_ratio * 0.80, f"Compression ratio insufficient: in={in_ratio:.2f} out={out_ratio:.2f}"


def test_voice_enhancement_deesser_attenuates_sibilance_even_at_quiet_levels() -> None:
    from app.audio.dsp_modules import VoiceEnhancementProcessor

    n = int(0.6 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sibilant = (0.025 * np.sin(2 * np.pi * 7000.0 * t) + 0.015 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)

    proc_sib = VoiceEnhancementProcessor()
    out_sib = _run_enhancer_frames(proc_sib, sibilant, de_esser=True)

    tail_in = sibilant[n // 2 : len(out_sib)]
    tail_out = out_sib[n // 2 :]
    freqs = np.fft.rfftfreq(len(tail_out), 1.0 / SAMPLE_RATE)
    spec_in = np.abs(np.fft.rfft(tail_in))
    spec_out = np.abs(np.fft.rfft(tail_out))
    sib_mask = (freqs >= 6500.0) & (freqs <= 7500.0)

    in_sib_energy = float(np.sqrt(np.mean(spec_in[sib_mask] ** 2)))
    out_sib_energy = float(np.sqrt(np.mean(spec_out[sib_mask] ** 2)))
    assert out_sib_energy < in_sib_energy * 0.80, (
        f"De-esser failed on quiet sibilance: in={in_sib_energy:.2f}, out={out_sib_energy:.2f}"
    )

    clean_vowel = (0.06 * np.sin(2 * np.pi * 300.0 * t) + 0.04 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    proc_clean = VoiceEnhancementProcessor()
    out_clean = _run_enhancer_frames(proc_clean, clean_vowel, de_esser=True)
    in_rms = float(np.sqrt(np.mean(clean_vowel[n // 2 : len(out_clean)] ** 2)))
    out_rms = float(np.sqrt(np.mean(out_clean[n // 2 :] ** 2)))
    assert out_rms > in_rms * 0.95


def test_de_plosive_suppresses_pop_burst_without_thinning_voice() -> None:
    from app.audio.dsp_modules import DePlosiveProcessor

    # 1. Simulated low-frequency wind/plosive burst ("p" / "b")
    n_pop = int(0.5 * SAMPLE_RATE)
    t_pop = np.arange(n_pop, dtype=np.float32) / SAMPLE_RATE
    pop_burst = (0.12 * np.sin(2 * np.pi * 95.0 * t_pop) + 0.08 * np.sin(2 * np.pi * 130.0 * t_pop)).astype(np.float32)

    proc_pop = DePlosiveProcessor()
    n_frames_pop = n_pop // FRAME_SIZE
    out_pop = np.concatenate(
        [
            proc_pop.process(pop_burst[i * FRAME_SIZE : (i + 1) * FRAME_SIZE], enabled=True, strength=75.0)
            for i in range(n_frames_pop)
        ]
    )
    in_pop_rms = float(np.sqrt(np.mean(pop_burst[n_pop // 2 : len(out_pop)] ** 2)))
    out_pop_rms = float(np.sqrt(np.mean(out_pop[n_pop // 2 :] ** 2)))
    assert out_pop_rms < in_pop_rms * 0.55, f"De-plosive did not attenuate pop: in={in_pop_rms:.4f} out={out_pop_rms:.4f}"

    # 2. Normal speech stays full-bodied
    voice = _synth_voice(0.8, amp=0.15)
    proc_voice = DePlosiveProcessor()
    n_frames_voice = len(voice) // FRAME_SIZE
    out_voice = np.concatenate(
        [
            proc_voice.process(voice[i * FRAME_SIZE : (i + 1) * FRAME_SIZE], enabled=True, strength=75.0)
            for i in range(n_frames_voice)
        ]
    )
    in_voice_rms = float(np.sqrt(np.mean(voice[len(voice) // 2 : len(out_voice)] ** 2)))
    out_voice_rms = float(np.sqrt(np.mean(out_voice[len(voice) // 2 :] ** 2)))
    assert out_voice_rms > in_voice_rms * 0.85, (
        f"De-plosive thinned normal voice too much: in={in_voice_rms:.4f} out={out_voice_rms:.4f}"
    )

    # 3. Pipeline integration: 105 Hz plosive burst is strongly reduced when de_plosive=True vs False
    n_pipe = int(0.5 * SAMPLE_RATE)
    t_pipe = np.arange(n_pipe, dtype=np.float32) / SAMPLE_RATE
    burst_105 = (0.14 * np.sin(2 * np.pi * 105.0 * t_pipe)).astype(np.float32)

    cfg_off = _make_bypass_cfg()
    cfg_off["modules"]["voice_enhancement"] = {
        "enabled": True,
        "strength": 75,
        "warmth": False,
        "compressor": False,
        "de_esser": False,
        "de_plosive": False,
    }
    cfg_on = copy.deepcopy(cfg_off)
    cfg_on["modules"]["voice_enhancement"]["de_plosive"] = True

    out_off = _run_frames(AudioPipeline(cfg_off), burst_105)
    out_on = _run_frames(AudioPipeline(cfg_on), burst_105)
    rms_off = float(np.sqrt(np.mean(out_off[n_pipe // 2 :] ** 2)))
    rms_on = float(np.sqrt(np.mean(out_on[n_pipe // 2 :] ** 2)))
    assert rms_on < rms_off * 0.60, f"Pipeline de_plosive reduction insufficient: off={rms_off:.4f} on={rms_on:.4f}"
