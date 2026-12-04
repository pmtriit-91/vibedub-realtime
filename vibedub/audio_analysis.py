from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class AcousticProfile:
    duration_s: float
    rms_db: float
    peak_db: float
    dynamic_range_db: float
    f0_median_hz: float
    f0_std_hz: float
    voiced_ratio: float
    speech_rate_wps: float
    gender: str           # "male" | "female" | "unknown"
    acoustic_emotion: str # "neutral" | "whisper" | "angry" | "excited" | "sad" | "fearful" | "tender"
    energy_norm: float    # 0.0 -> 1.0


def _estimate_f0_frames(audio: np.ndarray, sr: int = 16000) -> tuple[np.ndarray, float]:
    """
    Window-normalized McLeod Pitch Method (MPM) F0 tracker for voiced speech frames (75 Hz - 360 Hz).
    Compensates Hann window lag decay and selects the shortest-lag prominent peak (>=0.82x max)
    to avoid both octave-doubling on male voices and subharmonic halving on female voices.
    """
    frame_len = int(sr * 0.036)  # 36ms
    hop = int(sr * 0.016)        # 16ms
    if len(audio) < frame_len:
        return np.array([], dtype=np.float32), 0.0

    min_lag = int(sr / 360.0)    # ~44 samples
    max_lag = int(sr / 75.0)     # ~213 samples

    nfft = 1 << (frame_len * 2 - 1).bit_length()
    window = np.hanning(frame_len).astype(np.float32)
    w_spec = np.fft.rfft(window, n=nfft)
    w_ac = np.fft.irfft(w_spec * np.conj(w_spec), n=nfft)[: max_lag + 2]
    w_ac = np.maximum(w_ac / max(float(w_ac[0]), 1e-9), 0.20)

    f0s: list[float] = []
    total_active = 0

    for start in range(0, len(audio) - frame_len, hop):
        frame = audio[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame)) + 1e-9)
        if rms < 0.012:
            continue
        total_active += 1
        x = (frame - np.mean(frame)) * window
        spec = np.fft.rfft(x, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 2]
        if ac[0] <= 1e-8:
            continue
        ac_norm = np.clip((ac / ac[0]) / w_ac, -1.0, 1.0)
        segment = ac_norm[min_lag : max_lag + 1]
        if len(segment) < 3:
            continue
        max_val = float(np.max(segment))
        if max_val >= 0.46:
            thresh = 0.82 * max_val
            chosen_idx = int(np.argmax(segment))
            for k in range(1, len(segment) - 1):
                if segment[k] >= thresh and segment[k] >= segment[k - 1] and segment[k] >= segment[k + 1]:
                    chosen_idx = k
                    break
            lag = float(min_lag + chosen_idx)
            idx_i = int(round(lag))
            if 0 < idx_i < len(ac_norm) - 1:
                y0, y1, y2 = float(ac_norm[idx_i - 1]), float(ac_norm[idx_i]), float(ac_norm[idx_i + 1])
                denom = (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-9:
                    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    lag = idx_i + delta
            f0 = sr / max(lag, 1.0)
            if 75.0 <= f0 <= 360.0:
                f0s.append(float(f0))

    voiced_ratio = len(f0s) / max(total_active, 1)
    return np.array(f0s, dtype=np.float32), float(voiced_ratio)


def _estimate_syllable_rate(audio: np.ndarray, sr: int = 16000) -> float:
    """Estimate syllable/onset rate per second via smoothed short-term energy peaks."""
    hop = int(sr * 0.020)  # 20ms -> 50 Hz envelope
    n_frames = len(audio) // hop
    if n_frames < 5:
        return 3.0
    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    # 3-point moving average
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    smooth = np.convolve(env, kernel, mode="same")
    thresh = max(float(np.mean(smooth)) * 1.15, 0.015)
    peaks = 0
    last_peak = -6
    for i in range(1, len(smooth) - 1):
        if smooth[i] > thresh and smooth[i] > smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            if i - last_peak >= 5:  # min 100ms between syllables
                peaks += 1
                last_peak = i
    dur = max(len(audio) / float(sr), 0.2)
    return float(peaks / dur)


def analyze_utterance(audio: np.ndarray, sr: int = 16000) -> AcousticProfile:
    """Extract speaker gender, energy, tempo, and acoustic emotion from 16kHz float32 audio."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = audio.astype(np.float32, copy=False)
    dur = len(audio) / float(sr)

    if len(audio) < 320:
        return AcousticProfile(
            duration_s=dur,
            rms_db=-60.0,
            peak_db=-60.0,
            dynamic_range_db=0.0,
            f0_median_hz=0.0,
            f0_std_hz=0.0,
            voiced_ratio=0.0,
            speech_rate_wps=3.0,
            gender="unknown",
            acoustic_emotion="neutral",
            energy_norm=0.2,
        )

    rms = float(np.sqrt(np.mean(audio * audio)) + 1e-9)
    peak = float(np.max(np.abs(audio)) + 1e-9)
    rms_db = 20.0 * float(np.log10(rms))
    peak_db = 20.0 * float(np.log10(peak))

    # Frame-level RMS dynamic range
    hop = int(sr * 0.04)
    n_f = max(len(audio) // hop, 1)
    f_rms = np.sqrt(np.mean(audio[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-9)
    f_db = 20.0 * np.log10(f_rms)
    active_db = f_db[f_db > -50.0]
    if len(active_db) >= 4:
        dynamic_range_db = float(np.percentile(active_db, 90) - np.percentile(active_db, 20))
    else:
        dynamic_range_db = 6.0

    f0s, voiced_ratio = _estimate_f0_frames(audio, sr)
    if len(f0s) >= 3:
        f0_median = float(np.median(f0s))
        f0_std = float(np.std(f0s))
    else:
        f0_median = 0.0
        f0_std = 0.0

    syl_rate = _estimate_syllable_rate(audio, sr)

    # Gender classification (robust threshold for movie dialogue)
    if f0_median <= 0.0:
        gender = "unknown"
    elif f0_median < 164.0:
        gender = "male"
    else:
        gender = "female"

    # Normalized loudness energy (0.0 = quiet whisper -40dB, 1.0 = loud shout -10dB)
    energy_norm = float(np.clip((rms_db + 40.0) / 30.0, 0.0, 1.0))

    # Acoustic emotion heuristic (fused later with textual sentiment)
    acoustic_emotion = "neutral"
    if rms_db < -32.0 and voiced_ratio < 0.45:
        acoustic_emotion = "whisper"
    elif rms_db > -15.5 and (dynamic_range_db > 11.0 or syl_rate > 4.4):
        acoustic_emotion = "angry" if (f0_std < 38.0 and gender == "male") else "excited"
    elif rms_db < -27.5 and syl_rate < 2.8 and f0_std < 24.0:
        acoustic_emotion = "sad"
    elif f0_std > 44.0 and syl_rate > 4.2:
        acoustic_emotion = "excited"
    elif rms_db < -26.0 and f0_std < 20.0:
        acoustic_emotion = "tender"

    return AcousticProfile(
        duration_s=dur,
        rms_db=round(rms_db, 1),
        peak_db=round(peak_db, 1),
        dynamic_range_db=round(dynamic_range_db, 1),
        f0_median_hz=round(f0_median, 1),
        f0_std_hz=round(f0_std, 1),
        voiced_ratio=round(voiced_ratio, 2),
        speech_rate_wps=round(syl_rate, 2),
        gender=gender,
        acoustic_emotion=acoustic_emotion,
        energy_norm=round(energy_norm, 2),
    )
