from __future__ import annotations

import asyncio
import glob
import io
import json
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Optional

import httpx
import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfilt, sosfilt_zi

from .audio_analysis import AcousticProfile
from .pause_tags import clean_tts_markup, has_pause_tags, split_pauses
from .pronunciation import LivePronunciationOverlay
from .time_stretch import MAX_STRETCH_RATE, MIN_STRETCH_RATE, time_stretch as wsola_time_stretch

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

DEFAULT_CIT_CUSTOM_VOICES_PATH = (
    Path.home() / "Library" / "Application Support" / "CIT Voice Studio" / "models" / "custom_voices_v3_turbo.json"
)
BLAZE_D3_REPO = "cuongyd196/VieNeu-TTS-v3-Turbo-d3"


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    sample_rate: int
    duration_s: float
    voice_used: str
    engine_used: str
    latency_s: float
    flac_bytes: bytes = b""
    is_fallback: bool = False
    raw_duration_s: float = 0.0
    wsola_rate: float = 1.0


def encode_flac_bytes(audio: np.ndarray, sr: int) -> bytes:
    """Losslessly compress float32 mono audio to 16-bit FLAC in memory (~2.5ms, ~6x smaller than WAV)."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    buf = io.BytesIO()
    sf.write(buf, arr, int(sr), format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def flac_to_wav_bytes(audio_bytes: bytes) -> bytes:
    """Convert FLAC bytes into 16-bit PCM WAV bytes (no-op if already RIFF WAV)."""
    if not audio_bytes or audio_bytes[:4] == b"RIFF":
        return audio_bytes
    try:
        arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        out = io.BytesIO()
        sf.write(out, np.asarray(arr, dtype=np.float32), int(sr), format="WAV", subtype="PCM_16")
        return out.getvalue()
    except Exception:
        return audio_bytes


def wav_to_flac_bytes(audio_bytes: bytes) -> bytes:
    """Convert WAV bytes into lossless 16-bit FLAC bytes (returns empty bytes on invalid WAV)."""
    if not audio_bytes or audio_bytes[:4] == b"fLaC":
        return audio_bytes
    if audio_bytes[:4] != b"RIFF" or len(audio_bytes) < 44 or audio_bytes[8:12] != b"WAVE":
        return b""
    try:
        arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        return encode_flac_bytes(np.asarray(arr, dtype=np.float32), int(sr))
    except Exception:
        return b""


def _strip_encoder_pad_frame(codes: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Strip trailing codebook-0 == 455 pad artifact frame from cloned/custom voice codes."""
    if codes is None:
        return None
    try:
        from vieneu_utils.core_utils import strip_encoder_pad_frame as _sdk_strip

        return _sdk_strip(codes)
    except Exception:
        arr = np.asarray(codes, dtype=np.int64)
        if arr.ndim == 2 and arr.shape[0] > 1 and int(arr[-1, 0]) == 455:
            return arr[:-1]
        return arr


def _find_local_hf_snapshot(repo_id: str, required_relpath: str) -> Optional[Path]:
    """Locate a cached HuggingFace Hub snapshot directory offline (0 network latency)."""
    folder = f"models--{repo_id.replace('/', '--')}"
    pattern = str(Path.home() / ".cache" / "huggingface" / "hub" / folder / "snapshots" / "*")
    for cand in sorted(glob.glob(pattern), reverse=True):
        p = Path(cand)
        if (p / required_relpath).exists():
            return p
    return None


@dataclass
class SynthesisStreamChunk:
    wav_bytes: bytes
    sample_rate: int
    duration_s: float
    voice_used: str
    engine_used: str
    is_first: bool
    is_last: bool
    ttfa_s: float


# Curated expressive voices in VieNeu-TTS v3 Nano (Realtime Flow-Matching)
VIENEU_NANO_VOICE_MAP = {
    "female_north": "Trúc Ly",       # Nữ · Bắc · Phong cách tự nhiên
    "female_story": "Mỹ Duyên",      # Nữ · Bắc · Phong cách đọc truyện
    "female_south": "Ái Hân",        # Nữ · Nam
    "male_north": "Anh Khôi",        # Nam · Bắc · Phong cách kể chuyện (rất tự nhiên)
    "male_south": "Adam",            # Nam · Nam · Giọng đọc tự nhiên (trầm ấm)
    "male_story": "Đức Trí",         # Nam · Bắc · Phong cách đọc truyện
}

# Curated voices in VieNeu-TTS v3 Turbo (48kHz Studio)
VIENEU_VOICE_MAP = {
    "female_north": "Trúc Ly",       # Nữ · Bắc · Phong cách tự nhiên
    "female_south": "Thục Đoan",     # Nữ · Nam · Phong cách kể chuyện
    "male_north": "Hải Đăng",        # Nam · Bắc · Phong cách tự nhiên
    "male_south": "Thái Sơn",        # Nam · Nam · Phong cách kể chuyện
    "female_story": "Ngọc Huyền",    # Nữ · Bắc · Giọng đọc tự nhiên
    "male_story": "Thiện Minh",      # Nam · Bắc · Phong cách kể chuyện
    "female_central": "Ngọc Trân",   # Nữ · Trung · Phong cách tự nhiên
    "male_central": "Quang Sơn",     # Nam · Trung · Phong cách tự nhiên
}

# v3 Timbre-Stable Cinema Prosody:
# Keep semitone pitch shifts ultra-subtle (<=0.20st) so a pinned character voice NEVER sounds like
# a different person across lines; convey emotion via neural speed, dynamics, and warm vocal EQ!
EMOTION_PROSODY: dict[str, tuple[float, float, float, float, float, Optional[float], list[tuple[float, float, float]]]] = {
    "neutral":   (1.00,  0.00,  0.00,  0.0,  75.0, None,   [(240.0, 1.2, 1.0), (3200.0, 1.4, 1.2)]),
    "happy":     (1.05, +0.18, +0.15, +1.0,  80.0, None,   [(3600.0, 1.3, 2.0)]),
    "excited":   (1.08, +0.22, +0.18, +1.6,  85.0, None,   [(3400.0, 1.2, 2.4)]),
    "angry":     (1.06, +0.15, -0.18, +2.2,  90.0, None,   [(190.0, 1.0, 2.0), (2800.0, 1.2, 2.6)]),
    "sad":       (0.93, -0.18, -0.20, -1.4,  70.0, 7200.0, [(260.0, 1.2, 1.8)]),
    "fearful":   (1.09, +0.20, +0.18, -0.3, 100.0, None,   [(3800.0, 1.4, 1.8)]),
    "whisper":   (0.94, -0.12, -0.15, -3.0, 120.0, 5600.0, [(4000.0, 1.2, 2.0)]),
    "tender":    (0.94, -0.10, -0.12, -0.8,  70.0, 8800.0, [(250.0, 1.2, 2.0)]),
    "sarcastic": (0.97, +0.12, +0.10, +0.4,  85.0, None,   [(3000.0, 1.3, 1.6)]),
}


def _biquad_peaking_sos(fs: float, f0: float, q: float, gain_db: float) -> np.ndarray:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    c = np.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * c
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * c
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _compute_pitch_ratio(emotion: str, gender: str, intensity: float, pitch_offset_st: float = 0.0) -> float:
    _, st_f, st_m, _, _, _, _ = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["neutral"])
    intensity = float(np.clip(intensity, 0.0, 1.5))
    semitones = (st_m if gender == "male" else st_f) * intensity + float(pitch_offset_st)
    semitones = float(np.clip(semitones, -2.0, 2.0))
    return float(2.0 ** (semitones / 12.0))


def _compress_internal_pauses(audio: np.ndarray, sr: int, max_pause_s: float = 0.085) -> np.ndarray:
    """Trim dead internal TTS comma/period silences (>145ms -> 85ms) without touching vocal pitch or speed."""
    hop = max(int(sr * 0.010), 1)  # 10ms frames
    n_frames = len(audio) // hop
    if n_frames < 20:
        return audio
    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    is_silent = rms < 0.006
    max_keep = max(int(round(max_pause_s / 0.010)), 4)
    min_run = 15  # >=150ms dead pause

    keep_chunks: list[np.ndarray] = []
    i = 0
    while i < n_frames:
        if not is_silent[i]:
            j = i + 1
            while j < n_frames and not is_silent[j]:
                j += 1
            keep_chunks.append(audio[i * hop : j * hop])
            i = j
        else:
            j = i + 1
            while j < n_frames and is_silent[j]:
                j += 1
            run_len = j - i
            if run_len >= min_run:
                half = max_keep // 2
                keep_chunks.append(audio[i * hop : (i + half) * hop])
                keep_chunks.append(audio[(j - (max_keep - half)) * hop : j * hop])
            else:
                keep_chunks.append(audio[i * hop : j * hop])
            i = j

    tail = audio[n_frames * hop :]
    if len(tail) > 0:
        keep_chunks.append(tail)
    return np.concatenate(keep_chunks) if keep_chunks else audio


def _ola_time_compress(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """Fast (<1.5ms) pitch-preserving Synchronized Overlap-Add (WSOLA) speedup with exact COLA unity gain."""
    rate = float(np.clip(rate, 1.0, 1.25))
    if rate <= 1.02 or len(audio) < int(sr * 0.35):
        return audio

    win_len = int(sr * 0.030)  # 30ms periodic Hann window (~4-6 glottal cycles)
    if win_len % 2 == 1:
        win_len += 1
    ha_s = win_len // 2        # 15ms synthesis hop (exact 50% COLA: win[:ha_s] + win[ha_s:] == 1.0)
    ha_a = int(round(ha_s * rate))
    search = max(int(sr * 0.008), 8)  # ±8ms phase-alignment search prevents metallic comb filtering

    # Periodic Hann guarantees win[n] + win[n + ha_s] == 1.0 identically (zero amplitude tremolo)
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len, dtype=np.float32) / win_len)).astype(np.float32)
    est_out_len = int(len(audio) / rate) + win_len * 3
    out = np.zeros(est_out_len, dtype=np.float32)
    norm = np.zeros(est_out_len, dtype=np.float32)

    in_pos = 0
    out_pos = 0
    n_in = len(audio)
    last_actual_in = 0

    while in_pos + win_len <= n_in and out_pos + win_len < est_out_len:
        best_off = 0
        if out_pos > 0:
            # Align pitch period with already-rendered overlap tail
            target_tail = out[out_pos : out_pos + ha_s]
            t_energy = float(np.dot(target_tail, target_tail))
            if t_energy > 1e-6:
                lo = max(0, in_pos - search)
                hi = min(n_in - win_len, in_pos + search)
                if hi > lo:
                    best_corr = -1e9
                    for cand in range(lo, hi + 1, 4):
                        seg = audio[cand : cand + ha_s]
                        c = float(np.dot(target_tail, seg))
                        if c > best_corr:
                            best_corr = c
                            best_off = cand - in_pos

        actual_in = max(0, min(n_in - win_len, in_pos + best_off))
        last_actual_in = actual_in
        if out_pos == 0:
            w = win.copy()
            w[:ha_s] = 1.0
        else:
            w = win
        out[out_pos : out_pos + win_len] += audio[actual_in : actual_in + win_len] * w
        norm[out_pos : out_pos + win_len] += w

        in_pos = actual_in + ha_a
        out_pos += ha_s

    if out_pos == 0:
        return audio

    # Seamless COLA completion + unconsumed tail append so final consonants/tones are never clipped
    rem = audio[last_actual_in + ha_s :]
    if len(rem) >= ha_s and out_pos + ha_s <= est_out_len:
        tail_fit = min(len(rem), est_out_len - out_pos)
        out[out_pos : out_pos + ha_s] += rem[:ha_s] * win[:ha_s]
        norm[out_pos : out_pos + ha_s] += win[:ha_s]
        if tail_fit > ha_s:
            out[out_pos + ha_s : out_pos + tail_fit] = rem[ha_s:tail_fit]
            norm[out_pos + ha_s : out_pos + tail_fit] = 1.0
        valid_len = out_pos + tail_fit
    else:
        valid_len = out_pos + ha_s

    if valid_len <= win_len:
        return audio
    out = out[:valid_len]
    norm = np.maximum(norm[:valid_len], 0.25)
    return (out / norm).astype(np.float32)


def _apply_cinema_prosody_fast(
    audio: np.ndarray,
    sr: int,
    emotion: str,
    gender: str,
    intensity: float,
    volume_scale: float,
    pitch_offset_st: float = 0.0,
    target_sr: int = 48000,
    max_duration_s: Optional[float] = None,
) -> tuple[bytes, int, float]:
    """
    Ultra-fast (<2ms) pure in-memory cinema prosody DSP replacing 90ms ffmpeg subprocess spawn:
    - Silence trimming + internal dead-pause compression + WSOLA isochronous fit for zero cumulative drift
    - Natural pitch/formant shift + HQ resampling to 48kHz via libsoxr (zero vocoder metallic artifacts)
    - Warm cinema biquad EQ (highpass/lowpass + peaking vocal warmth/presence)
    - Soft tanh broadcast limiter + micro fade-in/out to prevent clicks
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)

    # Trim leading/trailing dead silence for snappy movie sync
    abs_a = np.abs(audio)
    nz = np.where(abs_a > 0.008)[0]
    if len(nz) > 0:
        pad = int(sr * 0.035)
        start = max(int(nz[0]) - pad, 0)
        end = min(int(nz[-1]) + pad, len(audio))
        audio = audio[start:end]

    if len(audio) < 100:
        buf = io.BytesIO()
        sf.write(buf, np.zeros(int(target_sr * 0.1), dtype=np.float32), target_sr, format="WAV", subtype="PCM_16")
        return buf.getvalue(), target_sr, 0.1

    _, _, _, gain_db, hp_hz, lp_hz, eq_bands = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["neutral"])
    intensity = float(np.clip(intensity, 0.0, 1.5))
    pitch_ratio = _compute_pitch_ratio(emotion, gender, intensity, pitch_offset_st)

    # Isochronous anti-drift fit: if synthesized audio exceeds actor's time budget, first trim internal pauses
    # and then apply gentle pitch-preserving WSOLA (<=1.24x) so Vietnamese dub NEVER piles up behind the movie!
    if max_duration_s is not None and max_duration_s >= 0.75:
        est_post_dur = len(audio) / float(sr * pitch_ratio)
        if est_post_dur > 0.90 and est_post_dur > max_duration_s * 1.02:
            audio = _compress_internal_pauses(audio, sr, max_pause_s=0.085)
            est_post_dur = len(audio) / float(sr * pitch_ratio)
            if est_post_dur > 0.90 and est_post_dur > max_duration_s * 1.03:
                needed_rate = min(est_post_dur / max_duration_s, 1.24)
                audio = _ola_time_compress(audio, sr, needed_rate)

    # Resample with pitch shift directly to 48kHz in ONE libsoxr pass (~1ms!)
    eff_in_sr = max(int(round(sr * pitch_ratio)), 8000)
    if eff_in_sr != target_sr:
        y = soxr.resample(audio, eff_in_sr, target_sr, quality="HQ").astype(np.float32)
    else:
        y = audio.copy()

    # Cinema vocal EQ (warmth + clarity)
    if intensity > 0.05 and len(y) > 64:
        sos_list: list[np.ndarray] = []
        nyq = target_sr * 0.5
        if hp_hz and 20.0 < hp_hz < nyq * 0.8:
            sos_list.append(butter(2, hp_hz / nyq, btype="high", output="sos"))
        if lp_hz and 500.0 < lp_hz < nyq * 0.9:
            sos_list.append(butter(2, lp_hz / nyq, btype="low", output="sos"))
        for f0, q, g_db in eq_bands:
            if 50.0 < f0 < nyq * 0.85:
                sos_list.append(_biquad_peaking_sos(float(target_sr), f0, q, g_db * min(intensity, 1.25)))
        if sos_list:
            sos = np.vstack(sos_list)
            y = sosfilt(sos, y).astype(np.float32)

    # Gain + soft tanh limiter (zero hard clipping even on angry shouts)
    final_gain_db = float(np.clip(gain_db * intensity + 20.0 * np.log10(max(volume_scale, 0.1)), -12.0, 9.0))
    gain_lin = 10.0 ** (final_gain_db / 20.0)
    y = y * gain_lin

    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > 0.92:
        drive = 1.25
        y = np.tanh((y / peak) * drive) / np.tanh(drive) * 0.92
    y = np.clip(y, -0.96, 0.96)

    # 5ms anti-click fade-in/out
    fade_n = min(int(target_sr * 0.005), len(y) // 4)
    if fade_n > 4:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        y[:fade_n] *= ramp
        y[-fade_n:] *= ramp[::-1]

    # Natural release room on ultra-short 1-2 syllable cues so AVAudioPlayerNode never clips abruptly
    min_cue_samples = int(target_sr * 0.52)
    if int(target_sr * 0.22) <= len(y) < min_cue_samples:
        y = np.pad(y, (0, min(min_cue_samples - len(y), int(target_sr * 0.08))), mode="constant")

    out_buf = io.BytesIO()
    sf.write(out_buf, y, target_sr, format="WAV", subtype="PCM_16")
    return out_buf.getvalue(), target_sr, len(y) / float(target_sr)


def _trim_edges(audio: np.ndarray, sr: int, margin_s: float = 0.04, thresh_db: float = -42.0) -> np.ndarray:
    """Clean studio edge trim preserving `margin_s` natural breath onset & release."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < 64:
        return x
    win = max(1, int(round(sr * 0.010)))
    n_win = x.size // win
    if n_win < 2:
        return x
    env = np.mean(np.abs(x[: n_win * win].reshape(n_win, win)), axis=1)
    peak = float(np.max(env))
    if peak <= 1e-6:
        return x
    thresh = max(peak * (10.0 ** (thresh_db / 20.0)), 0.004)
    active = np.flatnonzero(env >= thresh)
    if active.size == 0:
        return x
    margin = int(round(sr * margin_s))
    start = max(0, int(active[0]) * win - margin)
    end = min(x.size, (int(active[-1]) + 1) * win + margin)
    return x[start:end].copy()


def _apply_pure_studio_48k(
    audio: np.ndarray,
    sr: int,
    volume_scale: float = 1.0,
    target_sr: int = 48000,
    target_speed: float = 1.0,
    max_duration_s: Optional[float] = None,
    emotion: str = "neutral",
    emotion_intensity: float = 0.85,
) -> tuple[bytes, bytes, int, float, float, float]:
    """
    v5.0 Pure Studio 48kHz Signal Path for VieNeu-TTS v3 Turbo (and Blaze AI d3):
    - ZERO destructive low-pass filtering, ZERO formant-warping pitch shift, ZERO `tanh` nonlinear clipping!
    - Clean `_trim_edges(margin_s=0.04)` preserving crisp breath onset/release.
    - Single-pass CIT Apache-2.0 two-stage NumPy WSOLA (`0.85x..1.45x`) ONLY when needed to match
      `max_duration_s` or explicit `target_speed`.
    - Clean linear RMS loudness normalization (`-17.5 dBFS` target, pure linear headroom ceiling `<= 0.94`)
      + 5ms cosine fade-in/out.
    Returns `(wav_bytes, flac_bytes, sample_rate, final_dur_s, raw_dur_s, wsola_rate)`.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=-1)
    x = _trim_edges(x, sr, margin_s=0.04)

    if x.size < 100:
        sil = np.zeros(int(target_sr * 0.10), dtype=np.float32)
        wav_b = io.BytesIO()
        sf.write(wav_b, sil, target_sr, format="WAV", subtype="PCM_16")
        return wav_b.getvalue(), encode_flac_bytes(sil, target_sr), target_sr, 0.10, 0.10, 1.0

    # Resample cleanly to 48kHz ONLY if input SR differs (v3 Turbo is natively 48kHz -> 0 resampling!)
    if int(sr) != int(target_sr):
        y = soxr.resample(x, int(sr), int(target_sr), quality="HQ").astype(np.float32)
    else:
        y = x.copy()

    raw_dur_s = len(y) / float(target_sr)

    # Single-pass WSOLA rate calculation (eliminates v4 4-stage speed compounding!)
    wsola_rate = 1.0
    if max_duration_s is not None and max_duration_s >= 0.45 and raw_dur_s > max_duration_s * 1.02:
        wsola_rate = float(np.clip(raw_dur_s / max_duration_s, MIN_STRETCH_RATE, MAX_STRETCH_RATE))
    elif abs(float(target_speed) - 1.0) >= 0.03:
        wsola_rate = float(np.clip(float(target_speed), MIN_STRETCH_RATE, MAX_STRETCH_RATE))

    if abs(wsola_rate - 1.0) >= 0.015:
        y = wsola_time_stretch(y, wsola_rate, target_sr, min_rate=MIN_STRETCH_RATE, max_rate=MAX_STRETCH_RATE)

    # Clean linear loudness normalization (target RMS -17.5 dBFS = ~0.133, subtle emotion dynamics, ZERO tanh clipping!)
    emo_gain_db = 0.0
    if emotion == "angry":
        emo_gain_db = +1.0 * float(np.clip(emotion_intensity, 0.0, 1.2))
    elif emotion == "excited":
        emo_gain_db = +0.7 * float(np.clip(emotion_intensity, 0.0, 1.2))
    elif emotion == "whisper":
        emo_gain_db = -2.2 * float(np.clip(emotion_intensity, 0.0, 1.2))
    elif emotion in ("sad", "tender"):
        emo_gain_db = -0.6 * float(np.clip(emotion_intensity, 0.0, 1.2))

    rms = float(np.sqrt(np.mean(y * y)) + 1e-9)
    target_rms = 0.135 * (10.0 ** (emo_gain_db / 20.0)) * float(np.clip(volume_scale, 0.15, 2.0))
    gain = float(np.clip(target_rms / rms, 0.35, 3.2))
    y = y * gain

    # Pure linear peak ceiling (never distorts harmonics like tanh!)
    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > 0.94:
        y = y * (0.94 / peak)

    # Smooth 5ms cosine anti-click fade-in/out
    fade_n = min(int(target_sr * 0.005), len(y) // 4)
    if fade_n > 4:
        t_f = np.linspace(0.0, np.pi * 0.5, fade_n, dtype=np.float32)
        ramp = np.sin(t_f) * np.sin(t_f)
        y[:fade_n] *= ramp
        y[-fade_n:] *= ramp[::-1]

    wav_buf = io.BytesIO()
    sf.write(wav_buf, y, target_sr, format="WAV", subtype="PCM_16")
    flac_b = encode_flac_bytes(y, target_sr)
    final_dur_s = len(y) / float(target_sr)
    return wav_buf.getvalue(), flac_b, target_sr, final_dur_s, raw_dur_s, wsola_rate


class ExpressiveVietnameseTTS:
    """
    Unified 100% FREE Expressive Vietnamese TTS Engine (v5.0 Pure 48kHz Studio + CIT Bridge):
    - Default VOD engine: VieNeu-TTS v3 Turbo (`int8` ONNX 48kHz, `local_files_only=True` offline startup,
      adaptive `threads=4` or `threads=2` during concurrent Whisper, `temperature=0.80`, all 25 voices).
    - Pure Studio 48kHz signal path (clean edge trim + single-pass CIT WSOLA + linear loudness norm).
    - Zero-Friction CIT Voice Studio Bridge: hot-syncs `custom_voices_v3_turbo.json` + `pronunciation-dict.json`
      via `st_mtime_ns` and supports Zero-Disk `np.ndarray` actor voice cloning (`prepare_reference`).
    - Optional `Blaze AI v3-Turbo-d3 (fp32)` opt-in, `VieNeu-TTS v3 Nano`, VoiceStudio (:3900), Edge Neural TTS.
    """

    def __init__(
        self,
        cit_custom_voices_path: Optional[str | Path] = None,
        cit_pronunciation_path: Optional[str | Path] = None,
    ) -> None:
        self._vieneu_turbo = None
        self._vieneu_turbo_d3 = None
        self._vieneu_nano = None
        self._nano_voices: list[tuple[str, str]] = []
        self._turbo_voices: list[tuple[str, str]] = []
        self._active_engine: str = "vieneu_turbo"
        self._turbo_threads: int = 4
        self._whisper_concurrent: bool = False
        self._ready = False
        self._voicestudio_client = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=1.5),
            proxy=None,
            trust_env=False,
        )
        self._lock = asyncio.Lock()
        self._sync_lock = threading.RLock()
        self._custom_backends: dict[str, Callable[..., Awaitable[tuple[np.ndarray, int, str]]]] = {}
        self._custom_stream_backends: dict[str, Callable[..., AsyncIterator[tuple[np.ndarray, int, str]]]] = {}
        self._custom_voices: dict[str, list[tuple[str, str]]] = {}

        # CIT Voice Studio Bridge: hot pronunciation overlay & custom_voices_v3_turbo.json mtime sync
        self.pronunciation = LivePronunciationOverlay(cit_dict_path=cit_pronunciation_path)
        self._cit_custom_voices_path = (
            Path(cit_custom_voices_path) if cit_custom_voices_path is not None else DEFAULT_CIT_CUSTOM_VOICES_PATH
        )
        self._cit_custom_voices_mtime_ns: int = -1
        self._cit_custom_voice_names: list[str] = []

        # Per-voice adaptive speaking rate EMA (`ema_syl_per_sec`) for Closed-Loop Slot Isochrony
        self.ema_syl_per_sec: dict[str, float] = {}

    def get_voice_syl_per_sec(self, voice_id: str, default: float = 4.15) -> float:
        return float(self.ema_syl_per_sec.get(voice_id, default))

    def observe_voice_rate(self, voice_id: str, text: str, raw_duration_s: float) -> float:
        """Update EMA syllables/second for `voice_id` from unstretched natural studio speech."""
        if not voice_id or raw_duration_s < 0.35:
            return self.get_voice_syl_per_sec(voice_id)
        syls = len([w for w in (text or "").split() if w and not w.startswith("[")])
        if syls < 2:
            return self.get_voice_syl_per_sec(voice_id)
        obs = float(np.clip(syls / raw_duration_s, 2.8, 6.2))
        prev = self.ema_syl_per_sec.get(voice_id)
        updated = obs if prev is None else (0.75 * prev + 0.25 * obs)
        self.ema_syl_per_sec[voice_id] = round(updated, 3)
        return self.ema_syl_per_sec[voice_id]

    def set_whisper_concurrent(self, active: bool) -> int:
        """Track whether Whisper is running concurrently to adapt Turbo ONNX CPU thread budget (4 -> 2)."""
        self._whisper_concurrent = bool(active)
        return 2 if self._whisper_concurrent else max(1, int(self._turbo_threads))

    def sync_cit_custom_voices(
        self,
        path: Optional[str | Path] = None,
        *,
        target_tts=None,
        force: bool = False,
    ) -> int:
        """
        Hot-sync CIT Voice Studio's `custom_voices_v3_turbo.json` directly into `tts._preset_voices`
        (applying `strip_encoder_pad_frame` because `.venv` `vieneu 3.8.6` has no `load_extra_voices`).
        Reloads automatically whenever `st_mtime_ns` changes.
        """
        vpath = Path(path) if path is not None else self._cit_custom_voices_path
        tts = target_tts if target_tts is not None else self._vieneu_turbo
        if tts is None:
            return 0
        try:
            st = os.stat(vpath)
            mtime_ns = int(st.st_mtime_ns)
        except OSError:
            return 0

        with self._sync_lock:
            if not force and path is None and mtime_ns == self._cit_custom_voices_mtime_ns:
                return 0
            try:
                data = json.loads(vpath.read_text(encoding="utf-8"))
            except Exception:
                return 0
            presets = data.get("presets") if isinstance(data, dict) else None
            if not isinstance(presets, dict):
                return 0

            added = 0
            synced_names: list[str] = []
            default_style = getattr(tts, "default_style", "tu_nhien")
            preset_store = getattr(tts, "_preset_voices", None)
            if not isinstance(preset_store, dict):
                return 0

            # Remove stale custom voices that were deleted/renamed in CIT Voice Studio
            for existing_name in list(preset_store.keys()):
                if preset_store[existing_name].get("is_custom", False) and existing_name not in presets:
                    preset_store.pop(existing_name, None)

            for name, v in presets.items():
                if not isinstance(v, dict):
                    continue
                emb = v.get("speaker_emb")
                if emb is None:
                    continue
                codes = v.get("codes")
                # Never overwrite a built-in voice unless it was previously imported as custom
                if name in preset_store and not preset_store[name].get("is_custom", False):
                    continue
                preset_store[name] = {
                    "description": v.get("description") or "CIT Voice Studio Custom",
                    "gender": v.get("gender", ""),
                    "style": v.get("style", default_style),
                    "is_custom": True,
                    "featured": None,
                    "aliases": [],
                    "speaker_emb": np.asarray(emb, dtype=np.float32),
                    "codes": (
                        _strip_encoder_pad_frame(np.asarray(codes, dtype=np.int64))
                        if codes is not None
                        else None
                    ),
                }
                synced_names.append(name)
                added += 1

            if path is None:
                self._cit_custom_voices_mtime_ns = mtime_ns
            self._cit_custom_voice_names = synced_names
            if tts is self._vieneu_turbo and hasattr(tts, "list_preset_voices"):
                self._turbo_voices = tts.list_preset_voices()
            return added

    def enroll_actor_reference(
        self,
        pcm_audio: np.ndarray,
        sr: int = 16000,
        *,
        denoise: bool = True,
        use_ref_codes: bool = True,
        target_tts=None,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Zero-Disk one-time actor voice enrollment directly from an in-memory `np.ndarray`
        (ZERO temporary `.wav` files written to disk!). Store result in `vod_cast` and reuse on every turn.
        """
        tts = target_tts if target_tts is not None else self._vieneu_turbo
        if tts is None:
            self.warmup_vieneu_turbo()
            tts = self._vieneu_turbo
        arr = np.asarray(pcm_audio, dtype=np.float32).reshape(-1)
        if arr.size < int(sr * 0.5):
            raise ValueError("Reference audio clip too short for zero-disk voice cloning (<0.5s)")
        speaker_emb, ref_codes = tts.engine.prepare_reference(
            arr,
            sr=int(sr),
            denoise=denoise,
            use_ref_codes=use_ref_codes,
        )
        if ref_codes is not None:
            ref_codes = _strip_encoder_pad_frame(np.asarray(ref_codes, dtype=np.int64))
        return np.asarray(speaker_emb, dtype=np.float32), ref_codes

    def register_backend(
        self,
        name: str,
        synth_fn: Callable[..., Awaitable[tuple[np.ndarray, int, str]]],
        voices: Optional[list[tuple[str, str]]] = None,
        stream_fn: Optional[Callable[..., AsyncIterator[tuple[np.ndarray, int, str]]]] = None,
    ) -> None:
        """Modular extension hook for plugging in custom zero-cost TTS providers without touching pipeline logic."""
        self._custom_backends[name] = synth_fn
        if stream_fn is not None:
            self._custom_stream_backends[name] = stream_fn
        if voices:
            self._custom_voices[name] = list(voices)

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def close(self) -> None:
        await self._voicestudio_client.aclose()
        for inst in (self._vieneu_turbo, self._vieneu_turbo_d3, self._vieneu_nano):
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass

    def warmup(self, engine: str = "vieneu_turbo", *, threads: int = 4) -> float:
        self._active_engine = engine
        if engine == "vieneu_nano":
            return self.warmup_vieneu_nano()
        if engine == "vieneu_turbo_d3":
            # Never auto-download Blaze AI d3 (521MB) during default startup unless already cached locally
            if _find_local_hf_snapshot(BLAZE_D3_REPO, "onnx_update/vieneu_prefill.onnx") is not None:
                return self.warmup_vieneu_turbo_d3(allow_download=False, threads=threads)
            return self.warmup_vieneu_turbo(threads=threads)
        return self.warmup_vieneu_turbo(threads=threads)

    def warmup_vieneu_nano(self) -> float:
        from vieneu import Vieneu

        t0 = time.time()
        self._active_engine = "vieneu_nano"
        if self._vieneu_nano is None:
            self._vieneu_nano = Vieneu(mode="v3nano")
            self._nano_voices = self._vieneu_nano.list_preset_voices()
            _ = self._vieneu_nano.infer("Xin chào.", voice="Anh Khôi", steps=4, sway=-0.5, apply_watermark=False)
        self._ready = True
        return time.time() - t0

    def warmup_vieneu_turbo(self, threads: Optional[int] = None, local_files_only: bool = True) -> float:
        from vieneu import Vieneu

        t0 = time.time()
        self._active_engine = "vieneu_turbo"
        eff_threads = int(threads) if (threads is not None and threads > 0) else (2 if self._whisper_concurrent else self._turbo_threads)
        if self._vieneu_turbo is None:
            with self._sync_lock:
                if self._vieneu_turbo is None:
                    turbo_snap = _find_local_hf_snapshot("pnnbao-ump/VieNeu-TTS-v3-Turbo", "onnx_int8/vieneu_prefill.onnx")
                    moss_snap = _find_local_hf_snapshot(
                        "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX",
                        "moss_audio_tokenizer_decode_full.onnx",
                    )
                    prev_offline = os.environ.get("HF_HUB_OFFLINE")
                    try:
                        if local_files_only and turbo_snap is not None and moss_snap is not None:
                            os.environ["HF_HUB_OFFLINE"] = "1"
                            self._vieneu_turbo = Vieneu(
                                mode="v3turbo",
                                backbone_repo=str(turbo_snap),
                                onnx_dir=str(turbo_snap / "onnx_int8"),
                                precision="int8",
                                backend="onnx",
                                threads=eff_threads,
                            )
                        else:
                            self._vieneu_turbo = Vieneu(
                                mode="v3turbo",
                                precision="int8",
                                backend="onnx",
                                threads=eff_threads,
                            )
                    finally:
                        if prev_offline is None:
                            os.environ.pop("HF_HUB_OFFLINE", None)
                        else:
                            os.environ["HF_HUB_OFFLINE"] = prev_offline

                    self.sync_cit_custom_voices(force=True)
                    self._turbo_voices = self._vieneu_turbo.list_preset_voices()
                    _ = self._vieneu_turbo.infer("Xin chào.", voice="Hải Đăng", temperature=0.8, apply_watermark=False)
        self._ready = True
        return time.time() - t0

    def warmup_vieneu_turbo_d3(self, *, allow_download: bool = False, threads: Optional[int] = None) -> float:
        """
        Optional Blaze AI v3-Turbo-d3 (fp32, `cuongyd196/VieNeu-TTS-v3-Turbo-d3`).
        Refuses to auto-download its ~521MB weights unless `allow_download=True` or already cached locally.
        """
        from vieneu import Vieneu

        t0 = time.time()
        eff_threads = int(threads) if (threads is not None and threads > 0) else (2 if self._whisper_concurrent else self._turbo_threads)
        if self._vieneu_turbo_d3 is None:
            with self._sync_lock:
                if self._vieneu_turbo_d3 is None:
                    snap = _find_local_hf_snapshot(BLAZE_D3_REPO, "onnx_update/vieneu_prefill.onnx")
                    moss_snap = _find_local_hf_snapshot(
                        "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX",
                        "moss_audio_tokenizer_decode_full.onnx",
                    )
                    if snap is None and not allow_download:
                        raise RuntimeError(
                            f"Blaze AI v3-Turbo-d3 ({BLAZE_D3_REPO}) chưa được tải sẵn (521MB) — cần người dùng chủ động bật opt-in."
                        )
                    prev_offline = os.environ.get("HF_HUB_OFFLINE")
                    try:
                        if snap is not None and moss_snap is not None:
                            os.environ["HF_HUB_OFFLINE"] = "1"
                            self._vieneu_turbo_d3 = Vieneu(
                                mode="v3turbo",
                                backbone_repo=str(snap),
                                onnx_dir=str(snap / "onnx_update"),
                                precision="fp32",
                                backend="onnx",
                                threads=eff_threads,
                            )
                        else:
                            self._vieneu_turbo_d3 = Vieneu(
                                mode="v3turbo",
                                backbone_repo=BLAZE_D3_REPO,
                                precision="fp32",
                                backend="onnx",
                                threads=eff_threads,
                            )
                    finally:
                        if prev_offline is None:
                            os.environ.pop("HF_HUB_OFFLINE", None)
                        else:
                            os.environ["HF_HUB_OFFLINE"] = prev_offline
                    self.sync_cit_custom_voices(target_tts=self._vieneu_turbo_d3, force=True)
        self._ready = True
        return time.time() - t0

    def _ensure_vieneu_nano(self) -> None:
        if self._vieneu_nano is None:
            self.warmup_vieneu_nano()

    def _voices_for_engine(self, engine: Optional[str] = None) -> list[tuple[str, str]]:
        eng = engine or self._active_engine
        if eng in self._custom_voices:
            return self._custom_voices[eng]
        if eng == "vieneu_nano":
            if self._nano_voices:
                return self._nano_voices
        elif eng in ("vieneu_turbo", "vieneu_turbo_d3"):
            if self._vieneu_turbo is not None:
                self.sync_cit_custom_voices()
            if self._turbo_voices:
                return self._turbo_voices
        elif eng == "edge_tts":
            return [
                ("NamMinh Neural (Nam · Edge)", "vi-VN-NamMinhNeural"),
                ("HoaiMy Neural (Nữ · Edge)", "vi-VN-HoaiMyNeural"),
            ]
        # Fallback to curated 25-voice pool with Bắc / Trung / Nam labels for engines not yet loaded in memory
        from .speaker_tracker import CAST_VOICE_POOLS, VIENEU_TURBO_VOICE_REGIONS

        pool = CAST_VOICE_POOLS.get(eng) or CAST_VOICE_POOLS["vieneu_turbo"]
        out: list[tuple[str, str]] = []
        for vid in pool["male"]:
            reg = VIENEU_TURBO_VOICE_REGIONS.get(vid, {}).get("region", "")
            lbl = f"{vid} (Nam · {reg})" if reg else f"{vid} (Nam)"
            out.append((lbl, vid))
        for vid in pool["female"]:
            reg = VIENEU_TURBO_VOICE_REGIONS.get(vid, {}).get("region", "")
            lbl = f"{vid} (Nữ · {reg})" if reg else f"{vid} (Nữ)"
            out.append((lbl, vid))
        return out

    def list_voices(self, engine: Optional[str] = None) -> list[dict]:
        return [{"label": lbl, "id": vid} for lbl, vid in self._voices_for_engine(engine)]

    def list_voice_ids(self, engine: Optional[str] = None) -> list[str]:
        return [vid for _, vid in self._voices_for_engine(engine)]

    async def check_voicestudio(self, base_url: str = "http://127.0.0.1:3900") -> dict:
        try:
            r = await self._voicestudio_client.get(f"{base_url.rstrip('/')}/.well-known/voicestudio-speech", timeout=1.0)
            if r.status_code == 200:
                return {"connected": True, "url": base_url, "info": r.json()}
        except Exception:
            pass
        try:
            r = await self._voicestudio_client.get(f"{base_url.rstrip('/')}/engines/tts", timeout=1.0)
            if r.status_code == 200:
                return {"connected": True, "url": base_url, "engines": r.json()}
        except Exception:
            pass
        return {"connected": False, "url": base_url}

    def _select_vieneu_voice(self, voice_mode: str, gender: str, pinned_voice: Optional[str] = None) -> str:
        valid_ids = set(self.list_voice_ids("vieneu_turbo"))
        # 1. Explicit single-voice override in settings
        if voice_mode in valid_ids:
            return voice_mode
        if voice_mode == "female_north":
            return VIENEU_VOICE_MAP["female_north"]
        if voice_mode == "female_south":
            return VIENEU_VOICE_MAP["female_south"]
        if voice_mode == "male_north":
            return VIENEU_VOICE_MAP["male_north"]
        if voice_mode == "male_south":
            return VIENEU_VOICE_MAP["male_south"]
        # 2. Pinned per-character voice from SpeakerTracker (NEVER swaps on emotion!)
        if pinned_voice and (not valid_ids or pinned_voice in valid_ids):
            return pinned_voice
        # 3. Deterministic fallback by gender
        return VIENEU_VOICE_MAP["male_north"] if gender == "male" else VIENEU_VOICE_MAP["female_north"]

    def _select_vieneu_nano_voice(self, voice_mode: str, gender: str, pinned_voice: Optional[str] = None) -> str:
        nano_ids = set(self.list_voice_ids("vieneu_nano"))
        if voice_mode in nano_ids:
            return voice_mode
        if voice_mode == "female_north":
            return VIENEU_NANO_VOICE_MAP["female_north"]
        if voice_mode == "female_south":
            return VIENEU_NANO_VOICE_MAP["female_south"]
        if voice_mode == "male_north":
            return VIENEU_NANO_VOICE_MAP["male_north"]
        if voice_mode == "male_south":
            return VIENEU_NANO_VOICE_MAP["male_south"]
        if pinned_voice and (not nano_ids or pinned_voice in nano_ids):
            return pinned_voice
        return VIENEU_NANO_VOICE_MAP["male_north"] if gender == "male" else VIENEU_NANO_VOICE_MAP["female_north"]

    def _prepare_spoken_text_for_tts(self, text: str, inline_cue: str = "") -> str:
        """Clean markup and apply pre-G2P PronunciationDict ONLY on text fed to TTS (HUD subtitle untouched)."""
        cleaned = clean_tts_markup(text)
        spoken = self.pronunciation.apply(cleaned)
        if inline_cue and inline_cue not in spoken:
            spoken = f"{inline_cue} {spoken}".strip()
        return spoken

    def _synthesize_vieneu_sync(
        self,
        text: str,
        voice_mode: str,
        gender: str,
        emotion: str,
        inline_cue: str,
        ref_audio_16k: Optional[np.ndarray],
        use_nano: bool = False,
        target_speed: float = 1.00,
        emotion_intensity: float = 0.85,
        pinned_voice: Optional[str] = None,
        pitch_offset_st: float = 0.0,
        nano_steps: int = 4,
        use_d3: bool = False,
        allow_d3_download: bool = False,
        turbo_temperature: float = 0.80,
        clone_speaker_emb: Optional[np.ndarray] = None,
        clone_ref_codes: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, int, str]:
        emo_tempo = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["neutral"])[0]
        eff_tempo = 1.0 + (emo_tempo - 1.0) * float(np.clip(emotion_intensity, 0.0, 1.5))
        pitch_ratio = _compute_pitch_ratio(emotion, gender, emotion_intensity, pitch_offset_st)

        # Clean markup & apply pre-G2P PronunciationDict ONLY to TTS input (HUD subtitles remain crisp!)
        spoken_text = self._prepare_spoken_text_for_tts(text, inline_cue if not use_nano else "")
        segments = split_pauses(spoken_text) if has_pause_tags(spoken_text) else [(spoken_text, 0.0)]

        if use_nano:
            self._ensure_vieneu_nano()
            tts = self._vieneu_nano
            sr = int(getattr(tts, "sample_rate", 24000))
            neural_speed = float(np.clip((target_speed * eff_tempo) / max(pitch_ratio, 0.85), 0.84, 1.48))
            steps = int(np.clip(nano_steps, 3, 12))

            def _infer_nano_part(seg_txt: str, v_arg: str, ref_p: Optional[str]) -> np.ndarray:
                if ref_p:
                    return np.asarray(
                        tts.infer(seg_txt, ref_audio=ref_p, steps=steps, sway=-0.5, speed=neural_speed, max_chars=220, apply_watermark=False),
                        dtype=np.float32,
                    )
                return np.asarray(
                    tts.infer(seg_txt, voice=v_arg, steps=steps, sway=-0.5, speed=neural_speed, max_chars=220, apply_watermark=False),
                    dtype=np.float32,
                )

            ref_tmp: Optional[str] = None
            voice_name = self._select_vieneu_nano_voice(voice_mode, gender, pinned_voice)
            if voice_mode == "clone_actor" and ref_audio_16k is not None and len(ref_audio_16k) >= 16000 * 2:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    ref_tmp = tf.name
                sf.write(ref_tmp, ref_audio_16k[: 16000 * 5], 16000, subtype="PCM_16")
                voice_name = "Clone giọng diễn viên"
            try:
                pieces: list[np.ndarray] = []
                for seg_txt, pause_s in segments:
                    if seg_txt:
                        pieces.append(_infer_nano_part(seg_txt, voice_name, ref_tmp))
                    if pause_s > 0.0:
                        pieces.append(np.zeros(int(round(pause_s * sr)), dtype=np.float32))
                wav = np.concatenate(pieces) if len(pieces) > 1 else (pieces[0] if pieces else np.zeros(0, dtype=np.float32))
                return wav.astype(np.float32), sr, voice_name
            finally:
                if ref_tmp:
                    try:
                        os.unlink(ref_tmp)
                    except OSError:
                        pass

        # VieNeu-TTS v3 Turbo (int8) or opt-in Blaze AI v3-Turbo-d3 (fp32)
        if use_d3:
            if self._vieneu_turbo_d3 is None:
                self.warmup_vieneu_turbo_d3(allow_download=allow_d3_download)
            tts = self._vieneu_turbo_d3
            self.sync_cit_custom_voices(target_tts=tts)
        else:
            if self._vieneu_turbo is None:
                self.warmup_vieneu_turbo()
            tts = self._vieneu_turbo
            self.sync_cit_custom_voices(target_tts=tts)

        sr = int(getattr(tts, "sample_rate", 48000))
        temp = float(np.clip(turbo_temperature, 0.4, 1.1))

        # Zero-Disk Actor Voice Cloning: use pre-enrolled `(speaker_emb, ref_codes)` from `vod_cast`
        # OR enroll in-memory `np.ndarray` directly via `tts.engine.prepare_reference(arr, sr=16000, denoise=True)`!
        voice_arg: object
        voice_label_out: str
        if clone_speaker_emb is not None:
            voice_arg = {
                "speaker_emb": np.asarray(clone_speaker_emb, dtype=np.float32),
                "codes": _strip_encoder_pad_frame(clone_ref_codes) if clone_ref_codes is not None else None,
            }
            voice_label_out = pinned_voice or "Clone giọng diễn viên"
        elif voice_mode == "clone_actor" and ref_audio_16k is not None and len(ref_audio_16k) >= 16000 * 2:
            try:
                s_emb, r_codes = self.enroll_actor_reference(
                    ref_audio_16k[: 16000 * 6], sr=16000, denoise=True, target_tts=tts
                )
                voice_arg = {"speaker_emb": s_emb, "codes": r_codes}
                voice_label_out = "Clone giọng diễn viên"
            except Exception:
                v_name = self._select_vieneu_voice(voice_mode, gender, pinned_voice)
                voice_arg = v_name
                voice_label_out = v_name
        else:
            v_name = self._select_vieneu_voice(voice_mode, gender, pinned_voice)
            voice_arg = v_name
            voice_label_out = v_name

        pieces_t: list[np.ndarray] = []
        for seg_txt, pause_s in segments:
            if seg_txt:
                part_wav = tts.infer(seg_txt, voice=voice_arg, temperature=temp, apply_watermark=False)
                pieces_t.append(np.asarray(part_wav, dtype=np.float32))
            if pause_s > 0.0:
                pieces_t.append(np.zeros(int(round(pause_s * sr)), dtype=np.float32))
        wav = np.concatenate(pieces_t) if len(pieces_t) > 1 else (pieces_t[0] if pieces_t else np.zeros(0, dtype=np.float32))
        return wav.astype(np.float32), sr, voice_label_out

    async def _synthesize_voicestudio(
        self,
        text: str,
        base_url: str,
        emotion: str,
        inline_cue: str,
        ref_audio_16k: Optional[np.ndarray],
        clone_actor: bool,
    ) -> tuple[np.ndarray, int, str]:
        tag_text = text
        if inline_cue == "[cười]":
            tag_text = f"[laughter] {tag_text}"
        elif inline_cue == "[thở dài]":
            tag_text = f"[sigh] {tag_text}"
        if emotion in ("angry", "excited"):
            tag_text = f"[fast]{tag_text}[/fast]"
        elif emotion in ("sad", "tender"):
            tag_text = f"[slow]{tag_text}[/slow]"

        payload = {
            "text": tag_text,
            "language": "vi",
            "style": "whisper" if emotion == "whisper" else "",
        }
        url = f"{base_url.rstrip('/')}/generate"
        if clone_actor and ref_audio_16k is not None and len(ref_audio_16k) >= 16000 * 2:
            buf = io.BytesIO()
            sf.write(buf, ref_audio_16k[: 16000 * 6], 16000, format="WAV", subtype="PCM_16")
            files = {"ref_audio": ("actor.wav", buf.getvalue(), "audio/wav")}
            r = await self._voicestudio_client.post(url, data=payload, files=files)
        else:
            r = await self._voicestudio_client.post(url, json=payload)
        r.raise_for_status()
        audio, sr = sf.read(io.BytesIO(r.content), dtype="float32")
        return np.asarray(audio, dtype=np.float32), int(sr), "VoiceStudio (OmniVoice)"

    async def _synthesize_edge_tts(
        self,
        text: str,
        voice_mode: str,
        gender: str,
        emotion: str,
        target_speed: float = 1.05,
        pitch_offset_st: float = 0.0,
        pinned_voice: Optional[str] = None,
    ) -> tuple[np.ndarray, int, str]:
        import edge_tts

        valid_edge = {"vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural"}
        if voice_mode in valid_edge:
            voice = voice_mode
        elif voice_mode in ("male_north", "male_south"):
            voice = "vi-VN-NamMinhNeural"
        elif voice_mode in ("female_north", "female_south"):
            voice = "vi-VN-HoaiMyNeural"
        elif pinned_voice in valid_edge:
            voice = pinned_voice
        else:
            voice = "vi-VN-NamMinhNeural" if gender == "male" else "vi-VN-HoaiMyNeural"
        is_male = (voice == "vi-VN-NamMinhNeural")
        emo_map = {
            "angry":     (10,  4 if not is_male else -4, "+16%"),
            "excited":   (9,   6, "+10%"),
            "happy":     (6,   5, "+8%"),
            "sad":       (-9, -6, "-10%"),
            "fearful":   (10,  7, "+0%"),
            "whisper":   (-7, -5, "-20%"),
            "tender":    (-7, -3, "-6%"),
            "sarcastic": (-4,  3, "+4%"),
            "neutral":   (2,   0, "+0%"),
        }
        r_pct, p_hz, vol = emo_map.get(emotion, emo_map["neutral"])
        rate_total = int(np.clip(r_pct + (target_speed - 1.0) * 100.0, -25, 35))
        pitch_total = int(np.clip(p_hz + round(pitch_offset_st * 6.0), -18, 18))
        rate_str = f"{rate_total:+d}%"
        pitch_str = f"{pitch_total:+d}Hz"

        comm = edge_tts.Communicate(text, voice=voice, rate=rate_str, pitch=pitch_str, volume=vol)
        mp3_chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3_chunks.append(chunk["data"])
        if not mp3_chunks:
            raise RuntimeError("Edge-TTS returned empty audio")
        mp3_bytes = b"".join(mp3_chunks)

        def _decode_mp3(data: bytes) -> tuple[np.ndarray, int]:
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ar", "48000", "-ac", "1", "-f", "wav", "pipe:1"],
                input=data,
                capture_output=True,
                check=True,
                timeout=5.0,
            )
            arr, sr_out = sf.read(io.BytesIO(proc.stdout), dtype="float32")
            return np.asarray(arr, dtype=np.float32), int(sr_out)

        audio, sr = await asyncio.to_thread(_decode_mp3, mp3_bytes)
        return audio, sr, voice

    async def synthesize(
        self,
        vi_text: str,
        emotion: str = "neutral",
        inline_cue: str = "",
        acoustic: Optional[AcousticProfile] = None,
        engine: str = "vieneu_turbo",
        voice_mode: str = "auto_gender",
        emotion_intensity: float = 0.85,
        target_speed: float = 1.00,
        volume_scale: float = 1.0,
        voicestudio_url: str = "http://127.0.0.1:3900",
        voicestudio_clone_actor: bool = True,
        ref_audio_16k: Optional[np.ndarray] = None,
        pinned_voice: Optional[str] = None,
        pitch_offset_st: float = 0.0,
        nano_steps: int = 4,
        max_duration_s: Optional[float] = None,
        turbo_temperature: float = 0.80,
        allow_d3_download: bool = False,
        clone_speaker_emb: Optional[np.ndarray] = None,
        clone_ref_codes: Optional[np.ndarray] = None,
    ) -> SynthesisResult:
        t0 = time.time()
        gender = acoustic.gender if acoustic else "female"
        used_engine = engine
        is_fallback = False

        try:
            if engine in self._custom_backends:
                raw_audio, sr, voice_used = await self._custom_backends[engine](
                    text=vi_text,
                    voice_mode=voice_mode,
                    gender=gender,
                    emotion=emotion,
                    target_speed=target_speed,
                    pinned_voice=pinned_voice,
                    ref_audio_16k=ref_audio_16k,
                )
            elif engine == "voicestudio":
                raw_audio, sr, voice_used = await self._synthesize_voicestudio(
                    vi_text, voicestudio_url, emotion, inline_cue, ref_audio_16k, voicestudio_clone_actor
                )
            elif engine == "edge_tts":
                raw_audio, sr, voice_used = await self._synthesize_edge_tts(
                    vi_text, voice_mode, gender, emotion, target_speed, pitch_offset_st, pinned_voice=pinned_voice
                )
            elif engine == "vieneu_nano":
                async with self._lock:
                    raw_audio, sr, voice_used = await asyncio.to_thread(
                        self._synthesize_vieneu_sync,
                        vi_text, voice_mode, gender, emotion, inline_cue, ref_audio_16k,
                        True, target_speed, emotion_intensity, pinned_voice, pitch_offset_st, nano_steps,
                    )
            else:
                use_d3 = engine == "vieneu_turbo_d3"
                async with self._lock:
                    raw_audio, sr, voice_used = await asyncio.to_thread(
                        self._synthesize_vieneu_sync,
                        vi_text, voice_mode, gender, emotion, inline_cue, ref_audio_16k,
                        False, target_speed, emotion_intensity, pinned_voice, pitch_offset_st, nano_steps,
                        use_d3, allow_d3_download, turbo_temperature, clone_speaker_emb, clone_ref_codes,
                    )
        except Exception:
            is_fallback = True
            if engine == "vieneu_turbo_d3":
                # Keep 48kHz Studio fidelity if opt-in Blaze AI d3 is unavailable, while marking `is_fallback=True` (F18)!
                used_engine = "vieneu_turbo (fallback)"
                async with self._lock:
                    raw_audio, sr, voice_used = await asyncio.to_thread(
                        self._synthesize_vieneu_sync,
                        vi_text, voice_mode, gender, emotion, inline_cue, ref_audio_16k,
                        False, target_speed, emotion_intensity, pinned_voice, pitch_offset_st, nano_steps,
                        False, False, turbo_temperature, clone_speaker_emb, clone_ref_codes,
                    )
            else:
                used_engine = "vieneu_nano (fallback)"
                async with self._lock:
                    raw_audio, sr, voice_used = await asyncio.to_thread(
                        self._synthesize_vieneu_sync,
                        vi_text, voice_mode, gender, emotion, inline_cue, ref_audio_16k,
                        True, target_speed, emotion_intensity, pinned_voice, pitch_offset_st, nano_steps,
                    )

        # Pure Studio 48kHz Signal Path for VieNeu-TTS v3 Turbo / Blaze AI d3 (zero destructive DSP!)
        if used_engine in ("vieneu_turbo", "vieneu_turbo_d3", "vieneu_turbo (fallback)"):
            wav_bytes, flac_bytes, out_sr, dur, raw_dur, wsola_rate = await asyncio.to_thread(
                _apply_pure_studio_48k,
                raw_audio,
                sr,
                volume_scale,
                48000,
                target_speed,
                max_duration_s,
                emotion,
                emotion_intensity,
            )
            if not has_pause_tags(vi_text):
                self.observe_voice_rate(voice_used, vi_text, raw_dur)
        else:
            # Edge-TTS already applied pitch/rate in SSML; avoid double pitch shifting for edge_tts
            eff_pitch_offset = 0.0 if used_engine == "edge_tts" else pitch_offset_st
            eff_intensity = 0.25 if used_engine == "edge_tts" else emotion_intensity
            raw_dur = len(raw_audio) / float(max(sr, 1))
            wsola_rate = 1.0
            wav_bytes, out_sr, dur = await asyncio.to_thread(
                _apply_cinema_prosody_fast,
                raw_audio,
                sr,
                emotion,
                gender,
                eff_intensity,
                volume_scale,
                eff_pitch_offset,
                48000,
                max_duration_s,
            )
            flac_bytes = await asyncio.to_thread(wav_to_flac_bytes, wav_bytes)

        return SynthesisResult(
            wav_bytes=wav_bytes,
            sample_rate=out_sr,
            duration_s=round(dur, 2),
            voice_used=voice_used,
            engine_used=used_engine,
            latency_s=round(time.time() - t0, 3),
            flac_bytes=flac_bytes,
            is_fallback=is_fallback,
            raw_duration_s=round(raw_dur, 3),
            wsola_rate=round(wsola_rate, 3),
        )

    async def synthesize_stream(
        self,
        vi_text: str,
        emotion: str = "neutral",
        inline_cue: str = "",
        acoustic: Optional[AcousticProfile] = None,
        engine: str = "vieneu_turbo",
        voice_mode: str = "auto_gender",
        emotion_intensity: float = 0.85,
        target_speed: float = 1.00,
        volume_scale: float = 1.0,
        pinned_voice: Optional[str] = None,
        pitch_offset_st: float = 0.0,
        nano_steps: int = 4,
        backlog: int = 0,
        allow_backlog_downgrade: bool = True,
    ) -> AsyncIterator[SynthesisStreamChunk]:
        """
        Stateful Streaming TTS (`.infer_stream()`):
        - v5.0 Pure 48kHz Studio path for `vieneu_turbo` (zero low-pass / pitch warp / tanh distortion).
        - `allow_backlog_downgrade=False` (used by Pipeline/VOD) guarantees Turbo NEVER mutates character
          voices mid-movie to Nano `steps=3`!
        """
        t0 = time.time()
        gender = acoustic.gender if acoustic else "female"

        eff_engine = (
            "vieneu_nano"
            if (allow_backlog_downgrade and backlog >= 2 and engine == "vieneu_turbo")
            else engine
        )
        target_sr = 48000
        pure_studio = eff_engine in ("vieneu_turbo", "vieneu_turbo_d3")

        _, _, _, gain_db, hp_hz, lp_hz, eq_bands = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["neutral"])
        intensity = float(np.clip(emotion_intensity, 0.0, 1.5))
        pitch_ratio = 1.0 if pure_studio else _compute_pitch_ratio(emotion, gender, intensity, pitch_offset_st)

        sos_mat: Optional[np.ndarray] = None
        sos_zi: Optional[np.ndarray] = None
        if not pure_studio and intensity > 0.05:
            sos_list: list[np.ndarray] = []
            nyq = target_sr * 0.5
            if hp_hz and 20.0 < hp_hz < nyq * 0.8:
                sos_list.append(butter(2, hp_hz / nyq, btype="high", output="sos"))
            if lp_hz and 500.0 < lp_hz < nyq * 0.9:
                sos_list.append(butter(2, lp_hz / nyq, btype="low", output="sos"))
            for f0, q, g_db in eq_bands:
                if 50.0 < f0 < nyq * 0.85:
                    sos_list.append(_biquad_peaking_sos(float(target_sr), f0, q, g_db * min(intensity, 1.25)))
            if sos_list:
                sos_mat = np.vstack(sos_list)
                sos_zi = np.zeros((sos_mat.shape[0], 2), dtype=np.float64)

        final_gain_db = float(np.clip((0.0 if pure_studio else gain_db * intensity) + 20.0 * np.log10(max(volume_scale, 0.1)), -12.0, 9.0))
        gain_lin = float(10.0 ** (final_gain_db / 20.0))

        def _dsp_chunk(raw_arr: np.ndarray, in_sr: int, is_first_ch: bool, is_last_ch: bool) -> tuple[bytes, float]:
            nonlocal sos_zi
            arr = np.asarray(raw_arr, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=-1)
            if is_first_ch:
                nz = np.where(np.abs(arr) > 0.008)[0]
                if len(nz) > 0:
                    arr = arr[max(int(nz[0]) - int(in_sr * 0.035), 0) :]
            if len(arr) < 32:
                return b"", 0.0

            eff_in_sr = max(int(round(in_sr * pitch_ratio)), 8000)
            y = soxr.resample(arr, eff_in_sr, target_sr, quality="HQ").astype(np.float32) if eff_in_sr != target_sr else arr.copy()

            if sos_mat is not None and sos_zi is not None and len(y) > 8:
                y_f64, sos_zi = sosfilt(sos_mat, y.astype(np.float64), zi=sos_zi)
                y = y_f64.astype(np.float32)

            y = y * gain_lin
            peak = float(np.max(np.abs(y)) + 1e-9)
            if pure_studio:
                if peak > 0.94:
                    y = y * (0.94 / peak)
            else:
                if peak > 0.92:
                    y = np.tanh((y / peak) * 1.25) / np.tanh(1.25) * 0.92
                y = np.clip(y, -0.96, 0.96)

            fade_n = min(int(target_sr * 0.004), len(y) // 4)
            if fade_n > 4:
                ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                if is_first_ch:
                    y[:fade_n] *= ramp
                if is_last_ch:
                    y[-fade_n:] *= ramp[::-1]

            buf = io.BytesIO()
            sf.write(buf, y, target_sr, format="WAV", subtype="PCM_16")
            return buf.getvalue(), len(y) / float(target_sr)

        if eff_engine in self._custom_stream_backends:
            ttfa_val = 0.0
            first_flag = True
            async for raw_c, sr_c, v_used in self._custom_stream_backends[eff_engine](
                text=vi_text, voice_mode=voice_mode, gender=gender, emotion=emotion, pinned_voice=pinned_voice
            ):
                if first_flag:
                    ttfa_val = round(time.time() - t0, 3)
                wb, dur = await asyncio.to_thread(_dsp_chunk, raw_c, sr_c, first_flag, False)
                if wb:
                    yield SynthesisStreamChunk(wb, target_sr, round(dur, 3), v_used, eff_engine, first_flag, False, ttfa_val)
                    first_flag = False
            return

        if eff_engine not in ("vieneu_turbo", "vieneu_nano"):
            single = await self.synthesize(
                vi_text=vi_text, emotion=emotion, inline_cue=inline_cue, acoustic=acoustic,
                engine=eff_engine, voice_mode=voice_mode, emotion_intensity=emotion_intensity,
                target_speed=target_speed, volume_scale=volume_scale, pinned_voice=pinned_voice,
                pitch_offset_st=pitch_offset_st, nano_steps=nano_steps,
            )
            yield SynthesisStreamChunk(
                single.wav_bytes, single.sample_rate, single.duration_s,
                single.voice_used, single.engine_used, True, True, single.latency_s,
            )
            return

        if eff_engine == "vieneu_nano":
            self._ensure_vieneu_nano()
        elif eff_engine == "vieneu_turbo" and self._vieneu_turbo is None:
            await asyncio.to_thread(self.warmup_vieneu_turbo)

        t_infer_start = time.time()
        q: asyncio.Queue[Optional[tuple[np.ndarray, int, str]]] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _produce_stream() -> None:
            try:
                if eff_engine == "vieneu_nano":
                    tts = self._vieneu_nano
                    sr_in = int(getattr(tts, "sample_rate", 24000))
                    v_name = self._select_vieneu_nano_voice(voice_mode, gender, pinned_voice)
                    emo_tempo = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["neutral"])[0]
                    eff_t = 1.0 + (emo_tempo - 1.0) * intensity
                    n_spd = float(np.clip((target_speed * eff_t) / max(pitch_ratio, 0.85), 0.84, 1.48))
                    st_cnt = 3 if (allow_backlog_downgrade and backlog >= 2) else int(np.clip(nano_steps, 3, 12))
                    spoken_nano = self._prepare_spoken_text_for_tts(vi_text)
                    for ch_arr in tts.infer_stream(
                        spoken_nano, voice=v_name, steps=st_cnt, sway=-0.5, speed=n_spd, apply_watermark=False
                    ):
                        loop.call_soon_threadsafe(q.put_nowait, (np.asarray(ch_arr, dtype=np.float32), sr_in, v_name))
                else:
                    tts = self._vieneu_turbo
                    self.sync_cit_custom_voices(target_tts=tts)
                    sr_in = int(getattr(tts, "sample_rate", 48000))
                    v_name = self._select_vieneu_voice(voice_mode, gender, pinned_voice)
                    spoken = self._prepare_spoken_text_for_tts(vi_text, inline_cue)
                    for ch_arr in tts.infer_stream(spoken, voice=v_name, temperature=0.80, apply_watermark=False):
                        loop.call_soon_threadsafe(q.put_nowait, (np.asarray(ch_arr, dtype=np.float32), sr_in, v_name))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        async with self._lock:
            prod_fut = asyncio.create_task(asyncio.to_thread(_produce_stream))
            pending_item = await q.get()
            is_first = True
            ttfa_s = 0.0
            while pending_item is not None:
                raw_arr, sr_in, v_used = pending_item
                if is_first:
                    ttfa_s = round(time.time() - t_infer_start, 3)
                next_item = await q.get()
                is_last = next_item is None
                wb, dur = await asyncio.to_thread(_dsp_chunk, raw_arr, sr_in, is_first, is_last)
                if wb:
                    yield SynthesisStreamChunk(
                        wav_bytes=wb,
                        sample_rate=target_sr,
                        duration_s=round(dur, 3),
                        voice_used=v_used,
                        engine_used=eff_engine,
                        is_first=is_first,
                        is_last=is_last,
                        ttfa_s=ttfa_s,
                    )
                    is_first = False
                pending_item = next_item
            await prod_fut
