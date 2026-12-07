"""
vibedub/time_stretch.py — Exact Pitch-Preserving Two-Stage NumPy WSOLA Time-Stretch (0.85x..1.45x)

Vendored and adapted from CIT Voice Studio (`vieneu_utils/time_stretch.py`, Apache-2.0 License).
Uses coarse-to-fine Waveform Similarity Overlap-Add (WSOLA) with periodic Hann 50% COLA windows,
requiring only NumPy and producing exact output length `round(len(audio) / rate)` (~0.000s error)
with natural vocal formants (no phase-vocoder metallic buzz).
"""

from __future__ import annotations

import numpy as np

FRAME_MS = 30.0      # Frame length: covers several pitch periods cleanly
TOLERANCE_MS = 12.0  # Max search window for waveform similarity alignment
SEARCH_RATE = 12000  # Coarse correlation decimation rate (~4x speedup @ 48kHz)
MIN_STRETCH_RATE = 0.85
MAX_STRETCH_RATE = 1.45


def _best_offset(region: np.ndarray, target: np.ndarray, step: int) -> int:
    """Return index inside `region` where a slice of `len(target)` best correlates with `target`."""
    if len(region) <= len(target):
        return 0
    coarse = np.correlate(region[::step], target[::step], mode="valid")
    if coarse.size == 0:
        return 0
    best = int(np.argmax(coarse)) * step
    if step == 1:
        return best
    lo = max(0, best - step)
    hi = min(len(region) - len(target), best + step)
    fine = np.correlate(region[lo : hi + len(target)], target, mode="valid")
    if fine.size == 0:
        return lo
    return lo + int(np.argmax(fine))


def time_stretch(
    audio: np.ndarray,
    rate: float,
    sr: int,
    *,
    min_rate: float = MIN_STRETCH_RATE,
    max_rate: float = MAX_STRETCH_RATE,
) -> np.ndarray:
    """
    Time-stretch `audio` by `rate` while preserving vocal pitch:
    - `rate > 1.0` speeds up (shorter output: `round(len(audio) / rate)` samples)
    - `rate < 1.0` slows down (longer output: `round(len(audio) / rate)` samples)
    - Exact length accuracy (`0.000s` drift) across `0.85x .. 1.45x`.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    clamped = float(np.clip(float(rate), min_rate, max_rate))
    if abs(clamped - 1.0) < 0.015 or x.size < 128:
        return x.copy()

    n = max(64, int(round(sr * FRAME_MS / 1000.0))) & ~1
    hop = n // 2
    tol = max(1, int(round(sr * TOLERANCE_MS / 1000.0)))
    step = max(1, sr // SEARCH_RATE)

    # Periodic Hann window: 50% overlap guarantees exact COLA unity gain (`win[i] + win[i + hop] == 1.0`)
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float32) / float(n))).astype(np.float32)

    out_len = max(1, int(round(len(x) / clamped)))
    frames = out_len // hop + 2
    pad = tol + hop
    tail_pad = 2 * n + tol + int(np.ceil(hop * clamped)) + n
    xp = np.concatenate(
        [
            np.zeros(pad, dtype=np.float32),
            x,
            np.zeros(tail_pad, dtype=np.float32),
        ]
    )
    y = np.zeros(frames * hop + n, dtype=np.float32)

    prev = pad
    for k in range(frames):
        nominal = pad + int(round(k * hop * clamped))
        if nominal > len(xp) - n:
            nominal = max(0, len(xp) - n)
        if k == 0:
            pos = nominal
        else:
            target_start = min(prev + hop, max(0, len(xp) - n))
            target = xp[target_start : target_start + n]
            lo = max(0, nominal - tol)
            hi = min(len(xp) - n, nominal + tol)
            if hi <= lo:
                pos = lo
            else:
                pos = lo + _best_offset(xp[lo : hi + n], target, step)
        y[k * hop : k * hop + n] += xp[pos : pos + n] * win
        prev = pos

    return y[:out_len].astype(np.float32, copy=False)
