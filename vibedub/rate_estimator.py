# vibedub/rate_estimator.py — Punctuation-Pause & Expansion-Aware Pre-TTS Isochrony RateEstimator (v4.1)
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

DEFAULT_SYLLABLES_PER_TOKEN = 1.0
DEFAULT_SYLLABLES_PER_SECOND = 3.65
DEFAULT_CHARS_PER_SECOND = 13.5
DEFAULT_MAX_RATE_PERCENT = 65
DEFAULT_MIN_RATE_PERCENT = -50
DEFAULT_MIN_SEGMENT_DURATION_SECONDS = 0.40
DEFAULT_DURATION_TOLERANCE = 1.0
DEFAULT_TARGET_DURATION_RATIO = 0.94

# Ported directly from LiveTube-Voice-Dubber/src/runtime/rate-estimator.ts
COMMA_PAUSE_SECONDS = 0.12
STRONG_PUNCTUATION_PAUSE_SECONDS = 0.22

DEFAULT_MIN_TIMEOUT_MS = 15_000
DEFAULT_MAX_TIMEOUT_MS = 45_000

_COMMA_RE = re.compile(r"[,，、]")
_STRONG_PUNCT_RE = re.compile(r"[.!?;:。！？；：…]")


@dataclass
class RateEstimate:
    rate: str
    speed_multiplier: float
    base_rate: str
    base_rate_percent: int
    final_rate_percent: int
    speedup_percent: int
    token_count: int
    source_token_count: int
    char_count: int
    source_char_count: int
    translation_expansion_ratio: float
    text_length: int
    estimated_syllables: float
    punctuation_pause_seconds: float
    estimated_duration_seconds: float
    segment_duration_seconds: float
    target_duration_seconds: float
    clamped: bool
    enabled: bool


def estimate_punctuation_pause_seconds(text: str) -> float:
    norm = _normalize_text(text)
    if not norm:
        return 0.0
    comma_pauses = len(_COMMA_RE.findall(norm)) * COMMA_PAUSE_SECONDS
    strong_pauses = len(_STRONG_PUNCT_RE.findall(norm)) * STRONG_PUNCTUATION_PAUSE_SECONDS
    return round(comma_pauses + strong_pauses, 4)


def calculate_adaptive_target_duration_ratio(base_ratio: float, translation_expansion_ratio: float) -> float:
    if not math.isfinite(translation_expansion_ratio) or translation_expansion_ratio <= 1.15:
        return _clamp(base_ratio, 0.86, 1.0)
    expansion_headroom = _clamp((translation_expansion_ratio - 1.15) * 0.12, 0.0, 0.08)
    return _clamp(base_ratio - expansion_headroom, 0.86, 1.0)


def parse_rate_percent(rate: str) -> int:
    norm = _normalize_rate(rate)
    try:
        return int(norm.replace("%", ""))
    except ValueError:
        return 0


def format_rate_percent(percent: float) -> str:
    rounded = int(round(percent))
    return f"+{rounded}%" if rounded >= 0 else f"{rounded}%"


def estimate_rate_details(
    translated_text: str,
    segment_duration_seconds: float,
    source_text: str = "",
    base_rate: str = "+0%",
    base_speed_multiplier: Optional[float] = None,
    enabled: bool = True,
    syllables_per_token: float = DEFAULT_SYLLABLES_PER_TOKEN,
    syllables_per_second: float = DEFAULT_SYLLABLES_PER_SECOND,
    chars_per_second: float = DEFAULT_CHARS_PER_SECOND,
    max_rate_percent: int = DEFAULT_MAX_RATE_PERCENT,
    min_rate_percent: int = DEFAULT_MIN_RATE_PERCENT,
    min_segment_duration_seconds: float = DEFAULT_MIN_SEGMENT_DURATION_SECONDS,
    duration_tolerance: float = DEFAULT_DURATION_TOLERANCE,
    target_duration_ratio: float = DEFAULT_TARGET_DURATION_RATIO,
    backlog: int = 0,
) -> RateEstimate:
    norm_text = _normalize_text(translated_text)
    norm_src = _normalize_text(source_text)
    token_count = _count_tokens(norm_text)
    source_token_count = _count_tokens(norm_src)
    char_count = _count_non_space_chars(norm_text)
    source_char_count = _count_non_space_chars(norm_src)

    expansion_ratio = (char_count / float(source_char_count)) if source_char_count > 0 else 1.0

    if base_speed_multiplier is not None:
        base_rate_percent = int(round((float(base_speed_multiplier) - 1.0) * 100.0))
        norm_base_rate = format_rate_percent(base_rate_percent)
    else:
        norm_base_rate = _normalize_rate(base_rate)
        base_rate_percent = parse_rate_percent(norm_base_rate)

    safe_seg_dur = max(0.0, float(segment_duration_seconds)) if math.isfinite(segment_duration_seconds) else 0.0
    adaptive_ratio = calculate_adaptive_target_duration_ratio(target_duration_ratio, expansion_ratio)

    estimated_syllables = token_count * syllables_per_token
    syllable_dur = (estimated_syllables / syllables_per_second) if syllables_per_second > 0 else 0.0
    char_dur = (char_count / chars_per_second) if chars_per_second > 0 else 0.0
    punct_pause_s = estimate_punctuation_pause_seconds(norm_text)
    estimated_dur = max(syllable_dur, char_dur) + punct_pause_s

    target_dur = max(min_segment_duration_seconds, safe_seg_dur * adaptive_ratio) if safe_seg_dur > 0 else 0.0

    requested_speedup_pct = 0
    if (
        enabled
        and token_count > 0
        and safe_seg_dur >= min_segment_duration_seconds
        and target_dur > 0
        and estimated_dur > target_dur * duration_tolerance
    ):
        speedup_ratio = estimated_dur / target_dur
        requested_speedup_pct = max(0, int(math.ceil((speedup_ratio - 1.0) * 100.0)))

    # v5.0 Fix F14: Do NOT double-compound `base_rate_percent` on top of `requested_speedup_pct`!
    # `estimated_dur` is already computed at 1.0x; take max(base_rate_percent, needed_pct) + backlog boost.
    if requested_speedup_pct > 0:
        unclamped_final_pct = max(base_rate_percent, requested_speedup_pct)
    else:
        unclamped_final_pct = base_rate_percent

    if backlog >= 2:
        unclamped_final_pct += 12
    elif backlog == 1:
        unclamped_final_pct += 5

    final_pct = int(_clamp(unclamped_final_pct, min_rate_percent, max_rate_percent))
    speedup_pct = max(0, final_pct - base_rate_percent)
    speed_mult = round(max(0.50, 1.0 + final_pct / 100.0), 4)

    return RateEstimate(
        rate=format_rate_percent(final_pct),
        speed_multiplier=speed_mult,
        base_rate=norm_base_rate,
        base_rate_percent=base_rate_percent,
        final_rate_percent=final_pct,
        speedup_percent=speedup_pct,
        token_count=token_count,
        source_token_count=source_token_count,
        char_count=char_count,
        source_char_count=source_char_count,
        translation_expansion_ratio=round(expansion_ratio, 4),
        text_length=len(norm_text),
        estimated_syllables=estimated_syllables,
        punctuation_pause_seconds=punct_pause_s,
        estimated_duration_seconds=round(estimated_dur, 4),
        segment_duration_seconds=round(safe_seg_dur, 4),
        target_duration_seconds=round(target_dur, 4),
        clamped=(final_pct != unclamped_final_pct),
        enabled=enabled,
    )


def estimate_rate(translated_text: str, segment_duration_seconds: float, source_text: str = "") -> str:
    return estimate_rate_details(translated_text, segment_duration_seconds, source_text=source_text).rate


def estimate_tts_timeout_ms(
    translated_text: str,
    estimate: RateEstimate,
    min_timeout_ms: int = DEFAULT_MIN_TIMEOUT_MS,
    max_timeout_ms: int = DEFAULT_MAX_TIMEOUT_MS,
) -> int:
    norm_text = _normalize_text(translated_text)
    rate_mult = max(0.5, 1.0 + (estimate.final_rate_percent / 100.0))
    eff_audio_ms = (estimate.estimated_duration_seconds / rate_mult) * 1000.0
    dur_timeout_ms = eff_audio_ms * 2.0 + 5_000.0
    len_timeout_ms = len(norm_text) * 45.0 + 5_000.0
    timeout_ms = int(math.ceil(max(float(min_timeout_ms), dur_timeout_ms, len_timeout_ms)))
    return int(_clamp(timeout_ms, min_timeout_ms, max_timeout_ms))


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    return len([w for w in text.split(" ") if w])


def _count_non_space_chars(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def _normalize_rate(rate: str) -> str:
    trimmed = (rate or "").strip()
    if not trimmed:
        return "+0%"
    with_pct = trimmed if trimmed.endswith("%") else f"{trimmed}%"
    if with_pct.startswith(("+", "-")):
        return with_pct
    return f"+{with_pct}"


def compute_slot_budget(
    start_s: float,
    end_s: float,
    next_start_s: Optional[float] = None,
    *,
    tight_gap_s: float = 0.25,
    tight_guard_s: float = 0.035,
    borrow_gap_min_s: float = 0.30,
    borrow_ratio: float = 0.68,
    max_borrow_s: float = 0.85,
) -> float:
    """
    v5.0 Exact Closed-Loop Slot Isochrony (`F14`):
    - Back-to-back dialogue (`gap < 0.25s`): hard ceiling `(next_start_s - start_s) - 0.035s`
      so Speaker A always finishes 35ms BEFORE Speaker B opens their mouth!
    - Natural silence after line (`gap >= 0.30s`): borrows `min(0.68 * gap, 0.85s)` so Vietnamese
      voice stays relaxed and expressive around 1.0x–1.15x instead of rushing at 1.48x!
    """
    raw_dur = max(float(end_s) - float(start_s), 0.45)
    if next_start_s is None or not math.isfinite(float(next_start_s)):
        return round(raw_dur + 0.55, 3)

    gap = float(next_start_s) - float(end_s)
    avail_to_next = max(float(next_start_s) - float(start_s) - tight_guard_s, 0.45)
    if gap < tight_gap_s:
        return round(avail_to_next, 3)
    if gap >= borrow_gap_min_s:
        borrow = min(gap * borrow_ratio, max_borrow_s)
        return round(min(raw_dur + borrow, avail_to_next), 3)
    return round(min(raw_dur, avail_to_next), 3)


_VN_CONDENSER_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bvề cơ bản thì\s+", re.IGNORECASE), ""),
    (re.compile(r"\bnói chung thì\s+", re.IGNORECASE), ""),
    (re.compile(r"\bcó thể nói rằng\s+", re.IGNORECASE), ""),
    (re.compile(r"\bnói một cách khác,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\btrên thực tế thì\s+", re.IGNORECASE), "thực tế "),
    (re.compile(r"\bthực sự là\s+", re.IGNORECASE), "thật sự "),
    (re.compile(r"\bmột cách\s+(?=[a-zà-ỹ]{2,})", re.IGNORECASE), ""),
    (re.compile(r"\bđang tiến hành\s+", re.IGNORECASE), "đang "),
    (re.compile(r"\bcái việc mà\s+", re.IGNORECASE), "việc "),
    (re.compile(r"\brất là\s+", re.IGNORECASE), "rất "),
    (re.compile(r"\bchính là\s+", re.IGNORECASE), "là "),
    (re.compile(r"\bđã và đang\s+", re.IGNORECASE), "đang "),
]


def condense_vietnamese_for_slot(
    vi_text: str,
    budget_s: float,
    *,
    syl_per_sec: float = 4.15,
    trigger_ratio: float = 1.18,
) -> str:
    """
    Cinema Condenser (`F14`): when Vietnamese dubbing exceeds `budget_s * 1.18`, gently trims
    verbose filler words before TTS so single-pass WSOLA stays near natural `1.0x..1.20x`.
    """
    t = _normalize_text(vi_text)
    if not t or budget_s <= 0.4:
        return t
    est_s = _count_tokens(t) / max(syl_per_sec, 2.5) + estimate_punctuation_pause_seconds(t)
    if est_s <= budget_s * trigger_ratio:
        return t

    out = t
    for rx, rep in _VN_CONDENSER_RULES:
        out = rx.sub(rep, out)
        out = re.sub(r"\s+", " ", out).strip()
        cur_est = _count_tokens(out) / max(syl_per_sec, 2.5) + estimate_punctuation_pause_seconds(out)
        if cur_est <= budget_s * 1.08:
            break

    if out and out[0].islower() and t[0].isupper():
        out = out[0].upper() + out[1:]
    return out or t


def _clamp(val: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, val))
