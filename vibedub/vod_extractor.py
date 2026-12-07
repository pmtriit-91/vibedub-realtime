# vibedub/vod_extractor.py — Active Multi-Tier Subtitle & O(1) Reference-Audio Extractor (Fixes F01 & F17)
from __future__ import annotations

import asyncio
import json
import os
import re
import ssl
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import parse_qs, urljoin, urlparse

import certifi
import httpx
import numpy as np

from .pause_tags import extract_sdh_inline_cue

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YT_PATH_RE = re.compile(r"/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11})")

# Distinctive Vietnamese diacritics (never appear in English, Chinese, Japanese, Russian, or French/Spanish)
_VI_DISTINCT_CHARS_RE = re.compile(
    r"[ăắằẳẵặâấầẩẫậđêếềểễệôốồổỗộơớờởỡợưứừửữựảạẩậẻẽẹểệỉĩịỏọổộởợủũụửựỷỹỵ]",
    re.IGNORECASE,
)
_VI_COMMON_WORDS_RE = re.compile(
    r"(?<!\w)(?:không|của|những|người|được|trong|chúng|nhưng|này|với|một|rằng|đang|phải|thì|là|và|cũng|khi|nếu|"
    r"bạn|anh|em|tôi|mình|chào|các|hôm|nay|nhé|nha|rất|rồi|đây|đó|nào|vậy|nhiều|cảm|ơn|mọi|xem|nói|đi|về)(?!\w)",
    re.IGNORECASE,
)
_MUSIC_NOTE_RE = re.compile(r"[♪♫🎵🎶]")
_M3U8_SUB_MEDIA_RE = re.compile(r'^#EXT-X-MEDIA:([^\r\n]+)$', re.MULTILINE)
_M3U8_ATTR_RE = re.compile(r'([A-Z0-9-]+)=("([^"]*)"|([^,]*))')

INNERTUBE_ANDROID_CLIENT = {
    "clientName": "ANDROID",
    "clientVersion": "20.10.38",
    "androidSdkVersion": 34,
    "hl": "en",
    "gl": "US",
}
INNERTUBE_ANDROID_UA = "com.google.android.youtube/20.10.38 (Linux; U; Android 14; en_US) gzip"


@dataclass
class ExtractedCue:
    pts_start: float
    pts_end: float
    text: str
    lang: str = "auto"
    raw_speaker_hint: str = ""
    inline_cue: str = ""
    is_music: bool = False
    is_inner_monologue: bool = False


@dataclass
class YouTubeExtractResult:
    video_id: str
    title: str = ""
    duration_s: float = 0.0
    source_lang: str = "auto"
    is_native_vi: bool = False
    cues: list[ExtractedCue] = field(default_factory=list)
    audio_url: str = ""
    audio_itag: int = 0
    audio_bitrate: int = 48800
    audio_mime: str = ""
    audio_content_length: int = 0
    caption_url: str = ""
    caption_http_status: int = 0
    timeline_source: str = "none"
    canonical_url: str = ""
    media_key: str = ""


def extract_youtube_video_id(url_or_id: str) -> Optional[str]:
    raw = (url_or_id or "").strip()
    if not raw:
        return None
    if raw.startswith("yt:"):
        cand = raw[3:].strip()
        return cand if _YT_ID_RE.match(cand) else None
    if _YT_ID_RE.match(raw):
        return raw
    try:
        parsed = urlparse(raw)
        host = (parsed.netloc or "").lower()
        qs = parse_qs(parsed.query)
        if "youtube.com" in host or "youtube-nocookie.com" in host:
            v = (qs.get("v") or [""])[0]
            if _YT_ID_RE.match(v):
                return v
            m = _YT_PATH_RE.search(parsed.path or "")
            if m:
                return m.group(1)
        if "youtu.be" in host:
            cand = (parsed.path or "").strip("/").split("/")[0]
            if _YT_ID_RE.match(cand):
                return cand
    except Exception:
        pass
    return None


def is_vietnamese_text(text: str) -> bool:
    """Detect whether `text` is genuinely Vietnamese (for automatic `NATIVE_VI_PASSTHROUGH`)."""
    s = (text or "").strip()
    if len(s) < 6:
        return False
    # If CJK or Cyrillic script dominates, definitely not Vietnamese
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\u0400-\u04ff]", s):
        return False
    vi_chars = len(_VI_DISTINCT_CHARS_RE.findall(s))
    vi_words = len(_VI_COMMON_WORDS_RE.findall(s))
    words = [w for w in re.split(r"\s+", s) if w]
    if vi_chars >= 2 and (vi_words >= 1 or vi_chars / max(len(s), 1) >= 0.08):
        return True
    if len(words) >= 4 and vi_words >= 2 and vi_chars >= 1:
        return True
    return False


def detect_native_vietnamese_media(
    sample_texts: list[str],
    lang_hint: str = "",
    *,
    title: str = "",
) -> bool:
    """Return True when the video's native language is Vietnamese (so VibeDub never double-dubs VI!)."""
    lh = (lang_hint or "").lower().split("-")[0]
    if lh == "vi":
        return True
    clean_samples = [t.strip() for t in sample_texts if t and len(t.strip()) >= 5][:25]
    if clean_samples:
        vi_hits = sum(1 for t in clean_samples if is_vietnamese_text(t))
        if vi_hits >= max(2, int(len(clean_samples) * 0.45)):
            return True
    if not clean_samples and title and is_vietnamese_text(title) and len(_VI_DISTINCT_CHARS_RE.findall(title)) >= 3:
        return True
    return False


def is_music_lyric_text(raw_text: str) -> bool:
    """Return True if a raw subtitle cue represents sung lyrics (`♪ ... ♪` / `♫ ...`)."""
    s = (raw_text or "").strip()
    if not s:
        return False
    notes = _MUSIC_NOTE_RE.findall(s)
    if not notes:
        return False
    # Strip notes and noise tags; if sung words remain, it's a lyric cue (keep singer unmuted!)
    body = _MUSIC_NOTE_RE.sub("", s)
    body = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", body).strip()
    return bool(re.search(r"[\w]", body, re.UNICODE))


def mark_op_ed_music_cues(cues: list[ExtractedCue]) -> list[ExtractedCue]:
    """
    Identify OP/ED anime/drama songs (`♪ / ♫` cues or >=3 consecutive lyric cues)
    so the VOD pipeline marks them `MUSIC_PASSTHROUGH` (singer stays 100% unmuted!).
    """
    if not cues:
        return cues
    for c in cues:
        if _MUSIC_NOTE_RE.search(c.text):
            c.is_music = True
    # Also promote isolated bridged lines sandwiched between two music lyric lines within 4s
    for i in range(1, len(cues) - 1):
        if not cues[i].is_music and cues[i - 1].is_music and cues[i + 1].is_music:
            if (cues[i].pts_start - cues[i - 1].pts_end) < 4.0 and (cues[i + 1].pts_start - cues[i].pts_end) < 4.0:
                cues[i].is_music = True
    return cues


def select_original_youtube_audio_format(adaptive_formats: list[dict]) -> Optional[dict]:
    """
    Select lightweight YouTube audio format (preferring `itag=139` 48kbps / `249`/`250`)
    while strictly rejecting `isDrc=True` and Auto-Dub foreign tracks (`F17`).
    """
    candidates: list[tuple[int, int, dict]] = []
    preferred_itags = {139: 0, 249: 1, 250: 2, 140: 3, 251: 4}

    for fmt in adaptive_formats or []:
        mime = str(fmt.get("mimeType") or "").lower()
        if not mime.startswith("audio/"):
            continue
        if not fmt.get("url"):
            continue
        # Reject DRC (loudness-crushed) variants
        if fmt.get("isDrc") is True:
            continue
        # Reject YouTube Auto-Dub non-original audio tracks (F17!)
        a_track = fmt.get("audioTrack") or {}
        if isinstance(a_track, dict) and a_track:
            display = str(a_track.get("displayName") or "").lower()
            track_id = str(a_track.get("id") or "").lower()
            is_default = a_track.get("audioIsDefault")
            if "dubbed" in display or "auto-dub" in display or "descriptive" in display:
                continue
            if is_default is False and "original" not in display and ".4" not in track_id:
                continue

        itag = int(fmt.get("itag") or 0)
        rank = preferred_itags.get(itag, 10)
        # Prefer explicit "original" track when multiple tracks exist
        a_disp = str((fmt.get("audioTrack") or {}).get("displayName") or "").lower()
        orig_bonus = 0 if ("original" in a_disp or (fmt.get("audioTrack") or {}).get("audioIsDefault") is True or not a_disp) else 1
        bitrate = int(fmt.get("bitrate") or fmt.get("averageBitrate") or 128000)
        candidates.append((orig_bonus, rank * 1_000_000 + bitrate, fmt))

    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1]))
    return candidates[0][2]


def select_youtube_caption_track(
    caption_tracks: list[dict],
    preferred_lang: str = "auto",
) -> tuple[Optional[dict], bool]:
    """
    Pick the best original-language caption track from InnerTube `captionTracks`.
    Returns `(track_dict_or_None, is_native_vi)`.
    """
    if not caption_tracks:
        return None, False

    def _base_lang(trk: dict) -> str:
        return str(trk.get("languageCode") or "").lower().split("-")[0]

    def _is_asr(trk: dict) -> bool:
        return str(trk.get("kind") or "").lower() == "asr" or str(trk.get("vssId") or "").startswith("a.")

    def _has_tlang(trk: dict) -> bool:
        return bool(re.search(r"([?&])tlang=[^&]*", str(trk.get("baseUrl") or ""), re.IGNORECASE))

    valid_tracks = [t for t in caption_tracks if isinstance(t, dict) and not _has_tlang(t)]
    if not valid_tracks:
        return None, False

    # Detect native Vietnamese video:
    # YouTube ONLY generates an `asr` track (`kind="asr"` / `a.<lang>`) for the video's ACTUAL spoken audio language!
    # Therefore, when `preferred_lang == "auto"`, an `a.vi` ASR track proves spoken audio is Vietnamese
    # even if the uploader also provided manual English subtitles for international viewers.
    pref = (preferred_lang or "auto").lower().split("-")[0]
    asr_tracks = [t for t in valid_tracks if _is_asr(t)]
    if asr_tracks and all(_base_lang(t) == "vi" for t in asr_tracks):
        if pref in ("", "auto", "vi"):
            return None, True
    if all(_base_lang(t) == "vi" for t in valid_tracks):
        return None, True

    # Filter out Vietnamese target tracks (we translate foreign -> VI, not VI -> VI)
    foreign_tracks = [t for t in valid_tracks if _base_lang(t) != "vi" and t.get("baseUrl")]
    if not foreign_tracks:
        return None, all(_base_lang(t) == "vi" for t in valid_tracks)

    if pref and pref != "auto":
        exact = [t for t in foreign_tracks if _base_lang(t) == pref]
        if exact:
            exact.sort(key=lambda t: (1 if _is_asr(t) else 0))
            return exact[0], False

    # Prefer manual track matching ASR's detected original language, else manual priority, else ASR
    asr_orig_lang = _base_lang(asr_tracks[0]) if asr_tracks else ""
    if asr_orig_lang and asr_orig_lang != "vi":
        same_as_asr_manual = [t for t in foreign_tracks if _base_lang(t) == asr_orig_lang and not _is_asr(t)]
        if same_as_asr_manual:
            return same_as_asr_manual[0], False
        same_as_asr = [t for t in foreign_tracks if _base_lang(t) == asr_orig_lang]
        if same_as_asr:
            return same_as_asr[0], False

    # Fallback priority: manual (ja, zh, ru, en, others) then ASR
    lang_priority = {"ja": 0, "zh": 1, "ru": 2, "en": 3, "ko": 4}
    foreign_tracks.sort(key=lambda t: (1 if _is_asr(t) else 0, lang_priority.get(_base_lang(t), 9)))
    return foreign_tracks[0], False


def parse_json3_to_extracted_cues(raw_json: str | dict, default_lang: str = "auto") -> list[ExtractedCue]:
    """
    Parse YouTube `timedtext?fmt=json3` preserving:
    - SDH vocal cues (`[laughs]`/`(笑い)` -> `inline_cue="[cười]"`)
    - Inner monologue `(心の声：...)` -> `is_inner_monologue=True` (NEVER wiped!)
    - Speaker labels `[Name]:` -> `raw_speaker_hint`
    - Music lyrics `♪ ... ♪` -> `is_music=True` (`MUSIC_PASSTHROUGH`)
    """
    data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    events = data.get("events") or []
    cues: list[ExtractedCue] = []
    for idx, ev in enumerate(events):
        segs = ev.get("segs")
        if not segs:
            continue
        raw_text = "".join((s.get("utf8") or "") for s in segs).replace("\n", " ").strip()
        if not raw_text:
            continue
        is_music = is_music_lyric_text(raw_text)
        body, inline_cue = extract_sdh_inline_cue(raw_text)

        # Preserve Japanese/Chinese/English inner monologue `(心の声：...)` / `(内心：...)`
        is_mono = False
        m_mono = re.match(
            r"^\s*[\(（]\s*(?:心の声|独白|内心|内心の声|thinking|thought|inner\s+voice)\s*[:：]\s*(.+?)\s*[\)）]\s*$",
            body,
            re.IGNORECASE,
        )
        if m_mono:
            body = m_mono.group(1).strip()
            is_mono = True

        # Extract `[Speaker]:` or `SPEAKER:` prefix hint
        spk_hint = ""
        m_spk = re.match(r"^\s*(?:\[([^\]]{1,24})\]|([A-Z][A-Za-z0-9\s]{1,18}))\s*:\s*(.+)$", body)
        if m_spk:
            spk_hint = (m_spk.group(1) or m_spk.group(2) or "").strip()
            body = m_spk.group(3).strip()

        # Strip ONLY pure non-speech noise tags (`[Music]`, `(applause)`, etc.)
        if not is_music:
            body = re.sub(
                r"[\[\(（]\s*(?:music|applause|cheering|clapping|bell\s+rings?|door\s+slams?|gunshot|explosion|siren|silence|inaudible|音楽|拍手|効果音|音乐|掌声|музыка|аплодисменты)[^\]\)）]*[\]\)）]",
                "",
                body,
                flags=re.IGNORECASE,
            )
            body = re.sub(r"<[^>]+>|\{\\[^}]+\}", "", body)
            body = re.sub(r"\s+", " ", body).strip()

        if not body or not re.search(r"\w", body, re.UNICODE):
            continue

        t_start = float(ev.get("tStartMs", 0)) / 1000.0
        dur = float(ev.get("dDurationMs", 2000)) / 1000.0
        t_end = t_start + dur
        if idx + 1 < len(events) and "tStartMs" in events[idx + 1]:
            nxt_start = float(events[idx + 1]["tStartMs"]) / 1000.0
            if nxt_start > t_start + 0.12:
                t_end = min(t_end, nxt_start)

        cues.append(
            ExtractedCue(
                pts_start=round(t_start, 3),
                pts_end=round(max(t_end, t_start + 0.25), 3),
                text=body,
                lang=default_lang,
                raw_speaker_hint=spk_hint,
                inline_cue=inline_cue,
                is_music=is_music,
                is_inner_monologue=is_mono,
            )
        )
    return mark_op_ed_music_cues(cues)


def _safe_float(val: object, default: float) -> float:
    try:
        if val is None or val == "":
            return default
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _rewrite_timedtext_fmt_json3(base_url: str) -> str:
    """
    Replace any existing `fmt=...` query parameters (case-insensitively, e.g. InnerTube ANDROID's `&fmt=srv3`)
    with a single `fmt=json3` parameter cleanly without mutating signed query parameters.
    """
    if not base_url:
        return ""
    if "?" not in base_url:
        return f"{base_url}?fmt=json3"
    prefix, query = base_url.split("?", 1)
    frag = ""
    if "#" in query:
        query, frag = query.split("#", 1)
        frag = f"#{frag}"
    parts = [p for p in query.split("&") if p and not p.lower().startswith("fmt=")]
    parts.append("fmt=json3")
    return f"{prefix}?{'&'.join(parts)}{frag}"


def parse_timedtext_xml_to_extracted_cues(raw_xml: str, default_lang: str = "auto") -> list[ExtractedCue]:
    """Fallback parser if YouTube timedtext ever returns XML (`<timedtext format="3"><p t=... d=...>`)."""
    import html as _html
    import xml.etree.ElementTree as ET

    if not raw_xml or "<" not in raw_xml:
        return []
    raw_clean = raw_xml.lstrip("\ufeff").lstrip()
    head_l = raw_clean[:300].lower()
    if "<!doctype html" in head_l or "<html" in head_l or "<title>sorry" in head_l:
        return []
    try:
        root = ET.fromstring(raw_clean)
    except Exception:
        return []
    root_tag = root.tag.lower().rsplit("}", 1)[-1]
    if root_tag not in ("timedtext", "transcript", "tt"):
        return []
    cues: list[ExtractedCue] = []
    p_nodes = [n for n in root.iter() if n.tag.lower().rsplit("}", 1)[-1] == "p"]
    nodes = p_nodes or [n for n in root.iter() if n.tag.lower().rsplit("}", 1)[-1] == "text"]
    for node in nodes:
        if "t" not in node.attrib and "start" not in node.attrib:
            continue
        raw_text = _html.unescape("".join(node.itertext())).replace("\n", " ").strip()
        if not raw_text:
            continue
        is_music = is_music_lyric_text(raw_text)
        body, inline_cue = extract_sdh_inline_cue(raw_text)
        is_mono = False
        m_mono = re.match(
            r"^\s*[\(（]\s*(?:心の声|独白|内心|内心の声|thinking|thought|inner\s+voice)\s*[:：]\s*(.+?)\s*[\)）]\s*$",
            body,
            re.IGNORECASE,
        )
        if m_mono:
            body = m_mono.group(1).strip()
            is_mono = True
        spk_hint = ""
        m_spk = re.match(r"^\s*(?:\[([^\]]{1,24})\]|([A-Z][A-Za-z0-9\s]{1,18}))\s*:\s*(.+)$", body)
        if m_spk:
            spk_hint = (m_spk.group(1) or m_spk.group(2) or "").strip()
            body = m_spk.group(3).strip()
        if not is_music:
            body = re.sub(
                r"[\[\(（]\s*(?:music|applause|cheering|clapping|bell\s+rings?|door\s+slams?|gunshot|explosion|siren|silence|inaudible|音楽|拍手|効果音|音乐|掌声|музыка|аплодисменты)[^\]\)）]*[\]\)）]",
                "",
                body,
                flags=re.IGNORECASE,
            )
            body = re.sub(r"\s+", " ", body).strip()
        if not body or not re.search(r"\w", body, re.UNICODE):
            continue
        if "t" in node.attrib:
            t_start = _safe_float(node.attrib.get("t"), 0.0) / 1000.0
            dur = _safe_float(node.attrib.get("d"), 2000.0) / 1000.0
        else:
            t_start = _safe_float(node.attrib.get("start"), 0.0)
            dur = _safe_float(node.attrib.get("dur"), 2.0)
        if dur <= 0.0:
            dur = 2.0
        cues.append(
            ExtractedCue(
                pts_start=round(max(t_start, 0.0), 3),
                pts_end=round(max(t_start + dur, t_start + 0.25), 3),
                text=body,
                lang=default_lang,
                raw_speaker_hint=spk_hint,
                inline_cue=inline_cue,
                is_music=is_music,
                is_inner_monologue=is_mono,
            )
        )
    return mark_op_ed_music_cues(cues)


_VTT_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)


def parse_caption_payload_to_extracted_cues(
    raw_text: str,
    default_lang: str = "auto",
) -> tuple[list[ExtractedCue], str]:
    """
    Parse a raw caption body (YouTube JSON3, YouTube timedtext XML, Bilibili JSON body, or WebVTT/SRT)
    into `ExtractedCue` objects while rejecting HTML error/429 pages.
    Returns `(cues, detected_format)`.
    """
    trimmed = (raw_text or "").lstrip("\ufeff").strip()
    if not trimmed or len(trimmed) < 8:
        return [], "empty"
    head_l = trimmed[:300].lower()
    if "<!doctype html" in head_l or "<html" in head_l or "<title>sorry" in head_l:
        return [], "html_error"
    if trimmed.startswith("{"):
        try:
            obj = json.loads(trimmed)
        except Exception:
            return [], "invalid_json"
        if isinstance(obj, dict) and isinstance(obj.get("events"), list):
            return parse_json3_to_extracted_cues(obj, default_lang=default_lang), "json3"
        if isinstance(obj, dict) and isinstance(obj.get("body"), list):
            cues_b: list[ExtractedCue] = []
            for b in obj["body"]:
                if not isinstance(b, dict) or not b.get("content"):
                    continue
                ps = _safe_float(b.get("from"), 0.0)
                pe = _safe_float(b.get("to"), ps + 1.5)
                raw_b = str(b.get("content") or "").replace("\n", " ").strip()
                if not raw_b or pe <= ps:
                    continue
                is_music = is_music_lyric_text(raw_b)
                body_b, inline_b = extract_sdh_inline_cue(raw_b)
                if body_b:
                    cues_b.append(
                        ExtractedCue(
                            pts_start=round(max(ps, 0.0), 3),
                            pts_end=round(max(pe, ps + 0.25), 3),
                            text=body_b,
                            lang=default_lang,
                            inline_cue=inline_b,
                            is_music=is_music,
                        )
                    )
            return mark_op_ed_music_cues(cues_b), "json_body"
        return [], "unknown_json"
    if trimmed.startswith("<"):
        cues_x = parse_timedtext_xml_to_extracted_cues(trimmed, default_lang=default_lang)
        return cues_x, "xml" if cues_x else "unknown_xml"
    if trimmed.startswith("WEBVTT") or "-->" in trimmed:
        is_auto_caption = ("<" in trimmed) and bool(re.search(r"<\d{2}:\d{2}:\d{2}", trimmed))
        cues_v: list[ExtractedCue] = []
        for blk in re.split(r"\r?\n\r?\n+", trimmed):
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if not lines or re.match(r"^(WEBVTT|NOTE|STYLE)", lines[0], re.IGNORECASE):
                continue
            m_ts = None
            ts_idx = -1
            for i, ln in enumerate(lines[:3]):
                m_ts = _VTT_TS_RE.search(ln)
                if m_ts:
                    ts_idx = i
                    break
            if not m_ts:
                continue
            ps = (int(m_ts.group(1) or 0) * 3600) + int(m_ts.group(2)) * 60 + int(m_ts.group(3)) + int(m_ts.group(4)) / 1000.0
            pe = (int(m_ts.group(5) or 0) * 3600) + int(m_ts.group(6)) * 60 + int(m_ts.group(7)) + int(m_ts.group(8)) / 1000.0
            body_lines = lines[ts_idx + 1 :]
            raw_body = (body_lines[-1] if (is_auto_caption and len(body_lines) > 1) else " ".join(body_lines)).strip()
            raw_body = re.sub(r"<[^>]+>|\{\\[^}]+\}", "", raw_body).strip()
            if not raw_body or pe <= ps + 0.05:
                continue
            is_music = is_music_lyric_text(raw_body)
            body, inline_cue = extract_sdh_inline_cue(raw_body)
            is_mono = False
            m_mono = re.match(
                r"^\s*[\(（]\s*(?:心の声|独白|内心|内心の声|thinking|thought|inner\s+voice)\s*[:：]\s*(.+?)\s*[\)）]\s*$",
                body,
                re.IGNORECASE,
            )
            if m_mono:
                body = m_mono.group(1).strip()
                is_mono = True
            spk_hint = ""
            m_spk = re.match(r"^\s*(?:\[([^\]]{1,24})\]|([A-Z][A-Za-z0-9\s]{1,18}))\s*:\s*(.+)$", body)
            if m_spk:
                spk_hint = (m_spk.group(1) or m_spk.group(2) or "").strip()
                body = m_spk.group(3).strip()
            if not is_music:
                body = re.sub(
                    r"[\[\(（]\s*(?:music|applause|cheering|clapping|bell\s+rings?|door\s+slams?|gunshot|explosion|siren|silence|inaudible|音楽|拍手|効果音|音乐|掌声|музыка|аплодисменты)[^\]\)）]*[\]\)）]",
                    "",
                    body,
                    flags=re.IGNORECASE,
                )
                body = re.sub(r"\s+", " ", body).strip()
            if not body or not re.search(r"\w", body, re.UNICODE):
                continue
            if cues_v and body.startswith(cues_v[-1].text) and len(body) > len(cues_v[-1].text):
                delta = body[len(cues_v[-1].text) :].strip()
                if delta:
                    body = delta
            elif cues_v and body == cues_v[-1].text and abs(ps - cues_v[-1].pts_end) < 0.25:
                cues_v[-1].pts_end = max(cues_v[-1].pts_end, round(pe, 3))
                continue
            cues_v.append(
                ExtractedCue(
                    pts_start=round(ps, 3),
                    pts_end=round(max(pe, ps + 0.25), 3),
                    text=body,
                    lang=default_lang,
                    raw_speaker_hint=spk_hint,
                    inline_cue=inline_cue,
                    is_music=is_music,
                    is_inner_monologue=is_mono,
                )
            )
        return mark_op_ed_music_cues(cues_v), "vtt" if cues_v else "empty_vtt"
    return [], "unknown"


async def fetch_youtube_innertube_bundle(
    video_id: str,
    preferred_lang: str = "auto",
    timeout_s: float = 8.0,
) -> YouTubeExtractResult:
    """
    Active Tier-1A YouTube Extractor (NO `CC` button required — fixes F01 & F17):
    Calls `POST /youtubei/v1/player` with `ANDROID 20.10.38` client in ~250–450ms to obtain:
    - Full caption track (`&fmt=json3`, properly replacing InnerTube's default `fmt=srv3`) + native-VI detection
    - Clean lightweight original-language audio URL (`itag=139/249/250`, excluding `isDrc` & Auto-Dub)
    """
    vid = extract_youtube_video_id(video_id) or video_id
    res = YouTubeExtractResult(
        video_id=vid,
        canonical_url=f"https://www.youtube.com/watch?v={vid}" if _YT_ID_RE.match(vid) else str(video_id),
        media_key=f"yt:{vid}" if _YT_ID_RE.match(vid) else "",
    )
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())

    async with httpx.AsyncClient(
        verify=ssl_ctx,
        timeout=httpx.Timeout(timeout_s, connect=3.0),
        proxy=None,
        trust_env=False,
        headers={
            "User-Agent": INNERTUBE_ANDROID_UA,
            "Content-Type": "application/json",
        },
    ) as client:
        r = await client.post(
            "https://www.youtube.com/youtubei/v1/player",
            json={
                "videoId": vid,
                "context": {"client": INNERTUBE_ANDROID_CLIENT},
            },
        )
        r.raise_for_status()
        data = r.json()

        vd = data.get("videoDetails") or {}
        res.title = str(vd.get("title") or "")
        res.duration_s = float(vd.get("lengthSeconds") or 0.0)

        # 1. Select lightweight original audio stream (anti-DRC, anti-Auto-Dub)
        adaptive = (data.get("streamingData") or {}).get("adaptiveFormats") or []
        chosen_fmt = select_original_youtube_audio_format(adaptive)
        if chosen_fmt:
            res.audio_url = str(chosen_fmt.get("url") or "")
            res.audio_itag = int(chosen_fmt.get("itag") or 0)
            res.audio_bitrate = int(chosen_fmt.get("bitrate") or chosen_fmt.get("averageBitrate") or 48800)
            res.audio_mime = str(chosen_fmt.get("mimeType") or "")
            try:
                res.audio_content_length = int(chosen_fmt.get("contentLength") or 0)
            except (TypeError, ValueError):
                res.audio_content_length = 0

        # 2. Extract captionTracks without requiring CC enabled in browser!
        tracks = (
            (data.get("captions") or {})
            .get("playerCaptionsTracklistRenderer", {})
            .get("captionTracks")
            or []
        )
        chosen_trk, is_native_vi = select_youtube_caption_track(tracks, preferred_lang=preferred_lang)
        res.is_native_vi = is_native_vi

        if chosen_trk and chosen_trk.get("baseUrl"):
            base_url = str(chosen_trk["baseUrl"])
            json3_url = _rewrite_timedtext_fmt_json3(base_url)
            res.caption_url = json3_url
            trk_lang = str(chosen_trk.get("languageCode") or "auto").lower().split("-")[0]
            res.source_lang = trk_lang or "auto"

            try:
                r_sub = await client.get(json3_url)
                res.caption_http_status = int(r_sub.status_code)
                body_txt = (r_sub.text or "").strip()
            except httpx.HTTPError as exc:
                res.caption_http_status = int(getattr(getattr(exc, "response", None), "status_code", 0) or 0)
                body_txt = ""
            if res.caption_http_status == 200 and body_txt:
                parsed_cues, parsed_fmt = parse_caption_payload_to_extracted_cues(body_txt, default_lang=res.source_lang)
                if parsed_cues:
                    res.cues = parsed_cues
                    res.timeline_source = f"innertube_{parsed_fmt}"
            if res.cues and detect_native_vietnamese_media(
                [c.text for c in res.cues[:20]], title=res.title, lang_hint=res.source_lang
            ):
                res.is_native_vi = True
        elif not res.is_native_vi and res.title:
            # Title-only heuristic if no captions exist (still allows Whisper to confirm)
            if detect_native_vietnamese_media([], title=res.title):
                res.is_native_vi = True

    return res


def _decode_bytes_to_16k(raw_bytes: bytes, timeout_s: float = 10.0) -> np.ndarray:
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw_bytes,
        capture_output=True,
        check=False,
        timeout=timeout_s,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def select_original_ytdlp_audio_format(formats: list[dict]) -> Optional[dict]:
    """
    Pick the best lightweight original-language audio format from `yt-dlp --dump-single-json` `formats`,
    strictly rejecting DRC (`-drc`) and YouTube Auto-Dub foreign tracks (`F17`).
    """
    preferred_ids = {"139": 0, "249": 1, "250": 2, "140": 3, "251": 4}
    audio_only: list[tuple[int, int, float, dict]] = []
    muxed: list[tuple[int, float, dict]] = []

    for fmt in formats or []:
        url = str(fmt.get("url") or "")
        if not url:
            continue
        acodec = str(fmt.get("acodec") or "none").lower()
        if acodec in ("none", ""):
            continue
        fid = str(fmt.get("format_id") or "").lower()
        note = str(fmt.get("format_note") or "").lower()
        fmt_str = str(fmt.get("format") or "").lower()
        # Reject DRC & Auto-Dub / Descriptive non-original tracks (F17)
        if "drc" in fid or "drc" in note:
            continue
        if "dubbed" in note or "auto-dub" in note or "descriptive" in note or "dubbed" in fmt_str:
            continue
        # yt-dlp marks original language tracks with language_preference >= 0 or "original" in note
        lang_pref = fmt.get("language_preference")
        if isinstance(lang_pref, (int, float)) and lang_pref < 0 and "original" not in note:
            continue

        orig_bonus = 0 if ("original" in note or (isinstance(lang_pref, (int, float)) and lang_pref > 0)) else 1
        base_id = fid.split("-")[0]
        vcodec = str(fmt.get("vcodec") or "none").lower()
        abr = float(fmt.get("abr") or fmt.get("tbr") or 96.0)
        if vcodec in ("none", ""):
            rank = preferred_ids.get(base_id, 10)
            audio_only.append((orig_bonus, rank, abr, fmt))
        else:
            muxed.append((orig_bonus, abr, fmt))

    if audio_only:
        audio_only.sort(key=lambda t: (t[0], t[1], t[2]))
        return audio_only[0][3]
    if muxed:
        muxed.sort(key=lambda t: (t[0], t[1]))
        return muxed[0][2]
    return None


def resolve_ytdlp_tvhtml5_audio_url(video_id: str, timeout_s: float = 20.0) -> Optional[str]:
    """
    Fallback resolver using `.venv` `python -m yt_dlp` (`certifi` SSL, never broken Homebrew yt-dlp!)
    with `tv_embedded` / `android_sdkless` clients (`itag=139/249/250`, anti-DRC & anti-Auto-Dub)
    when direct `googlevideo.com` URLs demand `poToken` (HTTP 403).
    """
    vid = extract_youtube_video_id(video_id) or video_id
    url = f"https://www.youtube.com/watch?v={vid}"
    env = dict(os.environ)
    env["SSL_CERT_FILE"] = certifi.where()
    env["REQUESTS_CA_BUNDLE"] = certifi.where()

    for client_arg in ("tv_embedded", "android_sdkless", "tv_simply,android"):
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "yt_dlp",
                    "--no-playlist",
                    "--dump-single-json",
                    "--extractor-args",
                    f"youtube:player_client={client_arg}",
                    url,
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
                timeout=timeout_s,
            )
            if proc.returncode != 0 or not proc.stdout or not proc.stdout.strip().startswith("{"):
                continue
            meta = json.loads(proc.stdout)
            picked = select_original_ytdlp_audio_format(meta.get("formats") or [])
            if picked and picked.get("url"):
                return str(picked["url"])
            direct = str(meta.get("url") or "")
            if direct:
                return direct
        except Exception:
            continue
    return None


async def fetch_youtube_audio_slice_pcm16k(
    video_id: str,
    start_s: float,
    duration_s: float,
    *,
    audio_url: str = "",
    bitrate_bps: int = 48800,
    timeout_s: float = 12.0,
) -> np.ndarray:
    """
    Fetch `[start_s .. start_s + duration_s]` lightweight audio for speaker diarization / ASR:
    1. Tries direct `ffmpeg -ss <start_s> -t <duration_s> -i <audio_url>` (or `&range=` byte fetch for start=0).
    2. If `googlevideo.com` returns 403 (missing `poToken`), automatically falls back to `.venv` `yt-dlp TVHTML5`.
    """
    start_s = max(float(start_s), 0.0)
    duration_s = max(float(duration_s), 1.0)

    def _ffmpeg_slice(src_url: str) -> np.ndarray:
        if not src_url:
            return np.zeros(0, dtype=np.float32)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_s:.3f}",
                "-t",
                f"{duration_s:.3f}",
                "-i",
                src_url,
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
            timeout=timeout_s,
        )
        if proc.returncode != 0 or not proc.stdout:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()

    # Fast O(1) `&range=` path when fetching initial 0..25s window
    if audio_url and start_s <= 0.25:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        est_bytes = int(max((duration_s + 2.0) * (max(bitrate_bps, 32000) / 8.0), 96_000))
        range_url = f"{audio_url}&range=0-{est_bytes}" if "?" in audio_url else f"{audio_url}?range=0-{est_bytes}"
        try:
            async with httpx.AsyncClient(
                verify=ssl_ctx,
                timeout=httpx.Timeout(6.0, connect=2.5),
                proxy=None,
                trust_env=False,
                headers={"User-Agent": INNERTUBE_ANDROID_UA},
            ) as client:
                r = await client.get(range_url)
                if r.status_code in (200, 206) and len(r.content) > 4096:
                    pcm = await asyncio.to_thread(_decode_bytes_to_16k, r.content, timeout_s)
                    if pcm.size >= 1600:
                        return pcm
        except Exception:
            pass

    if audio_url:
        pcm = await asyncio.to_thread(_ffmpeg_slice, audio_url)
        if pcm.size >= 1600:
            return pcm

    # Fallback: `.venv yt-dlp` TVHTML5 (clean `certifi` SSL, solves 403 poToken!)
    tv_url = await asyncio.to_thread(resolve_ytdlp_tvhtml5_audio_url, video_id)
    if tv_url:
        return await asyncio.to_thread(_ffmpeg_slice, tv_url)
    return np.zeros(0, dtype=np.float32)


def parse_m3u8_subtitle_tracks(m3u8_text: str, base_url: str = "") -> list[dict]:
    """Extract `#EXT-X-MEDIA:TYPE=SUBTITLES` entries from an HLS Master Playlist."""
    tracks: list[dict] = []
    for m in _M3U8_SUB_MEDIA_RE.finditer(m3u8_text or ""):
        attrs: dict[str, str] = {}
        for am in _M3U8_ATTR_RE.finditer(m.group(1)):
            key = am.group(1).upper()
            val = am.group(3) if am.group(3) is not None else (am.group(4) or "")
            attrs[key] = val.strip()
        if attrs.get("TYPE", "").upper() != "SUBTITLES":
            continue
        uri = attrs.get("URI", "")
        if not uri:
            continue
        full_uri = urljoin(base_url, uri) if base_url else uri
        tracks.append(
            {
                "url": full_uri,
                "lang": attrs.get("LANGUAGE", "auto").lower(),
                "name": attrs.get("NAME", ""),
                "default": attrs.get("DEFAULT", "NO").upper() == "YES",
            }
        )
    return tracks


def strip_fake_ts_header(raw_bytes: bytes) -> bytes:
    """
    Strip fake `.png` / `.jpg` / `.gif` disguise headers prepended by pirate HLS sites
    right before the authentic MPEG-TS 188-byte packet sync byte (`0x47`).
    """
    if not raw_bytes or len(raw_bytes) < 376:
        return raw_bytes
    # Already starts with clean MPEG-TS sync pattern
    if raw_bytes[0] == 0x47 and raw_bytes[188] == 0x47:
        return raw_bytes
    n = len(raw_bytes)
    scan_limit = min(n - 376, 8192)
    for i in range(scan_limit + 1):
        if raw_bytes[i] == 0x47 and raw_bytes[i + 188] == 0x47:
            if i + 376 < n:
                if raw_bytes[i + 376] == 0x47:
                    return raw_bytes[i:]
            else:
                return raw_bytes[i:]
    return raw_bytes
