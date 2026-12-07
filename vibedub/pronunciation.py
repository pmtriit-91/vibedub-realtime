"""
vibedub/pronunciation.py — Pre-G2P Acronym & Pronunciation Dictionary with CIT Voice Studio Hot-Overlay

Vendored and adapted from CIT Voice Studio (`vieneu_utils/pronunciation.py`, Apache-2.0 License).
Rewrites uppercase tech/film acronyms & custom terms into natural Vietnamese phonetic text
ONLY right before TTS G2P synthesis — HUD subtitles keep the original crisp spellings (`AI`, `API`, `FBI`).
Hot-reloads `~/CitVoiceStudio/pronunciation-dict.json` whenever `st_mtime_ns` changes (zero restart!).
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional

# Emotion cues & pause tags MUST pass through untouched
_PROTECTED_RE = re.compile(r"(\[[^\]]+\]|<\|emotion_\d+\|>)")

MAX_WORD_LEN = 64
MAX_READING_LEN = 200
MAX_ENTRIES = 2000

DEFAULT_CIT_DICT_PATH = Path.home() / "CitVoiceStudio" / "pronunciation-dict.json"

# Rich Vietnamese film, anime & tech defaults (prevents sea-g2p robotic letter-by-letter spelling)
DEFAULT_ENTRIES: list[dict] = [
    # Tech & AI
    {"word": "OpenAI", "reading": "ô pần ây ai", "match_case": False},
    {"word": "ChatGPT", "reading": "chát gi pi ti", "match_case": False},
    {"word": "AI", "reading": "ây ai", "match_case": True},
    {"word": "API", "reading": "ây pi ai", "match_case": True},
    {"word": "APIs", "reading": "ây pi ai", "match_case": True},
    {"word": "SDK", "reading": "ét đi cây", "match_case": True},
    {"word": "SDKs", "reading": "ét đi cây", "match_case": True},
    {"word": "LLM", "reading": "eo eo em", "match_case": True},
    {"word": "LLMs", "reading": "eo eo em", "match_case": True},
    {"word": "GPU", "reading": "gi pi iu", "match_case": True},
    {"word": "CPU", "reading": "xi pi iu", "match_case": True},
    {"word": "NPU", "reading": "en pi iu", "match_case": True},
    {"word": "RAM", "reading": "ram", "match_case": True},
    {"word": "ROM", "reading": "rom", "match_case": True},
    {"word": "SSD", "reading": "ét ét đi", "match_case": True},
    {"word": "USB", "reading": "iu ét bi", "match_case": True},
    {"word": "URL", "reading": "iu a eo", "match_case": True},
    {"word": "SQL", "reading": "ét kiu eo", "match_case": True},
    {"word": "SQLite", "reading": "ét kiu lai", "match_case": False},
    {"word": "HTML", "reading": "hát tê em eo", "match_case": True},
    {"word": "HTTP", "reading": "hát tê tê pi", "match_case": True},
    {"word": "HTTPS", "reading": "hát tê tê pi ét", "match_case": True},
    {"word": "JSON", "reading": "giây xân", "match_case": True},
    {"word": "UI", "reading": "iu ai", "match_case": True},
    {"word": "UX", "reading": "iu ích", "match_case": True},
    {"word": "CI/CD", "reading": "xi ai xi đi", "match_case": True},
    {"word": "MCP", "reading": "em xi pi", "match_case": True},
    {"word": "RAG", "reading": "rác", "match_case": True},
    {"word": "PDF", "reading": "pi đi ép", "match_case": True},
    {"word": "FPS", "reading": "ép pi ét", "match_case": True},
    {"word": "VPN", "reading": "vi pi en", "match_case": True},
    {"word": "Wi-Fi", "reading": "oai phai", "match_case": False},
    {"word": "WiFi", "reading": "oai phai", "match_case": False},
    {"word": "iOS", "reading": "ai ô ét", "match_case": True},
    {"word": "macOS", "reading": "mác ô ét", "match_case": True},
    {"word": "GitHub", "reading": "ghít hắp", "match_case": False},
    {"word": "VibeDub", "reading": "vai đắp", "match_case": False},
    # Film, Crime, Drama & General
    {"word": "FBI", "reading": "ép bi ai", "match_case": True},
    {"word": "CIA", "reading": "xi ai ây", "match_case": True},
    {"word": "NSA", "reading": "en ét ây", "match_case": True},
    {"word": "SWAT", "reading": "xờ goát", "match_case": True},
    {"word": "NASA", "reading": "na xa", "match_case": True},
    {"word": "CEO", "reading": "xi i ô", "match_case": True},
    {"word": "CFO", "reading": "xi ép ô", "match_case": True},
    {"word": "CTO", "reading": "xi ti ô", "match_case": True},
    {"word": "VIP", "reading": "víp", "match_case": True},
    {"word": "MVP", "reading": "em vi pi", "match_case": True},
    {"word": "CCTV", "reading": "xi xi ti vi", "match_case": True},
    {"word": "DNA", "reading": "đi en ây", "match_case": True},
    {"word": "ADN", "reading": "a đê en", "match_case": True},
    {"word": "GPS", "reading": "gi pi ét", "match_case": True},
    {"word": "SOS", "reading": "ét ô ét", "match_case": True},
    {"word": "DVD", "reading": "đi vi đi", "match_case": True},
    {"word": "TV", "reading": "ti vi", "match_case": True},
    {"word": "MC", "reading": "em xi", "match_case": True},
    {"word": "DJ", "reading": "đi giây", "match_case": True},
    {"word": "ID", "reading": "ai đi", "match_case": True},
    {"word": "OK", "reading": "ô kê", "match_case": True},
    {"word": "KTX", "reading": "ký túc xá", "match_case": True},
    {"word": "SGK", "reading": "sách giáo khoa", "match_case": True},
    {"word": "BTS", "reading": "bi ti ét", "match_case": True},
    {"word": "NPC", "reading": "en pi xi", "match_case": True},
    {"word": "HP", "reading": "hát pê", "match_case": True},
    {"word": "MP", "reading": "em pê", "match_case": True},
]


@dataclass(frozen=True)
class PronunciationEntry:
    word: str
    reading: str
    match_case: bool = True


def validate_entries(raw: Iterable[Mapping], *, allow_override: bool = False) -> list[PronunciationEntry]:
    """Validate and normalize pronunciation entries. Raises ValueError on invalid items."""
    entries: list[PronunciationEntry] = []
    by_key: dict[tuple[str, bool], int] = {}
    exact: set[str] = set()
    insensitive: set[str] = set()
    all_folded: set[str] = set()

    for i, item in enumerate(raw, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"Mục {i} không hợp lệ.")
        word = str(item.get("word") or "").strip()
        reading = " ".join(str(item.get("reading") or item.get("phonetic") or "").split())
        match_case = item.get("match_case", True)
        if not isinstance(match_case, bool):
            raise ValueError(f"Mục {i}: 'match_case' phải là true/false.")
        if not word:
            raise ValueError(f"Mục {i}: từ cần thay không được để trống.")
        if not reading:
            raise ValueError(f"Mục {i} ('{word}'): cách đọc không được để trống.")
        if len(word) > MAX_WORD_LEN:
            raise ValueError(f"Mục {i}: từ dài quá {MAX_WORD_LEN} ký tự.")
        if len(reading) > MAX_READING_LEN:
            raise ValueError(f"Mục {i} ('{word}'): cách đọc dài quá {MAX_READING_LEN} ký tự.")
        if _PROTECTED_RE.search(word):
            raise ValueError(f"Mục {i}: không được thay thẻ cảm xúc '{word}'.")

        folded = word.lower()
        clash = (
            (word in exact or folded in insensitive)
            if match_case
            else folded in all_folded
        )
        if clash:
            if not allow_override:
                raise ValueError(f"Từ '{word}' bị khai báo trùng.")
            # Overlay mode: replace existing conflicting entry (user CIT dict wins over defaults)
            entries = [
                e for e in entries
                if not (
                    (e.word == word if (match_case and e.match_case) else e.word.lower() == folded)
                )
            ]
            exact = {e.word for e in entries if e.match_case}
            insensitive = {e.word.lower() for e in entries if not e.match_case}
            all_folded = {e.word.lower() for e in entries}

        (exact if match_case else insensitive).add(word if match_case else folded)
        all_folded.add(folded)
        entry = PronunciationEntry(word, reading, match_case)
        by_key[(word if match_case else folded, match_case)] = len(entries)
        entries.append(entry)

    if len(entries) > MAX_ENTRIES:
        raise ValueError(f"Từ điển tối đa {MAX_ENTRIES} mục.")
    return entries


class PronunciationDict:
    """Compiled single-pass regex pronunciation replacer (longest-match first, Unicode word boundaries)."""

    def __init__(self, entries: Iterable[PronunciationEntry]):
        self.entries = list(entries)
        self._exact = {e.word: e.reading for e in self.entries if e.match_case}
        self._folded = {e.word.lower(): e.reading for e in self.entries if not e.match_case}
        if not self.entries:
            self._re = None
            return
        ordered = sorted(self.entries, key=lambda e: len(e.word), reverse=True)
        alts = [
            re.escape(e.word) if e.match_case else f"(?i:{re.escape(e.word)})"
            for e in ordered
        ]
        self._re = re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)")

    def _reading_for(self, m: re.Match) -> str:
        s = m.group(0)
        if s in self._exact:
            return self._exact[s]
        return self._folded.get(s.lower(), s)

    def apply(self, text: str) -> str:
        if not text or self._re is None:
            return text
        parts = _PROTECTED_RE.split(text)
        for i in range(0, len(parts), 2):
            parts[i] = self._re.sub(self._reading_for, parts[i])
        return "".join(parts)


class LivePronunciationOverlay:
    """
    Combines VibeDub's rich Vietnamese film/tech defaults with a zero-friction `st_mtime_ns`
    hot-overlay of CIT Voice Studio's `~/CitVoiceStudio/pronunciation-dict.json`.
    User entries in CIT Voice Studio automatically override matching defaults on the very next sentence!
    """

    def __init__(
        self,
        cit_dict_path: Optional[str | Path] = None,
        base_entries: Optional[Iterable[Mapping]] = None,
    ) -> None:
        self.cit_dict_path = Path(cit_dict_path) if cit_dict_path is not None else DEFAULT_CIT_DICT_PATH
        self._base_raw = list(base_entries) if base_entries is not None else list(DEFAULT_ENTRIES)
        self._lock = threading.RLock()
        self._last_mtime_ns: int = -1
        self._dict: PronunciationDict = PronunciationDict(validate_entries(self._base_raw, allow_override=True))
        self._user_entry_count: int = 0
        self.reload_if_changed()

    @property
    def user_entry_count(self) -> int:
        return self._user_entry_count

    def entry_count(self) -> int:
        with self._lock:
            return len(self._dict.entries)

    def _read_cit_entries(self) -> list[dict]:
        if not self.cit_dict_path.is_file():
            return []
        try:
            data = json.loads(self.cit_dict_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if isinstance(data, list):
            return [x for x in data if isinstance(x, Mapping)]
        if isinstance(data, Mapping):
            items = data.get("entries") or data.get("items") or []
            if isinstance(items, list):
                return [x for x in items if isinstance(x, Mapping)]
        return []

    def reload_if_changed(self) -> bool:
        """Stat `cit_dict_path` and rebuild compiled regex only if `st_mtime_ns` changed."""
        try:
            st = os.stat(self.cit_dict_path)
            mtime_ns = int(st.st_mtime_ns)
        except OSError:
            mtime_ns = -1

        with self._lock:
            if mtime_ns == self._last_mtime_ns:
                return False
            self._last_mtime_ns = mtime_ns
            user_raw = self._read_cit_entries() if mtime_ns >= 0 else []
            combined: list[Mapping] = list(self._base_raw)
            valid_user = 0
            for item in user_raw:
                try:
                    validate_entries([item])
                    combined.append(item)
                    valid_user += 1
                except ValueError:
                    continue
            self._user_entry_count = valid_user
            self._dict = PronunciationDict(validate_entries(combined, allow_override=True))
            return True

    def apply(self, text: str) -> str:
        if not text:
            return text
        self.reload_if_changed()
        with self._lock:
            return self._dict.apply(text)


def apply_pronunciations(text: str, entries: Iterable[Mapping]) -> str:
    """One-shot utility: validate `entries` and apply them to `text`."""
    return PronunciationDict(validate_entries(entries)).apply(text)
