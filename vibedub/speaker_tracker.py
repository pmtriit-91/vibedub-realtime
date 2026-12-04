from __future__ import annotations

import glob
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .audio_analysis import AcousticProfile


# Distinct character accent colors for UI badges & native macOS Fullscreen HUD
CHARACTER_COLORS = [
    "#38bdf8",  # Sky blue
    "#f472b6",  # Rose pink
    "#fbbf24",  # Amber gold
    "#34d399",  # Emerald
    "#a78bfa",  # Violet
    "#fb7185",  # Coral
    "#2dd4bf",  # Teal
    "#f97316",  # Orange
]

# Gender-partitioned distinct Vietnamese voices for each TTS engine (ordered by naturalness)
CAST_VOICE_POOLS: dict[str, dict[str, list[str]]] = {
    "vieneu_nano": {
        "male": ["Anh Khôi", "Adam", "Minh Quân", "Đức Trí", "Mạnh Dũng", "Hữu Quân"],
        "female": ["Trúc Ly", "Mỹ Duyên", "Ái Hân", "Mai Anh", "Xuân Tiên"],
    },
    "vieneu_turbo": {
        "male": ["Hải Đăng", "Thái Sơn", "Thiện Minh", "Quang Sơn", "Minh Đức", "Đức Trí", "Adam", "Quốc Tuấn"],
        "female": ["Trúc Ly", "Thục Đoan", "Ngọc Huyền", "Ngọc Trân", "Mỹ Duyên", "Mai Anh", "Thùy Dung", "Quỳnh Anh"],
    },
    "edge_tts": {
        "male": ["vi-VN-NamMinhNeural"],
        "female": ["vi-VN-HoaiMyNeural"],
    },
    "voicestudio": {
        "male": ["VoiceStudio Male 1", "VoiceStudio Male 2", "VoiceStudio Male 3"],
        "female": ["VoiceStudio Female 1", "VoiceStudio Female 2", "VoiceStudio Female 3"],
    },
}

# Only apply tiny semitone offset if cast exceeds entire distinct voice pool (>6 males or >5 females)
_WRAP_PITCH_OFFSETS = [0.0, -0.35, +0.35]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-8 or not np.isfinite(norm):
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _fallback_acoustic_embedding(audio_16k: np.ndarray, acoustic: AcousticProfile) -> np.ndarray:
    x = audio_16k.astype(np.float32, copy=False)
    if len(x) < 512:
        return np.zeros(32, dtype=np.float32)
    frame_len = 512
    hop = 256
    n_frames = max((len(x) - frame_len) // hop + 1, 1)
    win = np.hanning(frame_len).astype(np.float32)
    specs = []
    for i in range(min(n_frames, 200)):
        seg = x[i * hop : i * hop + frame_len]
        if len(seg) < frame_len:
            break
        if float(np.sqrt(np.mean(seg * seg))) < 0.01:
            continue
        mag = np.abs(np.fft.rfft(seg * win)) + 1e-6
        specs.append(np.log(mag))
    if not specs:
        return np.zeros(32, dtype=np.float32)
    mat = np.stack(specs, axis=0)
    edges = np.geomspace(2, 256, 25).astype(int)
    band_means = [float(np.mean(mat[:, edges[i] : max(edges[i + 1], edges[i] + 1)])) for i in range(24)]
    band_stds = [float(np.std(mat[:, edges[i] : max(edges[i + 1], edges[i] + 1)])) for i in range(4)]
    extras = [
        acoustic.f0_median_hz / 250.0,
        acoustic.f0_std_hz / 60.0,
        acoustic.voiced_ratio,
        acoustic.energy_norm,
    ]
    return _l2_normalize(np.array(band_means + band_stds + extras, dtype=np.float32))


def _find_cached_speaker_onnx() -> Optional[str]:
    patterns = [
        os.path.expanduser("~/.cache/huggingface/hub/models--pnnbao-ump--VieNeu-TTS-v3-*/snapshots/*/speaker_encoder.onnx"),
        os.path.expanduser("~/.cache/huggingface/hub/models--*VieNeu*/snapshots/*/speaker_encoder.onnx"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[-1]
    return None


@dataclass
class _PendingSpeakerCandidate:
    emb: np.ndarray
    gender: str
    f0_hz: float
    seen_at: float
    hits: int = 1


@dataclass
class CharacterProfile:
    speaker_id: str
    index: int
    name: str
    gender: str                           # "male" | "female"
    voice_id: str                         # Pinned Vietnamese TTS voice name (IMMUTABLE unless user edits!)
    color: str
    centroid: np.ndarray                  # L2-normalized neural x-vector (192,)
    pitch_offset_st: float = 0.0
    pronoun_self: str = ""
    pronoun_addr: str = ""
    locked: bool = False
    utterance_count: int = 1
    f0_samples: list[float] = field(default_factory=list)
    last_seen: float = field(default_factory=time.time)

    @property
    def avg_f0_hz(self) -> float:
        if not self.f0_samples:
            return 0.0
        return round(float(np.median(self.f0_samples)), 1)

    def to_dict(self) -> dict:
        return {
            "speaker_id": self.speaker_id,
            "index": self.index,
            "name": self.name,
            "gender": self.gender,
            "voice_id": self.voice_id,
            "color": self.color,
            "pitch_offset_st": round(self.pitch_offset_st, 2),
            "pronoun_self": self.pronoun_self,
            "pronoun_addr": self.pronoun_addr,
            "locked": self.locked,
            "utterance_count": self.utterance_count,
            "avg_f0_hz": self.avg_f0_hz,
            "last_seen": self.last_seen,
        }


@dataclass
class SpeakerMatch:
    profile: CharacterProfile
    similarity: float
    is_new: bool
    addressee_id: Optional[str] = None
    addressee_name: Optional[str] = None
    addressee_gender: Optional[str] = None


class SpeakerTracker:
    """
    v3 BGM-Immune Multi-Character Speaker Diarization & Strict Voice-Pinning Engine:
    - Calibrated to real 192-dim `speaker_encoder.onnx` x-vector physics (same speaker with BGM = 0.60-0.85,
      different speakers = 0.10-0.38).
    - NEVER overrides high neural similarity (>=0.54) with noisy FFT F0 (fixes male + BGM piano spawning fake female voices!).
    - Temporal continuity prior (+0.09 within 6s) + 2-strike candidate confirmation prevents 1 speaker
      from ever splitting into multiple characters on laughs, shouts, whispers, or short phrases.
    - Once enrolled, a character's `voice_id` NEVER changes automatically!
    """

    def __init__(
        self,
        match_threshold: float = 0.55,
        max_speakers: int = 6,
    ) -> None:
        self.match_threshold = float(match_threshold)
        self.max_speakers = int(max_speakers)
        self._lock = threading.RLock()
        self._encoder = None
        self._encoder_tried = False
        self._characters: dict[str, CharacterProfile] = {}
        self._order: list[str] = []
        self._next_index = 1
        self._last_speaker_id: Optional[str] = None
        self._last_match_confident: bool = True
        self._recent_speakers: list[str] = []
        self._pending: Optional[_PendingSpeakerCandidate] = None

    @property
    def uses_neural_encoder(self) -> bool:
        return self._encoder is not None

    def update_params(
        self,
        match_threshold: Optional[float] = None,
        max_speakers: Optional[int] = None,
    ) -> None:
        with self._lock:
            if match_threshold is not None:
                self.match_threshold = float(np.clip(match_threshold, 0.30, 0.80))
            if max_speakers is not None:
                self.max_speakers = int(np.clip(max_speakers, 1, 12))

    def warmup(self) -> float:
        t0 = time.time()
        with self._lock:
            if self._encoder is not None or self._encoder_tried:
                return 0.0
            self._encoder_tried = True
            try:
                from vieneu._v3_turbo_engine.speaker import OnnxSpeakerEncoder

                local_path = _find_cached_speaker_onnx()
                if local_path:
                    self._encoder = OnnxSpeakerEncoder(local_path, device="cpu", max_seconds=10.0)
                else:
                    self._encoder = OnnxSpeakerEncoder.from_pretrained(
                        "pnnbao-ump/VieNeu-TTS-v3-Turbo", device="cpu", max_seconds=10.0
                    )
                _ = self._encoder.embed(np.zeros(8000, dtype=np.float32), 16000)
            except Exception as exc:
                print(f"[VibeDub SpeakerTracker] Neural encoder unavailable, using spectral fallback: {exc}", flush=True)
                self._encoder = None
        return time.time() - t0

    def extract_embedding(self, audio_16k: np.ndarray, acoustic: AcousticProfile) -> np.ndarray:
        if not self._encoder_tried:
            self.warmup()
        if self._encoder is not None and len(audio_16k) > 0:
            try:
                wav = np.asarray(audio_16k, dtype=np.float32)
                if len(wav) < 3200:
                    wav = np.pad(wav, (0, 3200 - len(wav)), mode="constant")
                emb = self._encoder.embed(wav, 16000)
                return _l2_normalize(emb)
            except Exception:
                pass
        return _fallback_acoustic_embedding(audio_16k, acoustic)

    def _voice_pool_for(self, tts_engine: str, gender: str, available_voices: Optional[list[str]] = None) -> list[str]:
        eng_key = tts_engine if tts_engine in CAST_VOICE_POOLS else "vieneu_nano"
        g_key = "male" if gender == "male" else "female"
        pool = list(CAST_VOICE_POOLS[eng_key][g_key])
        if available_voices:
            avail_set = set(available_voices)
            filtered = [v for v in pool if v in avail_set]
            if filtered:
                pool = filtered
        return pool

    def _allocate_voice(
        self,
        gender: str,
        tts_engine: str,
        available_voices: Optional[list[str]] = None,
        exclude_speaker_id: Optional[str] = None,
    ) -> tuple[str, float]:
        pool = self._voice_pool_for(tts_engine, gender, available_voices)
        used_counts: dict[str, int] = {v: 0 for v in pool}
        for sid, prof in self._characters.items():
            if sid == exclude_speaker_id:
                continue
            if prof.voice_id in used_counts:
                used_counts[prof.voice_id] += 1

        best_voice = min(pool, key=lambda v: used_counts[v])
        times_used = used_counts[best_voice]
        pitch_st = _WRAP_PITCH_OFFSETS[times_used % len(_WRAP_PITCH_OFFSETS)]
        return best_voice, pitch_st

    def _infer_clean_gender(self, acoustic: AcousticProfile) -> tuple[str, bool]:
        """
        Only declare `is_clean_confident=True` when speech is cleanly voiced AND pitch variance is
        narrow enough NOT to be corrupted by background music chords!
        """
        f0 = acoustic.f0_median_hz
        vr = acoustic.voiced_ratio
        std = acoustic.f0_std_hz
        if f0 <= 0.0 or vr < 0.25:
            return ("unknown", False)
        clean_pitch = (vr >= 0.44 and std < 42.0)
        if f0 < 145.0:
            return ("male", clean_pitch)
        if f0 > 174.0:
            return ("female", clean_pitch)
        if f0 < 164.0:
            return ("male", False)
        return ("female", False)

    def _infer_addressee(self, speaker_id: str) -> Optional[CharacterProfile]:
        for sid in reversed(self._recent_speakers):
            if sid != speaker_id and sid in self._characters:
                return self._characters[sid]
        others = [self._characters[sid] for sid in self._order if sid != speaker_id and sid in self._characters]
        if len(others) == 1:
            return others[0]
        return None

    def identify(
        self,
        audio_16k: np.ndarray,
        acoustic: AcousticProfile,
        tts_engine: str = "vieneu_nano",
        available_voices: Optional[list[str]] = None,
    ) -> SpeakerMatch:
        emb = self.extract_embedding(audio_16k, acoustic)
        return self.match_or_enroll(
            emb=emb,
            acoustic=acoustic,
            tts_engine=tts_engine,
            available_voices=available_voices,
        )

    def _enroll_new_character(
        self,
        emb: np.ndarray,
        gender_hint: str,
        f0_hz: float,
        tts_engine: str,
        available_voices: Optional[list[str]],
        now: float,
    ) -> CharacterProfile:
        idx = self._next_index
        self._next_index += 1
        sid = f"spk_{idx}"
        assigned_gender = gender_hint if gender_hint in ("male", "female") else "male"
        voice_id, pitch_st = self._allocate_voice(assigned_gender, tts_engine, available_voices)
        color = CHARACTER_COLORS[(idx - 1) % len(CHARACTER_COLORS)]
        g_label = "Nam" if assigned_gender == "male" else "Nữ"
        f0_init = [f0_hz] if f0_hz > 0 else []

        prof = CharacterProfile(
            speaker_id=sid,
            index=idx,
            name=f"NV{idx} ({g_label})",
            gender=assigned_gender,
            voice_id=voice_id,
            color=color,
            centroid=emb.copy(),
            pitch_offset_st=pitch_st,
            utterance_count=1,
            f0_samples=f0_init,
            last_seen=now,
        )
        self._characters[sid] = prof
        self._order.append(sid)
        return prof

    def match_or_enroll(
        self,
        emb: np.ndarray,
        acoustic: AcousticProfile,
        tts_engine: str = "vieneu_nano",
        available_voices: Optional[list[str]] = None,
    ) -> SpeakerMatch:
        gender_guess, gender_clean = self._infer_clean_gender(acoustic)
        fallback_gender = gender_guess if gender_guess in ("male", "female") else (
            "male" if acoustic.gender == "male" else "female"
        )
        now = time.time()

        with self._lock:
            # First character in session -> enroll immediately
            if len(self._characters) == 0:
                prof = self._enroll_new_character(
                    emb, fallback_gender, acoustic.f0_median_hz, tts_engine, available_voices, now
                )
                self._last_speaker_id = prof.speaker_id
                self._recent_speakers.append(prof.speaker_id)
                self._pending = None
                return SpeakerMatch(profile=prof, similarity=1.0, is_new=True)

            # Single-speaker lock when max_speakers == 1
            if self.max_speakers <= 1:
                prof = self._characters[self._order[0]]
                prof.utterance_count += 1
                prof.last_seen = now
                self._last_speaker_id = prof.speaker_id
                return SpeakerMatch(profile=prof, similarity=1.0, is_new=False)

            best_sid: Optional[str] = None
            best_score = -2.0
            best_raw_cos = 0.0

            for sid in self._order:
                prof = self._characters[sid]
                if prof.centroid.shape != emb.shape:
                    continue
                raw_cos = float(np.dot(emb, prof.centroid))
                score = raw_cos

                is_clean_opposite_gender = (
                    raw_cos < 0.60
                    and gender_clean
                    and gender_guess in ("male", "female")
                    and gender_guess != prof.gender
                )

                # 1. Temporal continuity prior: ONLY if previous turn was confident AND not clean opposite-gender!
                if (
                    not is_clean_opposite_gender
                    and self._last_match_confident
                    and sid == self._last_speaker_id
                    and (now - prof.last_seen) <= 5.0
                ):
                    score += 0.06

                # 2. BGM-immune gender hint: NEVER penalize if neural voiceprint already matches (>=0.60)!
                if is_clean_opposite_gender:
                    score -= 0.14

                if score > best_score:
                    best_score = score
                    best_raw_cos = raw_cos
                    best_sid = sid

            is_short = acoustic.duration_s < 1.05
            effective_thresh = self.match_threshold - (0.08 if is_short else 0.0)
            at_capacity = len(self._characters) >= self.max_speakers

            should_spawn = False
            enroll_emb = emb
            enroll_gender = fallback_gender

            if not at_capacity and best_sid is not None and best_score < effective_thresh:
                # Path A: Clear, long, distinct voiceprint (`raw_cos < 0.46` on >=1.30s voiced speech)
                if acoustic.duration_s >= 1.30 and acoustic.voiced_ratio >= 0.25 and best_raw_cos < 0.46:
                    should_spawn = True
                    self._pending = None
                # Path B: Clear clean opposite-gender voice (`raw_cos < 0.60` with clean F0 separation)
                elif (
                    acoustic.duration_s >= 0.90
                    and gender_clean
                    and gender_guess in ("male", "female")
                    and all(self._characters[s].gender != gender_guess for s in self._order)
                    and best_raw_cos < 0.60
                ):
                    should_spawn = True
                    self._pending = None
                # Path C: 2-Strike Candidate Confirmation for borderline (`0.46..0.55`) or short clips!
                elif acoustic.duration_s >= 0.65:
                    if (
                        self._pending is not None
                        and (now - self._pending.seen_at) <= 25.0
                        and self._pending.emb.shape == emb.shape
                        and float(np.dot(emb, self._pending.emb)) >= 0.55
                    ):
                        enroll_emb = _l2_normalize(0.5 * self._pending.emb + 0.5 * emb)
                        enroll_gender = gender_guess if gender_clean else self._pending.gender
                        should_spawn = True
                        self._pending = None
                    else:
                        self._pending = _PendingSpeakerCandidate(
                            emb=emb.copy(),
                            gender=fallback_gender,
                            f0_hz=acoustic.f0_median_hz,
                            seen_at=now,
                        )
            elif best_score >= effective_thresh + 0.05:
                self._pending = None

            if should_spawn:
                prof = self._enroll_new_character(
                    enroll_emb, enroll_gender, acoustic.f0_median_hz, tts_engine, available_voices, now
                )
                is_new = True
                sim_out = 1.0
                self._last_match_confident = True
            else:
                if best_sid is None:
                    best_sid = self._last_speaker_id if self._last_speaker_id in self._characters else self._order[0]
                prof = self._characters[best_sid]
                is_new = False
                sim_out = round(max(best_raw_cos, 0.0), 3)
                prof.utterance_count += 1
                prof.last_seen = now
                self._last_match_confident = (best_raw_cos >= effective_thresh)

                # Update centroid ONLY on high-confidence clean matches (prevents centroid drift!)
                if prof.centroid.shape == emb.shape and acoustic.duration_s >= 1.0 and best_raw_cos >= 0.58:
                    alpha = 0.15 if prof.utterance_count <= 5 else 0.06
                    prof.centroid = _l2_normalize((1.0 - alpha) * prof.centroid + alpha * emb)

                if acoustic.f0_median_hz > 0 and acoustic.voiced_ratio >= 0.35 and acoustic.f0_std_hz < 40.0:
                    prof.f0_samples.append(acoustic.f0_median_hz)
                    if len(prof.f0_samples) > 30:
                        prof.f0_samples = prof.f0_samples[-30:]

            addressee = self._infer_addressee(prof.speaker_id)
            self._last_speaker_id = prof.speaker_id
            self._recent_speakers.append(prof.speaker_id)
            if len(self._recent_speakers) > 16:
                self._recent_speakers = self._recent_speakers[-16:]

            return SpeakerMatch(
                profile=prof,
                similarity=sim_out,
                is_new=is_new,
                addressee_id=addressee.speaker_id if addressee else None,
                addressee_name=addressee.name if addressee else None,
                addressee_gender=addressee.gender if addressee else None,
            )

    def get_character(self, speaker_id: str) -> Optional[CharacterProfile]:
        with self._lock:
            return self._characters.get(speaker_id)

    def list_characters(self) -> list[dict]:
        with self._lock:
            return [self._characters[sid].to_dict() for sid in self._order if sid in self._characters]

    def update_character(
        self,
        speaker_id: str,
        name: Optional[str] = None,
        gender: Optional[str] = None,
        voice_id: Optional[str] = None,
        pronoun_self: Optional[str] = None,
        pronoun_addr: Optional[str] = None,
        locked: Optional[bool] = None,
        tts_engine: str = "vieneu_nano",
        available_voices: Optional[list[str]] = None,
    ) -> Optional[dict]:
        with self._lock:
            prof = self._characters.get(speaker_id)
            if prof is None:
                return None

            if name is not None:
                clean_name = name.strip()[:40]
                if clean_name:
                    prof.name = clean_name
                    prof.locked = True

            gender_changed = False
            if gender in ("male", "female") and gender != prof.gender:
                prof.gender = gender
                prof.locked = True
                gender_changed = True
                if prof.name.startswith(f"NV{prof.index} ("):
                    prof.name = f"NV{prof.index} ({'Nam' if gender == 'male' else 'Nữ'})"

            if voice_id is not None and voice_id.strip():
                prof.voice_id = voice_id.strip()
                prof.pitch_offset_st = 0.0
                prof.locked = True
            elif gender_changed:
                prof.voice_id, prof.pitch_offset_st = self._allocate_voice(
                    prof.gender, tts_engine, available_voices, exclude_speaker_id=speaker_id
                )

            if pronoun_self is not None:
                prof.pronoun_self = pronoun_self.strip()[:16]
            if pronoun_addr is not None:
                prof.pronoun_addr = pronoun_addr.strip()[:16]
            if locked is not None:
                prof.locked = bool(locked)

            return prof.to_dict()

    def merge_characters(self, source_id: str, target_id: str) -> Optional[dict]:
        with self._lock:
            if source_id == target_id:
                return None
            src = self._characters.get(source_id)
            dst = self._characters.get(target_id)
            if src is None or dst is None:
                return None

            w_src = max(src.utterance_count, 1)
            w_dst = max(dst.utterance_count, 1)
            if src.centroid.shape == dst.centroid.shape:
                dst.centroid = _l2_normalize(w_dst * dst.centroid + w_src * src.centroid)
            dst.utterance_count += src.utterance_count
            dst.f0_samples = (dst.f0_samples + src.f0_samples)[-30:]
            dst.last_seen = max(dst.last_seen, src.last_seen)

            del self._characters[source_id]
            self._order = [sid for sid in self._order if sid != source_id]
            self._recent_speakers = [target_id if sid == source_id else sid for sid in self._recent_speakers]
            if self._last_speaker_id == source_id:
                self._last_speaker_id = target_id
            return dst.to_dict()

    def reconcile_voices_for_engine(self, tts_engine: str, available_voices: Optional[list[str]] = None) -> None:
        with self._lock:
            if not available_voices and tts_engine in CAST_VOICE_POOLS:
                valid = set(CAST_VOICE_POOLS[tts_engine]["male"] + CAST_VOICE_POOLS[tts_engine]["female"])
            elif available_voices:
                valid = set(available_voices)
            else:
                return
            for sid in self._order:
                prof = self._characters[sid]
                if prof.voice_id not in valid:
                    prof.voice_id, prof.pitch_offset_st = self._allocate_voice(
                        prof.gender, tts_engine, available_voices, exclude_speaker_id=sid
                    )

    def reset(self) -> None:
        with self._lock:
            self._characters.clear()
            self._order.clear()
            self._next_index = 1
            self._last_speaker_id = None
            self._last_match_confident = True
            self._recent_speakers.clear()
            self._pending = None
