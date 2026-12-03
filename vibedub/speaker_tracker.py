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

# Subtle semitone offsets when same-gender cast exceeds distinct voice count
_WRAP_PITCH_OFFSETS = [0.0, -0.55, +0.55, -0.95, +0.95]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-8 or not np.isfinite(norm):
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _fallback_acoustic_embedding(audio_16k: np.ndarray, acoustic: AcousticProfile) -> np.ndarray:
    """
    Lightweight 32-dim spectral + F0 voiceprint fallback used only if speaker_encoder.onnx
    is unavailable. Captures log-mel band statistics + F0 distribution.
    """
    x = audio_16k.astype(np.float32, copy=False)
    if len(x) < 512:
        return np.zeros(32, dtype=np.float32)
    # 24 log-frequency energy bands over voiced/active frames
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
    mat = np.stack(specs, axis=0)  # (F, 257)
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
class CharacterProfile:
    speaker_id: str
    index: int
    name: str
    gender: str                           # "male" | "female"
    voice_id: str                         # Pinned Vietnamese TTS voice name
    color: str
    centroid: np.ndarray                  # L2-normalized neural x-vector (192,)
    pitch_offset_st: float = 0.0          # Subtle semitone offset if voice pool wraps
    pronoun_self: str = ""                # Optional manual override e.g. "anh", "em", "tao"
    pronoun_addr: str = ""                # Optional manual override e.g. "em", "anh", "mày"
    locked: bool = False                  # True if user edited name/gender/voice in Cast UI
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
    Persistent multi-character speaker diarization & voice-pinning engine for realtime movie dubbing.
    - Extracts 192-dim neural x-vector voiceprints via local ONNX `speaker_encoder.onnx` (~19ms CPU).
    - Enforces strict cross-gender separation so Male A is never assigned Female B's voice.
    - Pins a unique Vietnamese voice to each character for the entire session (never swaps voice on emotion!).
    - Tracks conversation turns to infer the current addressee for consistent Vietnamese pronouns.
    """

    def __init__(
        self,
        match_threshold: float = 0.62,
        max_speakers: int = 8,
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
        self._recent_speakers: list[str] = []  # Most recent speaker IDs (for addressee inference)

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
                self.match_threshold = float(np.clip(match_threshold, 0.35, 0.90))
            if max_speakers is not None:
                self.max_speakers = int(np.clip(max_speakers, 2, 16))

    def warmup(self) -> float:
        """Load frozen neural ONNX speaker encoder (~19ms per utterance on CPU)."""
        t0 = time.time()
        with self._lock:
            if self._encoder is not None or self._encoder_tried:
                return 0.0
            self._encoder_tried = True
            try:
                from vieneu._v3_turbo_engine.speaker import OnnxSpeakerEncoder

                local_path = _find_cached_speaker_onnx()
                if local_path:
                    self._encoder = OnnxSpeakerEncoder(local_path, device="cpu", max_seconds=12.0)
                else:
                    self._encoder = OnnxSpeakerEncoder.from_pretrained(
                        "pnnbao-ump/VieNeu-TTS-v3-Turbo", device="cpu", max_seconds=12.0
                    )
                # Run a 0.5s dummy warmup to pre-compile ORT graph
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
                if len(wav) < 1600:
                    wav = np.pad(wav, (0, 1600 - len(wav)), mode="constant")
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
        """Pick an unused voice matching `gender`, or wrap around with a distinct pitch offset."""
        pool = self._voice_pool_for(tts_engine, gender, available_voices)
        used_counts: dict[str, int] = {v: 0 for v in pool}
        for sid, prof in self._characters.items():
            if sid == exclude_speaker_id:
                continue
            if prof.voice_id in used_counts:
                used_counts[prof.voice_id] += 1

        # Prefer least-used voice (0 = completely unused!)
        best_voice = min(pool, key=lambda v: used_counts[v])
        times_used = used_counts[best_voice]
        pitch_st = _WRAP_PITCH_OFFSETS[times_used % len(_WRAP_PITCH_OFFSETS)]
        return best_voice, pitch_st

    def _infer_strong_gender(self, acoustic: AcousticProfile) -> tuple[str, bool]:
        """Returns (gender_guess, is_confident)."""
        f0 = acoustic.f0_median_hz
        vr = acoustic.voiced_ratio
        if f0 <= 0.0 or vr < 0.18:
            return ("unknown", False)
        if f0 < 148.0:
            return ("male", True)
        if f0 > 188.0:
            return ("female", True)
        if f0 < 164.0:
            return ("male", False)
        return ("female", False)

    def _infer_addressee(self, speaker_id: str) -> Optional[CharacterProfile]:
        """Find the most recent DIFFERENT character spoken to in this conversation."""
        for sid in reversed(self._recent_speakers):
            if sid != speaker_id and sid in self._characters:
                return self._characters[sid]
        # Fallback: if there is exactly one other character in the cast, assume talking to them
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
        """
        Identify which character spoke this utterance, or enroll a new character with a pinned voice.
        """
        emb = self.extract_embedding(audio_16k, acoustic)
        return self.match_or_enroll(
            emb=emb,
            acoustic=acoustic,
            tts_engine=tts_engine,
            available_voices=available_voices,
        )

    def match_or_enroll(
        self,
        emb: np.ndarray,
        acoustic: AcousticProfile,
        tts_engine: str = "vieneu_nano",
        available_voices: Optional[list[str]] = None,
    ) -> SpeakerMatch:
        """
        Match a pre-extracted voiceprint embedding against existing characters or enroll a new one.
        Separated from `extract_embedding` so the pipeline can run embedding extraction in parallel
        with ASR while only mutating cast state AFTER ASR confirms real (non-hallucinated) speech.
        """
        gender_guess, gender_strong = self._infer_strong_gender(acoustic)
        now = time.time()

        with self._lock:
            best_sid: Optional[str] = None
            best_score = -1.0
            best_raw_cos = 0.0

            for sid in self._order:
                prof = self._characters[sid]
                if prof.centroid.shape != emb.shape:
                    continue
                raw_cos = float(np.dot(emb, prof.centroid))
                score = raw_cos

                # Strict cross-gender guard: prevent Male A from ever matching Female B!
                if gender_guess in ("male", "female") and prof.gender in ("male", "female"):
                    if gender_guess != prof.gender:
                        if gender_strong or prof.locked or prof.utterance_count >= 2:
                            score -= 0.38
                        else:
                            score -= 0.16
                    else:
                        # Small consistency bonus for matching confirmed gender & close F0
                        if prof.avg_f0_hz > 0 and acoustic.f0_median_hz > 0:
                            f0_diff = abs(prof.avg_f0_hz - acoustic.f0_median_hz)
                            if f0_diff < 28.0:
                                score += 0.04
                            elif f0_diff > 75.0:
                                score -= 0.08

                if score > best_score:
                    best_score = score
                    best_raw_cos = raw_cos
                    best_sid = sid

            # Adaptive threshold: short utterances (<0.85s) have noisier embeddings -> lower threshold
            # and avoid creating ghost speakers from tiny blips (<0.70s).
            is_short = acoustic.duration_s < 0.85
            effective_thresh = self.match_threshold - (0.10 if is_short else 0.0)
            at_capacity = len(self._characters) >= self.max_speakers
            same_dim_exists = best_sid is not None

            can_spawn_new = (
                (len(self._characters) == 0)
                or (
                    not at_capacity
                    and same_dim_exists
                    and best_score < effective_thresh
                    and (acoustic.duration_s >= 0.70 or (gender_strong and best_score < 0.35))
                )
            )

            if can_spawn_new:
                # Create a new persistent character!
                idx = self._next_index
                self._next_index += 1
                sid = f"spk_{idx}"
                assigned_gender = gender_guess if gender_guess in ("male", "female") else (
                    "male" if (acoustic.gender == "male") else "female"
                )
                voice_id, pitch_st = self._allocate_voice(assigned_gender, tts_engine, available_voices)
                color = CHARACTER_COLORS[(idx - 1) % len(CHARACTER_COLORS)]
                g_label = "Nam" if assigned_gender == "male" else "Nữ"
                f0_init = [acoustic.f0_median_hz] if acoustic.f0_median_hz > 0 else []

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
                is_new = True
                sim_out = 1.0
            else:
                if best_sid is None:
                    # Safe fallback if embedding dimensions differed (e.g. transient encoder fallback)
                    if gender_guess in ("male", "female"):
                        same_g = [sid for sid in self._order if self._characters[sid].gender == gender_guess]
                        best_sid = same_g[-1] if same_g else (self._last_speaker_id or self._order[0])
                    else:
                        best_sid = self._last_speaker_id if self._last_speaker_id in self._characters else self._order[0]
                prof = self._characters[best_sid]
                is_new = False
                sim_out = round(max(best_raw_cos, 0.0), 3)
                prof.utterance_count += 1
                prof.last_seen = now

                # Update centroid only on clean, confident, same-dimension utterances (prevents voiceprint drift)
                if prof.centroid.shape == emb.shape and acoustic.duration_s >= 0.80 and best_score >= effective_thresh:
                    alpha = 0.20 if prof.utterance_count <= 4 else 0.10
                    prof.centroid = _l2_normalize((1.0 - alpha) * prof.centroid + alpha * emb)

                # Stabilize F0 history & gender (only if unlocked & early in session)
                if acoustic.f0_median_hz > 0 and acoustic.voiced_ratio >= 0.25:
                    prof.f0_samples.append(acoustic.f0_median_hz)
                    if len(prof.f0_samples) > 30:
                        prof.f0_samples = prof.f0_samples[-30:]
                    if not prof.locked and prof.utterance_count <= 3:
                        med_f0 = float(np.median(prof.f0_samples))
                        new_g = "male" if med_f0 < 164.0 else "female"
                        if new_g != prof.gender and (med_f0 < 148.0 or med_f0 > 188.0):
                            prof.gender = new_g
                            prof.voice_id, prof.pitch_offset_st = self._allocate_voice(
                                new_g, tts_engine, available_voices, exclude_speaker_id=prof.speaker_id
                            )
                            if prof.name.startswith(f"NV{prof.index} ("):
                                prof.name = f"NV{prof.index} ({'Nam' if new_g == 'male' else 'Nữ'})"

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
                # Re-allocate a matching gender voice cleanly when user flips gender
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
        """Merge a split cluster `source_id` into `target_id` and average their voiceprints."""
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
        """When switching TTS engines (e.g. vieneu_nano <-> vieneu_turbo), remap invalid voice IDs cleanly."""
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
            self._recent_speakers.clear()
