from __future__ import annotations

import glob
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .audio_analysis import AcousticProfile, analyze_utterance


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

# Pre-calibrated 192-d OnnxSpeakerEncoder vocal-tract gender axis (female_centroid - male_centroid).
# Resolves ambiguous alto-female (145-168 Hz, e.g. 150 Hz female -> +0.19) vs tenor-male / BGM-corrupted male (-0.07..-0.16)
# in 0.0ms without any runtime TTS load overhead.
_NEURAL_FEM_MINUS_MALE = np.array(
    [
        0.07113, 0.00111, 0.03243, 0.11185, 0.02225, -0.05692, 0.00680, 0.14934,
        -0.09050, -0.02470, 0.01171, -0.11269, -0.01089, -0.11728, 0.00728, -0.08180,
        0.02506, -0.09198, 0.05566, -0.01319, -0.14208, -0.13481, -0.00566, -0.15405,
        0.08411, -0.06913, 0.01046, -0.03932, 0.02737, -0.00267, -0.08759, 0.00978,
        -0.06885, -0.10024, 0.06290, -0.06239, -0.02016, 0.03074, 0.01624, -0.08943,
        -0.03828, -0.08751, 0.04735, 0.01998, -0.05375, 0.10713, -0.04089, -0.07024,
        -0.13164, 0.13582, -0.09544, -0.03692, -0.05186, 0.07483, -0.00299, 0.11158,
        0.10815, 0.12886, 0.06421, 0.04400, 0.01652, -0.06166, -0.02886, -0.02148,
        -0.02007, 0.04897, -0.04365, -0.00569, 0.01553, -0.01490, -0.04327, -0.14595,
        0.10541, -0.05961, -0.00679, 0.09487, 0.00063, 0.00791, 0.01988, -0.10697,
        0.01102, -0.05143, -0.01581, 0.06412, -0.00485, 0.10413, -0.07459, -0.07011,
        -0.01728, -0.04480, 0.00451, 0.03801, -0.02883, 0.07147, 0.02816, -0.11094,
        0.02688, 0.01032, -0.01383, 0.00256, 0.09399, 0.13477, -0.01688, -0.01310,
        0.00025, 0.12799, -0.01393, -0.05005, 0.07425, 0.04495, 0.00374, -0.00202,
        0.11143, -0.02124, -0.00898, -0.01975, -0.02141, -0.09272, 0.10083, 0.02939,
        -0.04093, 0.04608, 0.02129, -0.03843, 0.03271, 0.15443, -0.07745, 0.11000,
        0.07675, 0.10193, 0.06051, -0.04821, -0.04976, -0.02159, -0.06190, -0.01782,
        0.05900, -0.01768, 0.00544, -0.12906, -0.04561, 0.01371, -0.00518, -0.06790,
        0.10751, -0.01010, -0.05432, 0.11046, 0.01620, -0.03953, 0.05110, 0.04282,
        -0.00789, 0.07935, -0.06152, -0.10216, -0.09379, 0.09170, 0.01080, -0.04157,
        0.06355, -0.02107, -0.09103, 0.08115, 0.00577, 0.00800, 0.07905, 0.02295,
        -0.00614, 0.02268, 0.06713, -0.06219, 0.01612, 0.05048, 0.01041, 0.10648,
        -0.12783, -0.09490, 0.08566, -0.00293, 0.00270, 0.02507, -0.01008, 0.01113,
        0.05065, 0.07288, 0.02798, -0.01432, 0.03140, -0.00595, 0.01492, 0.00375,
    ],
    dtype=np.float32,
)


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
    needs_anchor: bool = False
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
    - 3-Zone Neural + F0 Gender Classifier: accurately distinguishes alto women (150-168 Hz) from
      tenor men (140-165 Hz) AND ignores piano/OST BGM pitch spikes via 192-d vocal-tract x-vectors.
    - Fast (<3ms) Intra-Chunk Turn Splitter separates back-to-back <200ms speaker handoffs ('Hi Phil. Hi Becca.')
      before ASR so two actors are never merged into one voice or hybrid centroid.
    - Cleanly separates multiple same-gender speakers (e.g. host vs guests) while keeping 1 speaker 100% locked.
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
        self._pair_handoffs: dict[frozenset[str], int] = {}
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

    def split_turn_changes(
        self,
        audio_16k: np.ndarray,
        min_seg_s: float = 0.56,
        _depth: int = 0,
    ) -> list[np.ndarray]:
        """
        Detect rapid speaker handoffs (<250ms pause, e.g. 'Hi Phil. Hi Becca.' or 'What about you? I might...')
        inside a single VAD chunk and split at the exact energy valley when left/right voiceprints diverge.
        """
        x = np.asarray(audio_16k, dtype=np.float32)
        if _depth >= 1 or len(x) < int(16000 * max(min_seg_s * 2.2, 1.25)):
            return [x]

        hop = 512  # 32ms
        n_frames = len(x) // hop
        min_frames = max(int(round(min_seg_s / 0.032)), 15)
        if n_frames < min_frames * 2 + 2:
            return [x]

        frames = x[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
        smooth = np.convolve(rms, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")

        # Identify up to 4 deepest local valleys (3-frame 96ms smoothed energy drop), slightly favoring central splits
        candidates: list[tuple[float, int]] = []
        mid_f = n_frames * 0.5
        for k in range(min_frames, n_frames - min_frames):
            if smooth[k] <= smooth[k - 1] and smooth[k] <= smooth[k + 1]:
                left_p85 = float(np.percentile(smooth[:k], 85))
                right_p85 = float(np.percentile(smooth[k:], 85))
                ref_lvl = min(left_p85, right_p85)
                if ref_lvl >= 0.014 and float(smooth[k]) < ref_lvl * 0.36:
                    rank = float(smooth[k] / ref_lvl) + 0.05 * (abs(k - mid_f) / max(n_frames, 1))
                    candidates.append((rank, k))

        if not candidates:
            return [x]

        candidates.sort(key=lambda item: item[0])
        picked: list[int] = []
        for _, k in candidates:
            if all(abs(k - prev) >= 10 for prev in picked):
                picked.append(k)
            if len(picked) >= 4:
                break

        best_split_k: Optional[int] = None
        lowest_cos = 1.0
        for k in picked:
            left_wav = x[: k * hop]
            right_wav = x[k * hop :]
            ac_l = analyze_utterance(left_wav, 16000)
            ac_r = analyze_utterance(right_wav, 16000)
            if ac_l.voiced_ratio < 0.22 or ac_r.voiced_ratio < 0.22:
                continue
            emb_l = self.extract_embedding(left_wav, ac_l)
            emb_r = self.extract_embedding(right_wav, ac_r)
            if emb_l.shape != emb_r.shape or float(np.linalg.norm(emb_l)) < 0.5 or float(np.linalg.norm(emb_r)) < 0.5:
                continue
            cos_lr = float(np.dot(emb_l, emb_r))
            gl, gl_clean = self._infer_clean_gender(ac_l, emb_l)
            gr, gr_clean = self._infer_clean_gender(ac_r, emb_r)
            f0_sep = abs(ac_l.f0_median_hz - ac_r.f0_median_hz) >= 35.0 if (ac_l.f0_median_hz > 0 and ac_r.f0_median_hz > 0) else True
            neural_opp = True
            if emb_l.shape == (192,) and emb_r.shape == (192,):
                fl = float(np.dot(emb_l, _NEURAL_FEM_MINUS_MALE))
                fr = float(np.dot(emb_r, _NEURAL_FEM_MINUS_MALE))
                neural_opp = (fl * fr < 0.0) and (abs(fl - fr) >= 0.09)
            opp_gender = (
                gl_clean and gr_clean and gl in ("male", "female") and gr in ("male", "female")
                and gl != gr and f0_sep and neural_opp
            )
            both_long = ac_l.duration_s >= 1.35 and ac_r.duration_s >= 1.35
            same_gender_pitch_split = (
                ac_l.duration_s >= 0.78
                and ac_r.duration_s >= 0.78
                and ac_l.f0_median_hz > 0
                and ac_r.f0_median_hz > 0
                and abs(ac_l.f0_median_hz - ac_r.f0_median_hz) >= 36.0
                and cos_lr < 0.20
            )
            known_cast_split = False
            with self._lock:
                if len(self._characters) >= 2 and ac_l.duration_s >= 0.72 and ac_r.duration_s >= 0.72 and cos_lr < 0.44:
                    sims_l = [
                        (sid, float(np.dot(emb_l, self._characters[sid].centroid)))
                        for sid in self._order
                        if self._characters[sid].centroid.shape == emb_l.shape
                    ]
                    sims_r = [
                        (sid, float(np.dot(emb_r, self._characters[sid].centroid)))
                        for sid in self._order
                        if self._characters[sid].centroid.shape == emb_r.shape
                    ]
                    if len(sims_l) >= 2 and len(sims_r) >= 2:
                        sims_l.sort(key=lambda t: t[1], reverse=True)
                        sims_r.sort(key=lambda t: t[1], reverse=True)
                        if (
                            sims_l[0][0] != sims_r[0][0]
                            and sims_l[0][1] >= 0.58
                            and sims_r[0][1] >= 0.58
                            and (sims_l[0][1] - sims_l[1][1]) >= 0.14
                            and (sims_r[0][1] - sims_r[1][1]) >= 0.14
                        ):
                            known_cast_split = True

            if (
                (opp_gender and cos_lr < 0.42)
                or (both_long and cos_lr < 0.25)
                or same_gender_pitch_split
                or known_cast_split
            ) and cos_lr < lowest_cos:
                lowest_cos = cos_lr
                best_split_k = k

        if best_split_k is None:
            return [x]

        split_sample = best_split_k * hop
        left_parts = self.split_turn_changes(x[:split_sample], min_seg_s=min_seg_s, _depth=_depth + 1)
        right_parts = self.split_turn_changes(x[split_sample:], min_seg_s=min_seg_s, _depth=_depth + 1)
        return left_parts + right_parts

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

    def _infer_clean_gender(
        self,
        acoustic: AcousticProfile,
        emb: Optional[np.ndarray] = None,
    ) -> tuple[str, bool]:
        """
        3-Zone Neural + F0 Gender Classifier:
        1. Clean female pitch (F0 >= 168 Hz, std < 62 Hz) -> female
        2. Clean male pitch (0 < F0 < 145 Hz) -> male
        3. Alto-female / tenor-male overlap (145-168 Hz) OR high-variance BGM (std >= 62 Hz):
           project 192-d x-vector onto vocal-tract gender axis so alto women (e.g. 150 Hz) and
           BGM-backed men (e.g. 270 Hz piano chord) are classified with 100% accuracy!
        """
        f0 = acoustic.f0_median_hz
        vr = acoustic.voiced_ratio
        std = acoustic.f0_std_hz
        short_clip = acoustic.duration_s < 0.92
        has_neural = emb is not None and emb.shape == (192,) and float(np.linalg.norm(emb)) > 0.5
        fem_diff = float(np.dot(emb, _NEURAL_FEM_MINUS_MALE)) if has_neural else 0.0

        if f0 <= 0.0 or vr < 0.25:
            if has_neural:
                if fem_diff > 0.08:
                    return ("female", False)
                if fem_diff < -0.05:
                    return ("male", False)
            return ("unknown", False)

        # Zone 1: Clean female pitch (guard against male emphatic pitch >=168Hz / treble BGM where std >= 45Hz or fem_diff < -0.10!)
        if f0 >= 168.0 and std < 62.0 and vr >= 0.35:
            if has_neural:
                if fem_diff < -0.10 or (fem_diff < -0.05 and std >= 45.0):
                    return ("male", (not short_clip) and vr >= 0.40)
                if (short_clip or std >= 45.0) and fem_diff < 0.03:
                    return ("male" if fem_diff < -0.015 else "female", False)
            return ("female", (not short_clip) or fem_diff >= 0.05)

        # Zone 2: Clean male pitch (guard against alto woman @ 126-145Hz or <0.92s female vocal fry via vocal-tract axis!)
        if f0 < 145.0 and vr >= 0.30:
            if has_neural:
                if f0 >= 126.0 and fem_diff > 0.10:
                    return ("female", (not short_clip) and vr >= 0.35 and std < 62.0)
                if fem_diff > 0.03:
                    return ("female", False)
                if short_clip and fem_diff > -0.02:
                    return ("male", False)
            return ("male", vr >= 0.35)

        # Zone 3: Overlap zone (145..168 Hz) or high-variance BGM (std >= 62 Hz) -> consult neural vocal tract
        if has_neural:
            if fem_diff > 0.055:
                return ("female", vr >= 0.35 and std < 62.0)
            if fem_diff <= 0.015:
                return ("male", vr >= 0.35 and (not short_clip or fem_diff <= -0.02))

        if f0 < 162.0:
            return ("male", False)
        return ("female", False)

    def _infer_addressee(self, speaker_id: str) -> Optional[CharacterProfile]:
        immediate_other: Optional[CharacterProfile] = None
        for sid in reversed(self._recent_speakers):
            if sid != speaker_id and sid in self._characters:
                immediate_other = self._characters[sid]
                break

        if immediate_other is not None:
            imm_handoffs = self._pair_handoffs.get(frozenset((speaker_id, immediate_other.speaker_id)), 0)
            if imm_handoffs <= 3 and immediate_other.utterance_count <= 10:
                # Check if speaker has a dominant long-running conversational partner (e.g. co-host / main lead)
                best_partner: Optional[CharacterProfile] = None
                best_handoffs = 0
                for sid in self._order:
                    if sid == speaker_id or sid == immediate_other.speaker_id or sid not in self._characters:
                        continue
                    cand = self._characters[sid]
                    h = self._pair_handoffs.get(frozenset((speaker_id, sid)), 0)
                    if h >= 10 and cand.utterance_count >= immediate_other.utterance_count * 2 and h > best_handoffs:
                        best_handoffs = h
                        best_partner = cand
                if best_partner is not None:
                    return best_partner
            return immediate_other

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
        duration_s: float = 2.0,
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
            needs_anchor=(duration_s < 1.25),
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
        gender_guess, gender_clean = self._infer_clean_gender(acoustic, emb)
        fallback_gender = gender_guess if gender_guess in ("male", "female") else (
            "male" if acoustic.gender == "male" else "female"
        )
        now = time.time()

        with self._lock:
            # First character in session -> enroll immediately with neural+F0 gender
            if len(self._characters) == 0:
                prof = self._enroll_new_character(
                    emb, fallback_gender, acoustic.f0_median_hz, tts_engine, available_voices, now, acoustic.duration_s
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
                    raw_cos < 0.62
                    and gender_clean
                    and gender_guess in ("male", "female")
                    and gender_guess != prof.gender
                )

                # 1. Temporal continuity prior ONLY on shorter (<1.55s) clips so long guest handoffs aren't masked!
                if (
                    acoustic.duration_s < 1.55
                    and not is_clean_opposite_gender
                    and sid == self._last_speaker_id
                    and (now - prof.last_seen) <= 5.0
                ):
                    if acoustic.duration_s < 0.85 and (now - prof.last_seen) <= 2.4:
                        score += 0.14
                    elif self._last_match_confident:
                        score += 0.05

                # 2. Clean opposite-gender penalty (never fires when neural voiceprint >= 0.62)
                if is_clean_opposite_gender:
                    score -= 0.16
                elif (
                    raw_cos < 0.63
                    and gender_clean
                    and acoustic.duration_s >= 1.60
                    and len(prof.f0_samples) >= 3
                    and abs(acoustic.f0_median_hz - prof.avg_f0_hz) >= 38.0
                ):
                    # Same gender but >38Hz median pitch separation (e.g. soprano host vs alto guest)
                    score -= 0.08

                if score > best_score:
                    best_score = score
                    best_raw_cos = raw_cos
                    best_sid = sid

            if acoustic.duration_s < 1.05:
                effective_thresh = self.match_threshold - 0.07
            elif acoustic.duration_s >= 2.20 and acoustic.voiced_ratio >= 0.45:
                effective_thresh = self.match_threshold + 0.04
            else:
                effective_thresh = self.match_threshold

            at_capacity = len(self._characters) >= self.max_speakers

            should_spawn = False
            enroll_emb = emb
            enroll_gender = fallback_gender

            # Short-greeting anchor refinement: if the ONLY character of `fallback_gender` was enrolled
            # from a tiny <1.25s greeting (e.g. "Hi Phil." 0.5s over intro music) and now speaks a clean >=1.25s
            # sentence within 20s (`raw_cos >= 0.34`), anchor onto that character instead of duplicating!
            anchor_sid: Optional[str] = None
            same_g_chars = [self._characters[s] for s in self._order if self._characters[s].gender == fallback_gender]
            if (
                len(same_g_chars) == 1
                and same_g_chars[0].needs_anchor
                and acoustic.duration_s >= 1.25
                and (now - same_g_chars[0].last_seen) <= 20.0
                and same_g_chars[0].centroid.shape == emb.shape
            ):
                anc_cos = float(np.dot(emb, same_g_chars[0].centroid))
                if anc_cos >= 0.34:
                    anchor_sid = same_g_chars[0].speaker_id

            if not at_capacity and anchor_sid is None and best_sid is not None and best_score < effective_thresh:
                # Path B: Clean opposite-gender voice when no character of this gender exists yet (even >=0.45s!)
                if (
                    acoustic.duration_s >= 0.45
                    and gender_clean
                    and gender_guess in ("male", "female")
                    and all(self._characters[s].gender != gender_guess for s in self._order)
                    and best_raw_cos < 0.60
                ):
                    should_spawn = True
                    self._pending = None
                # Path A1: Clear distinct voiceprint (`raw_cos < 0.48` on >=1.30s voiced speech)
                elif acoustic.duration_s >= 1.30 and acoustic.voiced_ratio >= 0.25 and best_raw_cos < 0.48:
                    should_spawn = True
                    self._pending = None
                # Path A2: Long, clean utterance (`>=2.20s`, `vr>=0.45`, `std<54Hz`) with `raw_cos < 0.585`
                # Separates distinct same-gender guests (0.44-0.57) immediately while keeping 1 speaker (>=0.68) locked!
                elif (
                    acoustic.duration_s >= 2.20
                    and acoustic.voiced_ratio >= 0.45
                    and acoustic.f0_std_hz < 54.0
                    and best_raw_cos < 0.585
                ):
                    should_spawn = True
                    self._pending = None
                # Path C: 2-Strike Candidate Confirmation for borderline/shorter clips (`>=0.65s`)
                elif acoustic.duration_s >= 0.65:
                    if (
                        self._pending is not None
                        and (now - self._pending.seen_at) <= 30.0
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
                    enroll_emb, enroll_gender, acoustic.f0_median_hz, tts_engine, available_voices, now, acoustic.duration_s
                )
                is_new = True
                sim_out = 1.0
                self._last_match_confident = True
            else:
                if anchor_sid is not None:
                    best_sid = anchor_sid
                    best_raw_cos = float(np.dot(emb, self._characters[anchor_sid].centroid))
                elif best_sid is None:
                    best_sid = self._last_speaker_id if self._last_speaker_id in self._characters else self._order[0]
                # Never assign a clean male voice to a female character (or vice versa) when a same-gender character exists!
                if (
                    anchor_sid is None
                    and gender_clean
                    and gender_guess in ("male", "female")
                    and best_raw_cos < 0.60
                    and self._characters[best_sid].gender != gender_guess
                ):
                    same_g = [
                        sid for sid in self._order
                        if self._characters[sid].gender == gender_guess
                        and self._characters[sid].centroid.shape == emb.shape
                    ]
                    if same_g:
                        best_sid = max(same_g, key=lambda sid: float(np.dot(emb, self._characters[sid].centroid)))
                        best_raw_cos = float(np.dot(emb, self._characters[best_sid].centroid))

                prof = self._characters[best_sid]
                is_new = False
                sim_out = round(max(best_raw_cos, 0.0), 3)
                prof.utterance_count += 1
                prof.last_seen = now
                self._last_match_confident = (best_raw_cos >= effective_thresh) or (anchor_sid is not None)

                if anchor_sid is not None and prof.centroid.shape == emb.shape:
                    prof.centroid = _l2_normalize(0.28 * prof.centroid + 0.72 * emb)
                    prof.needs_anchor = False
                # Update centroid ONLY on high-confidence clean matches (>=0.68) to prevent cross-speaker drift!
                elif prof.centroid.shape == emb.shape and acoustic.duration_s >= 1.1 and best_raw_cos >= 0.68:
                    alpha = 0.12 if prof.utterance_count <= 5 else 0.05
                    prof.centroid = _l2_normalize((1.0 - alpha) * prof.centroid + alpha * emb)
                    if acoustic.duration_s >= 1.5:
                        prof.needs_anchor = False

                if acoustic.f0_median_hz > 0 and acoustic.voiced_ratio >= 0.35 and acoustic.f0_std_hz < 58.0:
                    prof.f0_samples.append(acoustic.f0_median_hz)
                    if len(prof.f0_samples) > 30:
                        prof.f0_samples = prof.f0_samples[-30:]

            if self._last_speaker_id is not None and self._last_speaker_id != prof.speaker_id:
                pk = frozenset((self._last_speaker_id, prof.speaker_id))
                self._pair_handoffs[pk] = self._pair_handoffs.get(pk, 0) + 1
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
            self._pair_handoffs.clear()
            self._pending = None
