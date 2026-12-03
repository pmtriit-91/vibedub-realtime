from __future__ import annotations

import asyncio
import io
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

import httpx
import numpy as np
import soundfile as sf

from .audio_analysis import AcousticProfile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    sample_rate: int
    duration_s: float
    voice_used: str
    engine_used: str
    latency_s: float


# Curated expressive voices in VieNeu-TTS v3 Nano (Realtime Flow-Matching, RTF ~0.65)
VIENEU_NANO_VOICE_MAP = {
    "female_north": "Trúc Ly",       # Nữ · Bắc · Phong cách tự nhiên
    "female_story": "Mỹ Duyên",      # Nữ · Bắc · Phong cách đọc truyện (truyền cảm)
    "female_south": "Ái Hân",        # Nữ · Nam
    "male_north": "Anh Khôi",        # Nam · Bắc · Phong cách kể chuyện (rất tự nhiên)
    "male_south": "Adam",            # Nam · Nam · Giọng đọc tự nhiên (trầm ấm)
    "male_story": "Đức Trí",         # Nam · Bắc · Phong cách đọc truyện
}

# Curated most natural & expressive voices in VieNeu-TTS v3 Turbo (48kHz Studio)
VIENEU_VOICE_MAP = {
    "female_north": "Trúc Ly",       # Nữ · Bắc · Phong cách tự nhiên (rất truyền cảm)
    "female_south": "Thục Đoan",     # Nữ · Nam · Phong cách kể chuyện (ngọt, tình cảm)
    "male_north": "Hải Đăng",        # Nam · Bắc · Phong cách tự nhiên (ấm, rõ)
    "male_south": "Thái Sơn",        # Nam · Nam · Phong cách kể chuyện (trầm ấm)
    "female_story": "Ngọc Huyền",    # Nữ · Bắc · Giọng đọc tự nhiên
    "male_story": "Thiện Minh",      # Nam · Bắc · Phong cách kể chuyện
    "female_central": "Ngọc Trân",   # Nữ · Trung · Phong cách tự nhiên
    "male_central": "Quang Sơn",     # Nam · Trung · Phong cách tự nhiên
}

# Subtle, natural cinema emotion prosody curves (never over-processed/robotic)
# (tempo_mult, semitone_shift_female, semitone_shift_male, gain_db, eq_filter)
EMOTION_PROSODY: dict[str, tuple[float, float, float, float, str]] = {
    "neutral":   (1.00,  0.0,  0.0,  0.0, "highpass=f=75,equalizer=f=240:t=q:w=1.2:g=1.2,equalizer=f=3200:t=q:w=1.4:g=1.5"),
    "happy":     (1.06, +0.7, +0.6, +1.2, "highpass=f=85,equalizer=f=3800:t=q:w=1.3:g=2.5"),
    "excited":   (1.09, +0.9, +0.7, +2.0, "highpass=f=90,equalizer=f=3500:t=q:w=1.2:g=3.0"),
    "angry":     (1.07, +0.5, -0.6, +2.8, "highpass=f=95,equalizer=f=180:t=q:w=1.0:g=2.2,equalizer=f=2800:t=q:w=1.2:g=3.2"),
    "sad":       (0.92, -0.7, -0.8, -1.8, "highpass=f=70,lowpass=f=6500,equalizer=f=280:t=q:w=1.2:g=2.0"),
    "fearful":   (1.10, +0.9, +0.7, -0.5, "highpass=f=110,equalizer=f=4000:t=q:w=1.4:g=2.2"),
    "whisper":   (0.93, -0.4, -0.5, -3.5, "highpass=f=130,lowpass=f=5200,equalizer=f=4200:t=q:w=1.2:g=2.5"),
    "tender":    (0.93, -0.3, -0.4, -1.0, "highpass=f=70,lowpass=f=8500,equalizer=f=250:t=q:w=1.2:g=2.4"),
    "sarcastic": (0.96, +0.4, +0.3, +0.5, "highpass=f=85,equalizer=f=3000:t=q:w=1.3:g=2.0"),
}


def _apply_cinema_prosody_ffmpeg(
    audio: np.ndarray,
    sr: int,
    emotion: str,
    gender: str,
    intensity: float,
    target_speed: float,
    volume_scale: float,
) -> tuple[bytes, int, float]:
    """
    Shape raw TTS audio with cinema-grade emotional prosody, natural pitch/tempo,
    warm vocal EQ, soft limiter, and fade-in/out. Returns WAV bytes (48kHz mono PCM16).
    """
    audio = audio.astype(np.float32, copy=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)

    # Trim leading/trailing dead silence for snappy movie sync
    abs_a = np.abs(audio)
    nz = np.where(abs_a > 0.008)[0]
    if len(nz) > 0:
        pad = int(sr * 0.03)
        start = max(int(nz[0]) - pad, 0)
        end = min(int(nz[-1]) + pad, len(audio))
        audio = audio[start:end]

    if len(audio) < 100:
        buf = io.BytesIO()
        sf.write(buf, np.zeros(int(sr * 0.1), dtype=np.float32), sr, format="WAV", subtype="PCM_16")
        return buf.getvalue(), sr, 0.1

    emo_tempo, st_f, st_m, gain_db, eq_str = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["neutral"])
    intensity = float(np.clip(intensity, 0.0, 1.5))

    semitones = (st_m if gender == "male" else st_f) * intensity
    tempo = 1.0 + (emo_tempo - 1.0) * intensity
    final_tempo = float(np.clip(tempo * target_speed, 0.80, 1.45))
    final_gain_db = float(np.clip(gain_db * intensity + 20.0 * np.log10(max(volume_scale, 0.1)), -12.0, 9.0))

    # Build clean FFmpeg filter chain (pitch shift via asetrate+aresample+atempo -> zero robot artifacts!)
    filters: list[str] = []
    if abs(semitones) >= 0.15:
        pitch_ratio = 2.0 ** (semitones / 12.0)
        new_rate = int(round(sr * pitch_ratio))
        atempo_comp = float(np.clip(final_tempo / pitch_ratio, 0.5, 2.0))
        filters.append(f"asetrate={new_rate},aresample={sr},atempo={atempo_comp:.4f}")
    elif abs(final_tempo - 1.0) >= 0.02:
        filters.append(f"atempo={final_tempo:.4f}")

    if intensity > 0.05 and eq_str:
        filters.append(eq_str)

    if abs(final_gain_db) >= 0.2:
        filters.append(f"volume={final_gain_db:.2f}dB")

    # Gentle soft limiter so loud emotions never clip
    filters.append("alimiter=limit=0.92:attack=5:release=50")

    in_buf = io.BytesIO()
    sf.write(in_buf, audio, sr, format="WAV", subtype="PCM_16")
    raw_wav = in_buf.getvalue()

    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "wav", "-i", "pipe:0",
                "-af", ",".join(filters),
                "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
                "-f", "wav", "pipe:1",
            ],
            input=raw_wav,
            capture_output=True,
            timeout=6.0,
            check=True,
        )
        out_wav = proc.stdout
        # Parse duration from processed WAV
        with sf.SoundFile(io.BytesIO(out_wav)) as f:
            dur = len(f) / float(f.samplerate)
            out_sr = f.samplerate
        return out_wav, out_sr, dur
    except Exception:
        # Clean numpy fallback if ffmpeg fails
        peak = float(np.max(np.abs(audio)) + 1e-9)
        norm = np.clip(audio * (0.85 / peak) * volume_scale, -0.98, 0.98)
        out_buf = io.BytesIO()
        sf.write(out_buf, norm, sr, format="WAV", subtype="PCM_16")
        return out_buf.getvalue(), sr, len(norm) / float(sr)


class ExpressiveVietnameseTTS:
    """
    Unified 100% FREE Expressive Vietnamese TTS Engine:
    - vieneu_turbo: VieNeu-TTS v3 Turbo (ONNX int8, 48kHz studio quality, ~0.6 RTF, 25 natural voices + [cười]/[thở dài] + zero-shot cloning!)
    - vieneu_nano:  VieNeu-TTS v3 Nano (ONNX 24kHz ultra-light fallback)
    - voicestudio:  Connector to local debpalash/VoiceStudio (:3900 OmniVoice / CosyVoice / IndexTTS)
    - edge_tts:     Microsoft Neural Vietnamese voices with dynamic prosody (auto-falls back to VieNeu on 1006 drops)
    """

    def __init__(self) -> None:
        self._vieneu_turbo = None
        self._vieneu_nano = None
        self._preset_voices: list[tuple[str, str]] = []
        self._ready = False
        self._voicestudio_client = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=1.5),
            proxy=None,
            trust_env=False,
        )
        self._lock = asyncio.Lock()

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def close(self) -> None:
        await self._voicestudio_client.aclose()
        if self._vieneu_turbo is not None:
            try:
                self._vieneu_turbo.close()
            except Exception:
                pass
        if self._vieneu_nano is not None:
            try:
                self._vieneu_nano.close()
            except Exception:
                pass

    def warmup(self, engine: str = "vieneu_nano") -> float:
        if engine == "vieneu_turbo":
            return self.warmup_vieneu_turbo()
        return self.warmup_vieneu_nano()

    def warmup_vieneu_nano(self) -> float:
        from vieneu import Vieneu

        t0 = time.time()
        if self._vieneu_nano is None:
            self._vieneu_nano = Vieneu(mode="v3nano")
            self._preset_voices = self._vieneu_nano.list_preset_voices()
            _ = self._vieneu_nano.infer("Xin chào.", voice="Anh Khôi", steps=5, apply_watermark=False)
        self._ready = True
        return time.time() - t0

    def warmup_vieneu_turbo(self) -> float:
        from vieneu import Vieneu

        t0 = time.time()
        if self._vieneu_turbo is None:
            self._vieneu_turbo = Vieneu(mode="v3turbo", precision="int8", backend="onnx", threads=0)
            self._preset_voices = self._vieneu_turbo.list_preset_voices()
            _ = self._vieneu_turbo.infer("Xin chào.", voice="Hải Đăng", apply_watermark=False)
        self._ready = True
        return time.time() - t0

    def _ensure_vieneu_nano(self) -> None:
        if self._vieneu_nano is None:
            self.warmup_vieneu_nano()

    def list_voices(self) -> list[dict]:
        return [{"label": lbl, "id": vid} for lbl, vid in self._preset_voices]

    async def check_voicestudio(self, base_url: str = "http://127.0.0.1:3900") -> dict:
        try:
            r = await self._voicestudio_client.get(f"{base_url.rstrip('/')}/.well-known/voicestudio-speech", timeout=1.2)
            if r.status_code == 200:
                return {"connected": True, "url": base_url, "info": r.json()}
        except Exception:
            pass
        try:
            r = await self._voicestudio_client.get(f"{base_url.rstrip('/')}/engines/tts", timeout=1.2)
            if r.status_code == 200:
                return {"connected": True, "url": base_url, "engines": r.json()}
        except Exception:
            pass
        return {"connected": False, "url": base_url}

    def _select_vieneu_voice(self, voice_mode: str, gender: str, emotion: str) -> str:
        # Direct voice name override (if user picked any of the 25 VieNeu voices!)
        valid_ids = {vid for _, vid in self._preset_voices}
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

        # auto_gender (default): match actor's voice gender & emotional character!
        if gender == "male":
            if emotion in ("sad", "tender", "whisper"):
                return VIENEU_VOICE_MAP["male_south"]   # Thái Sơn — trầm ấm, kể chuyện tình cảm
            return VIENEU_VOICE_MAP["male_north"]       # Hải Đăng — tự nhiên, rõ nét
        else:
            if emotion in ("sad", "tender", "whisper"):
                return VIENEU_VOICE_MAP["female_south"] # Thục Đoan — dịu dàng, sâu lắng
            return VIENEU_VOICE_MAP["female_north"]     # Trúc Ly — tự nhiên, sống động

    def _select_vieneu_nano_voice(self, voice_mode: str, gender: str, emotion: str) -> str:
        nano_ids = {vid for _, vid in (self._vieneu_nano.list_preset_voices() if self._vieneu_nano else [])}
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
        if gender == "male":
            if emotion in ("sad", "tender", "whisper"):
                return VIENEU_NANO_VOICE_MAP["male_south"]  # Adam — trầm ấm, tự nhiên
            return VIENEU_NANO_VOICE_MAP["male_north"]      # Anh Khôi — kể chuyện truyền cảm
        else:
            if emotion in ("sad", "tender", "whisper"):
                return VIENEU_NANO_VOICE_MAP["female_story"] # Mỹ Duyên — đọc truyện dịu dàng
            return VIENEU_NANO_VOICE_MAP["female_north"]     # Trúc Ly — tự nhiên, rõ cảm xúc

    def _synthesize_vieneu_sync(
        self,
        text: str,
        voice_mode: str,
        gender: str,
        emotion: str,
        inline_cue: str,
        ref_audio_16k: Optional[np.ndarray],
        use_nano: bool = False,
        target_speed: float = 1.0,
    ) -> tuple[np.ndarray, int, str]:
        if use_nano:
            self._ensure_vieneu_nano()
            tts = self._vieneu_nano
            sr = int(getattr(tts, "sample_rate", 24000))
            # Native neural speed modulation inside flow model (cleaner than post-stretch!)
            emo_spd = {"angry": 1.06, "excited": 1.08, "fearful": 1.09, "sad": 0.92, "tender": 0.93, "whisper": 0.94}.get(emotion, 1.0)
            neural_speed = float(np.clip(target_speed * emo_spd, 0.85, 1.32))

            if voice_mode == "clone_actor" and ref_audio_16k is not None and len(ref_audio_16k) >= 16000 * 2:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_path = tf.name
                try:
                    sf.write(tmp_path, ref_audio_16k[: 16000 * 5], 16000, subtype="PCM_16")
                    wav = tts.infer(text, ref_audio=tmp_path, steps=5, speed=neural_speed, apply_watermark=False)
                    return np.asarray(wav, dtype=np.float32), sr, "Clone giọng diễn viên"
                except Exception:
                    pass
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

            voice_name = self._select_vieneu_nano_voice(voice_mode, gender, emotion)
            wav = tts.infer(text, voice=voice_name, steps=5, speed=neural_speed, apply_watermark=False)
            return np.asarray(wav, dtype=np.float32), sr, voice_name

        if self._vieneu_turbo is None:
            self.warmup_vieneu_turbo()
        tts = self._vieneu_turbo
        sr = int(getattr(tts, "sample_rate", 48000))

        # Inject native VieNeu inline non-verbal emotion cue ([cười] / [thở dài])
        spoken_text = f"{inline_cue} {text}".strip() if inline_cue else text

        # Zero-shot actor voice cloning if explicitly chosen and clean >=2.0s reference audio exists
        if voice_mode == "clone_actor" and ref_audio_16k is not None and len(ref_audio_16k) >= 16000 * 2:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            try:
                sf.write(tmp_path, ref_audio_16k[: 16000 * 5], 16000, subtype="PCM_16")
                wav = tts.infer(spoken_text, ref_audio=tmp_path, temperature=0.78)
                return np.asarray(wav, dtype=np.float32), sr, "Clone giọng diễn viên"
            except Exception:
                pass
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        voice_name = self._select_vieneu_voice(voice_mode, gender, emotion)
        # Slightly higher temperature for expressive emotions (angry/excited/happy) for richer inflection
        temp = 0.85 if emotion in ("angry", "excited", "happy", "sarcastic") else 0.72
        wav = tts.infer(spoken_text, voice=voice_name, temperature=temp, apply_watermark=False)
        return np.asarray(wav, dtype=np.float32), sr, voice_name

    async def _synthesize_voicestudio(
        self,
        text: str,
        base_url: str,
        emotion: str,
        inline_cue: str,
        ref_audio_16k: Optional[np.ndarray],
        clone_actor: bool,
    ) -> tuple[np.ndarray, int, str]:
        """Connect to local debpalash/VoiceStudio (:3900) OmniVoice/CosyVoice API."""
        tag_text = text
        if inline_cue == "[cười]":
            tag_text = f"[laughter] {tag_text}"
        elif inline_cue == "[thở dài]":
            tag_text = f"[sigh] {tag_text}"
        if emotion == "angry" or emotion == "excited":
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
    ) -> tuple[np.ndarray, int, str]:
        import edge_tts

        is_male = (voice_mode in ("male_north", "male_south")) or (
            voice_mode in ("auto_gender", "clone_actor") and gender == "male"
        )
        voice = "vi-VN-NamMinhNeural" if is_male else "vi-VN-HoaiMyNeural"
        emo_map = {
            "angry":     ("+12%", "+5Hz" if not is_male else "-4Hz", "+18%"),
            "excited":   ("+10%", "+8Hz", "+12%"),
            "happy":     ("+8%",  "+7Hz", "+10%"),
            "sad":       ("-10%", "-6Hz", "-10%"),
            "fearful":   ("+12%", "+9Hz", "+0%"),
            "whisper":   ("-8%",  "-5Hz", "-22%"),
            "tender":    ("-8%",  "-3Hz", "-6%"),
            "sarcastic": ("-4%",  "+4Hz", "+4%"),
            "neutral":   ("+4%",  "+0Hz", "+0%"),
        }
        rate, pitch, vol = emo_map.get(emotion, emo_map["neutral"])
        comm = edge_tts.Communicate(text, voice=voice, rate=rate, pitch=pitch, volume=vol)
        mp3_chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3_chunks.append(chunk["data"])
        if not mp3_chunks:
            raise RuntimeError("Edge-TTS returned empty audio")
        mp3_bytes = b"".join(mp3_chunks)
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ar", "48000", "-ac", "1", "-f", "wav", "pipe:1"],
            input=mp3_bytes,
            capture_output=True,
            check=True,
            timeout=6.0,
        )
        audio, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32")
        return np.asarray(audio, dtype=np.float32), int(sr), voice

    async def synthesize(
        self,
        vi_text: str,
        emotion: str = "neutral",
        inline_cue: str = "",
        acoustic: Optional[AcousticProfile] = None,
        engine: str = "vieneu_turbo",
        voice_mode: str = "auto_gender",
        emotion_intensity: float = 1.0,
        target_speed: float = 1.05,
        volume_scale: float = 1.0,
        voicestudio_url: str = "http://127.0.0.1:3900",
        voicestudio_clone_actor: bool = True,
        ref_audio_16k: Optional[np.ndarray] = None,
    ) -> SynthesisResult:
        t0 = time.time()
        gender = acoustic.gender if acoustic else "female"
        used_engine = engine

        # Try selected engine with guaranteed local VieNeu-TTS v3 Turbo fallback!
        try:
            if engine == "voicestudio":
                raw_audio, sr, voice_used = await self._synthesize_voicestudio(
                    vi_text, voicestudio_url, emotion, inline_cue, ref_audio_16k, voicestudio_clone_actor
                )
            elif engine == "edge_tts":
                raw_audio, sr, voice_used = await self._synthesize_edge_tts(
                    vi_text, voice_mode, gender, emotion
                )
            elif engine == "vieneu_nano":
                async with self._lock:
                    raw_audio, sr, voice_used = await asyncio.to_thread(
                        self._synthesize_vieneu_sync,
                        vi_text, voice_mode, gender, emotion, inline_cue, ref_audio_16k, True, target_speed,
                    )
            else:
                async with self._lock:
                    raw_audio, sr, voice_used = await asyncio.to_thread(
                        self._synthesize_vieneu_sync,
                        vi_text, voice_mode, gender, emotion, inline_cue, ref_audio_16k, False, target_speed,
                    )
        except Exception:
            used_engine = "vieneu_nano (fallback)"
            async with self._lock:
                raw_audio, sr, voice_used = await asyncio.to_thread(
                    self._synthesize_vieneu_sync,
                    vi_text, voice_mode, gender, emotion, inline_cue, ref_audio_16k, True, target_speed,
                )

        # For vieneu_nano, tempo was already applied natively by the neural flow model -> keep ffmpeg tempo=1.0
        post_speed = 1.0 if used_engine.startswith("vieneu_nano") else target_speed
        wav_bytes, out_sr, dur = await asyncio.to_thread(
            _apply_cinema_prosody_ffmpeg,
            raw_audio,
            sr,
            emotion,
            gender,
            emotion_intensity,
            post_speed,
            volume_scale,
        )

        return SynthesisResult(
            wav_bytes=wav_bytes,
            sample_rate=out_sr,
            duration_s=round(dur, 2),
            voice_used=voice_used,
            engine_used=used_engine,
            latency_s=round(time.time() - t0, 3),
        )
