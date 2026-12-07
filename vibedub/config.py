from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Optional


CONFIG_SCHEMA_VERSION = 5

SourceLang = Literal["auto", "en", "zh", "ja", "ru"]
VoiceMode = Literal["auto_gender", "female_north", "female_south", "male_north", "male_south", "clone_actor"]
TTSEngineType = Literal["vieneu_turbo", "vieneu_turbo_d3", "vieneu_nano", "voicestudio", "edge_tts"]
TranslatorEngineType = Literal["cinema_fast", "ollama"]
PronounStyle = Literal[
    "auto",
    "casual_anh_em",
    "friends_minh_cau",
    "action_tao_may",
    "historical_ta_nguoi",
    "formal_toi_ban",
]
LatencyPreset = Literal["ultra_fast", "balanced", "high_accuracy"]


EMOTION_LABELS_VI = {
    "neutral": "Tự nhiên",
    "happy": "Vui vẻ",
    "excited": "Hào hứng",
    "angry": "Tức giận",
    "sad": "Buồn bã",
    "fearful": "Hoảng sợ",
    "whisper": "Thì thầm",
    "tender": "Dịu dàng",
    "sarcastic": "Mỉa mai",
}


# v3 Calibrated Presets:
# Never downgrade to `whisper-base` by default in `balanced` (base has poor JA/ZH accuracy),
# and never drop min_silence_ms below 250ms (which chops Japanese SOV sentences mid-clause).
LATENCY_PRESETS: dict[str, dict] = {
    "ultra_fast": {
        "whisper_model": "mlx-community/whisper-small-mlx",
        "min_silence_ms": 250,
        "max_utterance_s": 4.0,
        "tts_nano_steps": 3,
    },
    "balanced": {
        "whisper_model": "mlx-community/whisper-small-mlx",
        "min_silence_ms": 300,
        "max_utterance_s": 4.9,
        "tts_nano_steps": 4,
    },
    "high_accuracy": {
        "whisper_model": "mlx-community/whisper-large-v3-turbo",
        "min_silence_ms": 350,
        "max_utterance_s": 5.4,
        "tts_nano_steps": 5,
    },
}


@dataclass
class DubConfig:
    schema_version: int = CONFIG_SCHEMA_VERSION

    # Language settings
    source_lang: SourceLang = "auto"
    target_lang: str = "vi"

    # Latency preset (v3)
    latency_preset: LatencyPreset = "balanced"

    # ASR settings (Apple Silicon MLX Whisper)
    whisper_model: str = "mlx-community/whisper-small-mlx"

    # Translator settings
    translator_engine: TranslatorEngineType = "cinema_fast"
    ollama_model: str = "qwen2.5:1.5b"
    pronoun_style: PronounStyle = "auto"

    # v3 BGM-Immune Multi-Character Speaker Tracking & Voice Pinning
    speaker_tracking: bool = True
    speaker_match_threshold: float = 0.55   # Calibrated to 192-d OnnxSpeakerEncoder physics
    max_speakers: int = 6

    # TTS settings (v5.0 Pure 48kHz Studio Default: VieNeu-TTS v3 Turbo int8 ONNX)
    tts_engine: TTSEngineType = "vieneu_turbo"
    tts_turbo_temperature: float = 0.80
    tts_turbo_threads: int = 4
    tts_blaze_d3_opt_in: bool = False       # Opt-in Blaze AI v3-Turbo-d3 fp32 (521MB download only when user enables)
    tts_nano_steps: int = 4
    voice_mode: VoiceMode = "auto_gender"
    voicestudio_url: str = "http://127.0.0.1:3900"
    voicestudio_clone_actor: bool = True

    # Expressiveness & Sync settings
    emotion_intensity: float = 0.85         # Warm natural expression without pitch warble
    speech_speed_base: float = 1.00         # Natural studio pace; VOD closed-loop isochrony adapts per-slot cleanly
    auto_time_sync: bool = True
    dub_volume: float = 1.0
    auto_ducking: bool = True
    duck_level: float = 0.25

    # VAD tuning (Live defaults preserved; VOD uses dedicated 14s / 480ms profile)
    vad_threshold: float = 0.48
    min_silence_ms: int = 300
    max_utterance_s: float = 4.9
    min_utterance_s: float = 0.42
    vod_min_silence_ms: int = 480
    vod_max_utterance_s: float = 14.0
    vod_min_utterance_s: float = 0.45

    # Overlay HUD settings
    show_hud: bool = True
    show_original_sub: bool = True
    hud_font_size: int = 24
    hud_click_through: bool = True

    # Audio capture target
    capture_mode: Literal["system", "app"] = "system"
    target_app_pid: Optional[int] = None
    target_app_name: str = "Tất cả âm thanh máy (Web, VLC, IINA...)"

    def to_dict(self) -> dict:
        return asdict(self)

    def apply_latency_preset(self, preset: str) -> "DubConfig":
        if preset in LATENCY_PRESETS:
            self.latency_preset = preset  # type: ignore[assignment]
            for k, v in LATENCY_PRESETS[preset].items():
                if hasattr(self, k):
                    setattr(self, k, v)
        return self

    def migrate_from_disk(self, saved: dict) -> "DubConfig":
        """Load saved user preferences while migrating broken v1-v4 thresholds & engines cleanly."""
        old_ver = int(saved.get("schema_version") or 0)
        if old_ver < 3:
            # Drop stale v1/v2 tuning values that caused voice flipping, sentence chopping & poor JA ASR
            for stale_key in (
                "speaker_match_threshold",
                "max_speakers",
                "whisper_model",
                "min_silence_ms",
                "max_utterance_s",
                "vad_threshold",
                "latency_preset",
                "tts_nano_steps",
                "emotion_intensity",
                "speech_speed_base",
            ):
                saved.pop(stale_key, None)
        if old_ver < 4:
            if float(saved.get("max_utterance_s", 4.8)) <= 3.9:
                saved.pop("max_utterance_s", None)
        if old_ver < CONFIG_SCHEMA_VERSION:
            # v5.0 upgrades old default `vieneu_nano` -> 48kHz Studio `vieneu_turbo` and resets compounded 1.10x base speed
            if saved.get("tts_engine") == "vieneu_nano":
                saved["tts_engine"] = "vieneu_turbo"
            if abs(float(saved.get("speech_speed_base", 1.0)) - 1.10) < 0.015:
                saved["speech_speed_base"] = 1.00
        self.update(saved)
        self.schema_version = CONFIG_SCHEMA_VERSION
        return self

    def update(self, patch: dict) -> "DubConfig":
        if "latency_preset" in patch:
            self.apply_latency_preset(str(patch["latency_preset"]))
        for k, v in patch.items():
            if k == "latency_preset":
                continue
            if hasattr(self, k):
                setattr(self, k, v)
        return self
