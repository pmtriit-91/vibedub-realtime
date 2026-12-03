from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Optional


SourceLang = Literal["auto", "en", "zh", "ja", "ru"]
VoiceMode = Literal["auto_gender", "female_north", "female_south", "male_north", "male_south", "clone_actor"]
TTSEngineType = Literal["vieneu_turbo", "vieneu_nano", "voicestudio", "edge_tts"]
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


LATENCY_PRESETS: dict[str, dict] = {
    "ultra_fast": {
        "whisper_model": "mlx-community/whisper-base-mlx",
        "min_silence_ms": 220,
        "max_utterance_s": 4.2,
        "tts_nano_steps": 4,
    },
    "balanced": {
        "whisper_model": "mlx-community/whisper-small-mlx",
        "min_silence_ms": 280,
        "max_utterance_s": 4.8,
        "tts_nano_steps": 4,
    },
    "high_accuracy": {
        "whisper_model": "mlx-community/whisper-large-v3-turbo",
        "min_silence_ms": 340,
        "max_utterance_s": 5.2,
        "tts_nano_steps": 5,
    },
}


@dataclass
class DubConfig:
    # Language settings
    source_lang: SourceLang = "auto"
    target_lang: str = "vi"

    # Latency preset (v2)
    latency_preset: LatencyPreset = "balanced"

    # ASR settings (Apple Silicon MLX Whisper)
    whisper_model: str = "mlx-community/whisper-small-mlx"

    # Translator settings
    translator_engine: TranslatorEngineType = "cinema_fast"
    ollama_model: str = "qwen2.5:1.5b"
    pronoun_style: PronounStyle = "auto"

    # Multi-character speaker tracking & voice pinning (v2)
    speaker_tracking: bool = True
    speaker_match_threshold: float = 0.62
    max_speakers: int = 8

    # TTS settings
    tts_engine: TTSEngineType = "vieneu_nano"
    tts_nano_steps: int = 4
    voice_mode: VoiceMode = "auto_gender"
    voicestudio_url: str = "http://127.0.0.1:3900"
    voicestudio_clone_actor: bool = True

    # Expressiveness & Sync settings
    emotion_intensity: float = 1.0          # 0.0 (flat) -> 1.5 (dramatic cinema)
    speech_speed_base: float = 1.06         # brisk natural pace for Vietnamese movie dubbing
    auto_time_sync: bool = True             # dynamically adjust rate to keep up with actors
    dub_volume: float = 1.0                 # 0.0 -> 1.5
    auto_ducking: bool = True               # duck original movie volume while dub plays
    duck_level: float = 0.25                # original movie volume during Vietnamese dub (25%)

    # VAD tuning (v2 low-latency adaptive defaults)
    vad_threshold: float = 0.45             # Silero VAD speech probability threshold
    min_silence_ms: int = 280               # Snappy pause flush (~100ms faster than v1 without mid-clause chops)
    max_utterance_s: float = 4.8            # Split long monologues cleanly before delay builds up
    min_utterance_s: float = 0.40           # Ignore tiny blips while catching quick replies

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

    def update(self, patch: dict) -> "DubConfig":
        # If caller explicitly requests a latency_preset without overriding individual fields,
        # apply preset defaults first, then apply any explicit overrides in patch.
        preset = patch.get("latency_preset")
        if preset in LATENCY_PRESETS and preset != self.latency_preset:
            self.apply_latency_preset(preset)
        for k, v in patch.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self
