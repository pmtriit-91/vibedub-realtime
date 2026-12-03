from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal, Optional


SourceLang = Literal["auto", "en", "zh", "ja", "ru"]
VoiceMode = Literal["auto_gender", "female_north", "female_south", "male_north", "male_south", "clone_actor"]
TTSEngineType = Literal["vieneu_turbo", "vieneu_nano", "voicestudio", "edge_tts"]
TranslatorEngineType = Literal["cinema_fast", "ollama"]
PronounStyle = Literal["auto", "casual_anh_em", "action_tao_may", "historical_ta_nguoi", "formal_toi_ban"]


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


@dataclass
class DubConfig:
    # Language settings
    source_lang: SourceLang = "auto"
    target_lang: str = "vi"

    # ASR settings (Apple Silicon MLX Whisper)
    whisper_model: str = "mlx-community/whisper-small-mlx"

    # Translator settings
    translator_engine: TranslatorEngineType = "cinema_fast"
    ollama_model: str = "gemma3:4b"
    pronoun_style: PronounStyle = "auto"

    # TTS settings
    tts_engine: TTSEngineType = "vieneu_nano"
    voice_mode: VoiceMode = "auto_gender"
    voicestudio_url: str = "http://127.0.0.1:3900"
    voicestudio_clone_actor: bool = True

    # Expressiveness & Sync settings
    emotion_intensity: float = 1.0          # 0.0 (flat) -> 1.5 (dramatic cinema)
    speech_speed_base: float = 1.05         # slightly brisk for Vietnamese movie dubbing
    auto_time_sync: bool = True             # dynamically adjust rate to keep up with actors
    dub_volume: float = 1.0                 # 0.0 -> 1.5
    auto_ducking: bool = True               # duck original movie volume while dub plays
    duck_level: float = 0.25                # original movie volume during Vietnamese dub (25%)

    # VAD tuning
    vad_threshold: float = 0.45             # Silero VAD speech probability threshold
    min_silence_ms: int = 380               # Pause duration to flush utterance (snappy!)
    max_utterance_s: float = 5.5            # Max continuous speech before smart low-energy split
    min_utterance_s: float = 0.45           # Ignore tiny blips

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

    def update(self, patch: dict) -> "DubConfig":
        for k, v in patch.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self
