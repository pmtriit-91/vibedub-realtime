from __future__ import annotations

import gc
import glob
import os
import re
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


@dataclass
class ASRResult:
    text: str
    language: str
    confidence: float
    latency_s: float
    is_hallucination: bool = False
    is_native_vi: bool = False


# Always-hallucination subtitle watermarks & silence loops across EN, ZH, JA, RU, VI
_HALLUCINATION_PATTERNS = [
    r"^\s*(thank you( very much)? for watching|thanks for watching|please subscribe|like and subscribe|subtitles? by|captions? by|amara\.org|music|applause|laughter|the end)\W*$",
    r"^\s*(ご視聴ありがとうございました|チャンネル登録お願いします|チャンネル登録よろしく|字幕|おやすみなさい|お疲れ様でした|最後までご視聴|ん+|あ+|えー+|はぁ+)\W*$",
    r"^\s*(谢谢观看|感谢收看|请订阅|字幕由|优优独播剧场|中文字幕|谢谢大家|请不吝点赞|字幕组|请点赞)\W*$",
    r"^\s*(спасибо за просмотр|подписывайтесь на канал|продолжение следует|субтитры создавал|субтитры сделал|редактор субтитров)\W*$",
    r"^\s*(cảm ơn các bạn đã xem|hãy đăng ký kênh|phụ đề bởi)\W*$",
    r"^\s*(the|a|an|um+|uh+|er+|erm+|hmm+)\s*[\.\,\…]?\s*$",
    r"^\s*[\.\,\!\?\-\_\~\s♪♫\[\]\(\)「」『』、。！？…]+$",
]
_HALLUCINATION_RES = [re.compile(p, re.IGNORECASE) for p in _HALLUCINATION_PATTERNS]

# Ambiguous short words ('bye', 'thank you', 'you') are only hallucinations when Whisper confidence is weak
_AMBIGUOUS_SHORT_RE = re.compile(r"^\s*(you|bye|thank you)\W*$", re.IGNORECASE)

# Foreign source languages eligible for translation & session auto-lock (target `vi` excluded to prevent VI->VI echo lock)
_SUPPORTED_LANGS = {"en", "zh", "ja", "ru", "ko", "fr", "de", "es"}
_SINITIC_LANGS = {"yue", "wuu", "nan"}
_CYRILLIC_SLAVIC_LANGS = {"uk", "be", "bg", "sr", "mk"}
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")


def _is_repetitive_loop(text: str) -> bool:
    t = text.strip()
    if len(t) < 6:
        return False
    compact = t.replace(" ", "").replace("、", "").replace(",", "")
    if len(set(compact)) <= 2 and len(compact) >= 7:
        return True
    words = t.lower().split()
    if len(words) >= 6:
        if len(set(words)) / len(words) < 0.28:
            return True
    return False


def _is_hallucination(text: str, no_speech_prob: float, compression_ratio: float, avg_logprob: float) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if no_speech_prob > 0.65 and len(cleaned) < 30:
        return True
    if avg_logprob < -1.15 and no_speech_prob > 0.35:
        return True
    if compression_ratio > 2.45:
        return True
    if _is_repetitive_loop(cleaned):
        return True
    for rx in _HALLUCINATION_RES:
        if rx.match(cleaned):
            return True
    if _AMBIGUOUS_SHORT_RE.match(cleaned) and (no_speech_prob > 0.22 or avg_logprob < -0.78):
        return True
    return False


def _trim_prompt_clean(prompt: Optional[str], max_chars: int = 64) -> Optional[str]:
    if not prompt:
        return None
    s = prompt.strip()
    if len(s) <= max_chars:
        return s
    tail = s[-max_chars:]
    space_idx = tail.find(" ")
    if 0 < space_idx < 20:
        tail = tail[space_idx + 1 :]
    return tail.strip() or None


class MLXWhisperASR:
    """
    v3 Ultra-Fast Apple Silicon MLX Whisper ASR:
    - Session Dominant-Language Auto-Lock across ALL clip lengths once >=3 confident turns agree,
      eliminating redundant `detect_language` forward passes on every sentence.
    - Instant Language-Switch Recovery: if `avg_logprob < -0.82` while auto-locked (e.g. user switches
      from an English video to a Japanese/Chinese/Russian video), immediately unlocks and re-decodes
      the exact same mel spectrogram with full auto-detection!
    """

    def __init__(self, model_repo: str = "mlx-community/whisper-small-mlx") -> None:
        self.model_repo = model_repo
        self._ready = False
        self._model = None
        self._loaded_repo: Optional[str] = None
        self._lang_history: deque[str] = deque(maxlen=6)
        self._lang_history_by_media: dict[str, deque[str]] = {}

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _history_for(self, media_key: Optional[str] = None) -> deque[str]:
        if not media_key:
            return self._lang_history
        hist = self._lang_history_by_media.get(media_key)
        if hist is None:
            hist = deque(maxlen=6)
            self._lang_history_by_media[media_key] = hist
            if len(self._lang_history_by_media) > 24:
                oldest = next(iter(self._lang_history_by_media))
                if oldest != media_key:
                    self._lang_history_by_media.pop(oldest, None)
        return hist

    def reset_language_lock(self, media_key: Optional[str] = None) -> None:
        if media_key:
            self._lang_history_by_media.pop(media_key, None)
        else:
            self._lang_history.clear()
            self._lang_history_by_media.clear()

    def _dominant_auto_lang(self, media_key: Optional[str] = None) -> Optional[str]:
        """Return dominant session language once >=3 confident turns agree (isolated per `media_key`)."""
        hist = self._history_for(media_key)
        if len(hist) < 3:
            return None
        counts = Counter(hist)
        top_lang, top_cnt = counts.most_common(1)[0]
        if top_cnt >= max(len(hist) - 1, 3):
            return top_lang
        return None

    def _ensure_model(self, model_repo: Optional[str] = None):
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        repo = model_repo or self.model_repo
        if self._model is None or self._loaded_repo != repo:
            if self._model is not None and self._loaded_repo != repo:
                self._model = None
                try:
                    ModelHolder.model = None
                    ModelHolder.model_path = None
                except Exception:
                    pass
                gc.collect()
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

            # Prefer local HuggingFace cache snapshot for fast 0ms-network offline startup
            load_target = repo
            if "/" in repo and not os.path.isdir(repo):
                folder = f"models--{repo.replace('/', '--')}"
                pat = str(Path.home() / ".cache" / "huggingface" / "hub" / folder / "snapshots" / "*")
                for cand in sorted(glob.glob(pat), reverse=True):
                    cp = Path(cand)
                    if (cp / "config.json").exists() and (
                        (cp / "weights.npz").exists() or (cp / "model.safetensors").exists()
                    ):
                        load_target = str(cp)
                        break

            self._model = ModelHolder.get_model(load_target, mx.float16)
            mx.eval(self._model.parameters())
            self._loaded_repo = repo
            self.model_repo = repo
        return self._model

    def warmup(self, model_repo: Optional[str] = None) -> float:
        import mlx.core as mx
        from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode

        t0 = time.time()
        model = self._ensure_model(model_repo)
        silent = np.zeros(16000, dtype=np.float32)
        mel = pad_or_trim(log_mel_spectrogram(silent, n_mels=model.dims.n_mels), 3000, axis=-2).astype(mx.float16)
        _ = decode(model, mel, DecodingOptions(temperature=0.0, fp16=True, without_timestamps=True))
        self._ready = True
        return time.time() - t0

    def transcribe(
        self,
        audio_16k: np.ndarray,
        source_lang: str = "auto",
        initial_prompt: Optional[str] = None,
        model_repo: Optional[str] = None,
        media_key: Optional[str] = None,
    ) -> ASRResult:
        import mlx.core as mx
        from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode

        model = self._ensure_model(model_repo)
        hist = self._history_for(media_key)

        if audio_16k.ndim > 1:
            audio_16k = np.mean(audio_16k, axis=-1)
        audio = audio_16k.astype(np.float32, copy=False)
        clip_dur_s = len(audio) / 16000.0

        peak = float(np.max(np.abs(audio)) + 1e-9)
        if 0.005 < peak < 0.18:
            gain = min(0.35 / peak, 6.0)
            audio = np.clip(audio * gain, -1.0, 1.0)

        auto_locked = False
        if source_lang and source_lang != "auto":
            lang_arg: Optional[str] = source_lang
        else:
            lang_arg = self._dominant_auto_lang(media_key)
            auto_locked = lang_arg is not None

        clean_prompt = _trim_prompt_clean(initial_prompt, 64)

        t0 = time.time()
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels)
        mel = pad_or_trim(mel, 3000, axis=-2).astype(mx.float16)

        opts = DecodingOptions(
            task="transcribe",
            language=lang_arg,
            temperature=0.0,
            fp16=True,
            without_timestamps=True,
            prompt=clean_prompt,
        )
        res = decode(model, mel, opts)

        # If auto-locked language yielded very poor logprob on real speech, check whether user switched video language
        # — INCLUDING switching from foreign audio to native Vietnamese (`F12`)!
        avg_logprob = float(getattr(res, "avg_logprob", -0.4))
        no_speech_prob = float(getattr(res, "no_speech_prob", 0.0))
        if auto_locked and avg_logprob < -0.82 and no_speech_prob < 0.55 and clip_dur_s >= 1.2:
            res_probe = decode(
                model,
                mel,
                DecodingOptions(
                    task="transcribe",
                    language=None,
                    temperature=0.0,
                    fp16=True,
                    without_timestamps=True,
                ),
            )
            probe_lang = (res_probe.language or "").lower()
            probe_logprob = float(getattr(res_probe, "avg_logprob", -2.0))
            if probe_lang == "vi" and probe_logprob > avg_logprob + 0.18 and probe_logprob > -0.62:
                hist.clear()
                latency = time.time() - t0
                conf_vi = float(np.clip(np.exp(probe_logprob), 0.0, 1.0))
                return ASRResult(
                    text="",
                    language="vi",
                    confidence=round(conf_vi, 2),
                    latency_s=round(latency, 3),
                    is_hallucination=True,
                    is_native_vi=True,
                )
            if (
                probe_lang in _SUPPORTED_LANGS
                and probe_lang != lang_arg
                and probe_logprob > avg_logprob + 0.20
            ):
                hist.clear()
                res = res_probe
                lang_arg = None
                avg_logprob = probe_logprob
                no_speech_prob = float(getattr(res, "no_speech_prob", 0.0))

        # Language-family-aware recovery when `language=None` returns a dialect or unsupported minor language:
        raw_lang = (res.language or lang_arg or "en").lower()
        if lang_arg is None and raw_lang not in _SUPPORTED_LANGS and no_speech_prob < 0.60:
            if raw_lang in _SINITIC_LANGS:
                raw_lang = "zh"
            elif raw_lang in _CYRILLIC_SLAVIC_LANGS:
                if "ru" in hist:
                    res = decode(
                        model,
                        mel,
                        DecodingOptions(
                            task="transcribe",
                            language="ru",
                            temperature=0.0,
                            fp16=True,
                            without_timestamps=True,
                            prompt=clean_prompt,
                        ),
                    )
                    avg_logprob = float(getattr(res, "avg_logprob", -0.4))
                    no_speech_prob = float(getattr(res, "no_speech_prob", 0.0))
                raw_lang = "ru" if _CYRILLIC_RE.search(res.text or "") or "ru" in hist else "en"
            elif raw_lang == "vi":
                # Genuine Vietnamese video/song -> mark `is_native_vi=True` so VibeDub never double-dubs VI!
                if (not hist and avg_logprob >= -0.62) or (avg_logprob >= -0.42 and clip_dur_s >= 1.5):
                    hist.clear()
                    latency = time.time() - t0
                    conf_vi = float(np.clip(np.exp(avg_logprob), 0.0, 1.0))
                    return ASRResult(
                        text="",
                        language="vi",
                        confidence=round(conf_vi, 2),
                        latency_s=round(latency, 3),
                        is_hallucination=True,
                        is_native_vi=True,
                    )
                if hist or avg_logprob < -0.52:
                    recover_lang = self._dominant_auto_lang(media_key) or (hist[-1] if hist else "en")
                    res = decode(
                        model,
                        mel,
                        DecodingOptions(
                            task="transcribe",
                            language=recover_lang,
                            temperature=0.0,
                            fp16=True,
                            without_timestamps=True,
                            prompt=clean_prompt,
                        ),
                    )
                    raw_lang = recover_lang
                    avg_logprob = float(getattr(res, "avg_logprob", -0.4))
                    no_speech_prob = float(getattr(res, "no_speech_prob", 0.0))
                else:
                    latency = time.time() - t0
                    conf_vi = float(np.clip(np.exp(avg_logprob), 0.0, 1.0))
                    return ASRResult(
                        text="",
                        language="vi",
                        confidence=round(conf_vi, 2),
                        latency_s=round(latency, 3),
                        is_hallucination=True,
                        is_native_vi=True,
                    )
            else:
                recover_lang = self._dominant_auto_lang(media_key) or (hist[-1] if hist else "en")
                res = decode(
                    model,
                    mel,
                    DecodingOptions(
                        task="transcribe",
                        language=recover_lang,
                        temperature=0.0,
                        fp16=True,
                        without_timestamps=True,
                        prompt=clean_prompt,
                    ),
                )
                raw_lang = recover_lang
                avg_logprob = float(getattr(res, "avg_logprob", -0.4))
                no_speech_prob = float(getattr(res, "no_speech_prob", 0.0))

        latency = time.time() - t0

        text = (res.text or "").strip()
        lang = raw_lang if raw_lang in _SUPPORTED_LANGS else "en"

        comp_ratio = float(getattr(res, "compression_ratio", 1.0))
        hallucinated = _is_hallucination(text, no_speech_prob, comp_ratio, avg_logprob)
        confidence = float(np.clip(np.exp(avg_logprob), 0.0, 1.0))

        if not hallucinated and source_lang == "auto" and clip_dur_s >= 1.1 and confidence >= 0.52:
            hist.append(lang)

        return ASRResult(
            text="" if hallucinated else text,
            language=lang,
            confidence=round(confidence, 2),
            latency_s=round(latency, 3),
            is_hallucination=hallucinated,
        )
