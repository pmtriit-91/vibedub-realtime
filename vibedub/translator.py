from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import httpx

from .audio_analysis import AcousticProfile


@dataclass
class TranslationResult:
    source_text: str
    source_lang: str
    vi_text: str
    emotion: str              # neutral | happy | excited | angry | sad | fearful | whisper | tender | sarcastic
    inline_cue: str           # "" | "[cười]" | "[thở dài]"
    latency_s: float
    engine_used: str


# Multilingual lexical emotion cues (EN / ZH / JA / RU / VI)
_EMOTION_LEXICON: dict[str, list[str]] = {
    "angry": [
        "damn", "hell", "shut up", "bastard", "idiot", "kill", "dare you", "get out", "fuck", "shit", "stop it",
        "混蛋", "闭嘴", "滚", "去死", "疯了", "可恶", "王八蛋", "该死",
        "ふざけるな", "黙れ", "バカ", "馬鹿", "くそ", "出て行け", "殺す", "やめろ", "てめえ",
        "чёрт", "заткнись", "идиот", "убирайся", "сволочь", "блин", "проклятье", "пошёл",
        "chết tiệt", "im đi", "cút", "khốn nạn", "đồ điên", "đừng hòng", "biến đi", "đùa giỡn",
    ],
    "fearful": [
        "help", "run!", "watch out", "careful", "oh no", "please don't", "monster", "scared", "afraid", "gun",
        "救命", "快跑", "小心", "别过来", "不要", "害怕", "糟了",
        "助けて", "逃げて", "危ない", "やめて", "怖い", "嘘だろ",
        "помогите", "бежим", "осторожно", "боюсь", "не надо", "страшно",
        "cứu", "chạy mau", "chạy đi", "cẩn thận", "đừng lại gần", "sợ quá", "nguy hiểm",
    ],
    "whisper": [
        "shh", "quiet", "hush", "listen", "don't make a sound", "someone's", "secret",
        "嘘", "小声", "别出声", "有人", "安静",
        "静かに", "シーッ", "誰か", "聞こえる",
        "тихо", "тсс", "слышишь", "кто-то идет", "не шуми",
        "suỵt", "im lặng", "nhỏ tiếng", "có ai đó", "đừng gây tiếng động",
    ],
    "sad": [
        "sorry", "forgive me", "miss you", "cry", "goodbye", "died", "dead", "never see", "alone", "lost",
        "对不起", "原谅", "想你", "再见", "死了", "难过", "哭", "孤独",
        "ごめん", "さようなら", "寂しい", "悲しい", "死んだ", "会いたい", "泣かないで",
        "прости", "извини", "прощай", "скучаю", "грустно", "умер", "один",
        "xin lỗi", "tạm biệt", "nhớ em", "nhớ anh", "buồn", "tha thứ", "mất rồi", "chết rồi",
    ],
    "tender": [
        "love you", "don't be afraid", "i'm here", "trust me", "sweetheart", "darling", "promise", "always",
        "爱你", "别怕", "有我在", "相信我", "宝贝", "放心", "我会保护你",
        "愛してる", "好き", "大丈夫", "そばにいる", "信じて", "待っていた",
        "люблю", "не бойся", "я рядом", "верь мне", "родная", "милый",
        "yêu em", "yêu anh", "đừng sợ", "có anh ở đây", "có em ở đây", "tin anh", "tin em", "đừng lo",
    ],
    "happy": [
        "haha", "hehe", "wonderful", "awesome", "great!", "amazing", "we did it", "congratulations", "yay",
        "哈哈", "太好了", "真棒", "成功了", "恭喜", "开心",
        "やった", "すごい", "嬉しい", "ありがとう", "最高", "ハハ",
        "ура", "отлично", "прекрасно", "ха-ха", "получилось", "поздравляю",
        "tuyệt vời", "thành công rồi", "chúc mừng", "vui quá", "giỏi quá", "haha",
    ],
    "excited": [
        "let's go", "hurry", "now!", "come on!", "no way!", "unbelievable", "look!", "finally",
        "快点", "冲啊", "太不可思议", "快看", "终于",
        "行くぞ", "急げ", "信じられない", "見て", "ついに",
        "погнали", "быстрее", "невероятно", "смотри", "давай",
        "đi thôi", "nhanh lên", "không thể tin nổi", "nhìn kìa", "cuối cùng cũng",
    ],
    "sarcastic": [
        "oh really", "yeah right", "sure thing", "brilliant idea", "whatever", "as if", "genius",
        "切", "呵", "真聪明", "算了吧", "得了吧",
        "へえ", "なるほどね", "どうせ", "ふーん",
        "ну конечно", "да ладно", "гениально", "как же",
        "ồ thật sao", "cứ cho là vậy", "thiên tài quá", "chắc chắn rồi", "kệ đi",
    ],
}

# Detect non-Vietnamese CJK/Cyrillic leakage from local LLM hallucinations
_FOREIGN_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff]")


def _detect_emotion_and_cue(
    source_text: str,
    vi_text: str,
    acoustic: Optional[AcousticProfile],
    llm_emotion: Optional[str] = None,
) -> tuple[str, str]:
    """Fuse textual emotion signals + acoustic prosody + optional LLM emotion tag."""
    combined = f"{source_text} {vi_text}".lower()
    scores: dict[str, float] = {k: 0.0 for k in _EMOTION_LEXICON}

    for emo, keywords in _EMOTION_LEXICON.items():
        for kw in keywords:
            if kw in combined:
                scores[emo] += 2.0

    # Punctuation cues
    excl = source_text.count("!") + source_text.count("！") + vi_text.count("!")
    quest = source_text.count("?") + source_text.count("？") + vi_text.count("?")
    ellip = ("..." in source_text) or ("…" in source_text) or ("..." in vi_text)

    if excl >= 2:
        scores["angry"] += 1.2
        scores["excited"] += 1.2
    elif excl == 1:
        scores["excited"] += 0.6
        scores["angry"] += 0.5
    if ellip:
        scores["sad"] += 0.7
        scores["whisper"] += 0.6
        scores["tender"] += 0.4
    if quest >= 1 and excl >= 1:
        scores["angry"] += 1.0
        scores["fearful"] += 0.7

    # Fuse acoustic prosody from the actual actor's audio!
    if acoustic is not None:
        if acoustic.acoustic_emotion in scores:
            scores[acoustic.acoustic_emotion] += 1.8
        if acoustic.rms_db > -15.0:
            scores["angry"] += 1.0
            scores["excited"] += 0.9
        elif acoustic.rms_db < -31.0:
            scores["whisper"] += 1.6
            scores["tender"] += 0.7
            scores["sad"] += 0.5
        if acoustic.speech_rate_wps > 4.6:
            scores["excited"] += 0.7
            scores["fearful"] += 0.6

    if llm_emotion and llm_emotion in scores:
        scores[llm_emotion] += 2.2

    best_emo = max(scores, key=lambda k: scores[k])
    if scores[best_emo] < 1.0:
        best_emo = "neutral"

    # Inline non-verbal cue for VieNeu-TTS v3 Turbo ([cười] / [thở dài])
    inline_cue = ""
    if any(w in combined for w in ("haha", "hehe", "哈哈", "ハハ", "ха-ха", "hahaha")):
        inline_cue = "[cười]"
    elif best_emo == "sad" and ellip and (acoustic is None or acoustic.rms_db < -24.0):
        inline_cue = "[thở dài]"

    return best_emo, inline_cue


def _naturalize_vietnamese_dialogue(vi_text: str, pronoun_style: str = "auto") -> str:
    """Polish raw translation into concise, natural spoken Vietnamese film dialogue."""
    t = vi_text.strip()
    # Clean stray quotation marks / double spaces
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r'^["“”\'「」『』]+|["“”\'「」『』]+$', "", t).strip()

    # Common stiff literal phrases -> natural spoken Vietnamese dubbing
    replacements = [
        (r"\bĐiều đó có nghĩa là gì\b", "Nghĩa là sao"),
        (r"\bBạn có nghe thấy điều đó không\b", "Có nghe thấy gì không"),
        (r"\bBạn có chắc chắn không\b", "Có chắc không đấy"),
        (r"\bTôi không thể tin được điều này\b", "Không thể tin nổi"),
        (r"\bHãy nhanh lên\b", "Nhanh lên"),
        (r"\bHãy dừng lại ngay lập tức\b", "Dừng lại ngay"),
        (r"\bHãy ra khỏi đây ngay\b", "Ra khỏi đây ngay"),
        (r"\bĐừng lo lắng về điều đó\b", "Đừng lo chuyện đó"),
        (r"\bChuyện gì đang xảy ra vậy\b", "Chuyện gì đang xảy ra thế"),
        (r"\bÔi Chúa ơi\b", "Trời ơi"),
    ]
    for pat, rep in replacements:
        t = re.sub(pat, rep, t, flags=re.IGNORECASE)

    # Optional cinema pronoun style adaptation (when user picks genre vibe!)
    if pronoun_style == "action_tao_may":
        t = re.sub(r"\bTôi\b", "Tao", t)
        t = re.sub(r"\btôi\b", "tao", t)
        t = re.sub(r"\bBạn\b", "Mày", t)
        t = re.sub(r"\bbạn\b", "mày", t)
    elif pronoun_style == "casual_anh_em":
        t = re.sub(r"\bTôi\b", "Anh", t)
        t = re.sub(r"\btôi\b", "anh", t)
        t = re.sub(r"\bBạn\b", "Em", t)
        t = re.sub(r"\bbạn\b", "em", t)
    elif pronoun_style == "historical_ta_nguoi":
        t = re.sub(r"\bTôi\b", "Ta", t)
        t = re.sub(r"\btôi\b", "ta", t)
        t = re.sub(r"\bBạn\b", "Ngươi", t)
        t = re.sub(r"\bbạn\b", "ngươi", t)

    return t


class FilmTranslator:
    """
    100% Free Real-time Film Dialogue Translator -> Vietnamese.
    Supports:
    - cinema_fast: Persistent Google Translate endpoint (~0.12-0.3s, 0 RAM, rock-solid EN/ZH/JA/RU -> VI)
      + Vietnamese dialogue naturalizer + acoustic/lexical emotion engine.
    - ollama: Local Ollama LLM with sliding dialogue context memory + Vietnamese script guard
      + automatic fallback to cinema_fast if unavailable or hallucinating.
    """

    def __init__(self) -> None:
        self._web_client = httpx.AsyncClient(
            timeout=httpx.Timeout(6.0, connect=3.0),
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
        # Direct localhost client (bypass any system HTTP_PROXY for Ollama)
        self._local_client = httpx.AsyncClient(
            timeout=httpx.Timeout(8.0, connect=2.0),
            proxy=None,
            trust_env=False,
        )
        self._history: deque[tuple[str, str]] = deque(maxlen=4)

    async def close(self) -> None:
        await self._web_client.aclose()
        await self._local_client.aclose()

    def clear_history(self) -> None:
        self._history.clear()

    async def list_ollama_models(self) -> list[str]:
        try:
            r = await self._local_client.get("http://localhost:11434/api/tags", timeout=1.5)
            if r.status_code == 200:
                return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            pass
        return []

    async def _translate_gtrans(self, text: str, source_lang: str) -> str:
        lang_map = {"en": "en", "zh": "zh-CN", "ja": "ja", "ru": "ru", "auto": "auto"}
        sl = lang_map.get(source_lang, "auto")
        r = await self._web_client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": sl, "tl": "vi", "dt": "t", "q": text},
        )
        r.raise_for_status()
        data = r.json()
        return "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()

    async def _translate_ollama(
        self,
        text: str,
        source_lang: str,
        model: str,
        pronoun_style: str,
    ) -> tuple[str, Optional[str]]:
        style_hint = {
            "auto": "Use natural Vietnamese film pronouns matching the relationship and tone.",
            "casual_anh_em": "Prefer affectionate/casual pronouns (anh/em).",
            "action_tao_may": "Prefer rough action/confrontational pronouns (tao/mày) when tense.",
            "historical_ta_nguoi": "Prefer period/historical drama pronouns (ta/ngươi, huynh/muội).",
            "formal_toi_ban": "Prefer neutral/polite pronouns (tôi/anh/cô).",
        }.get(pronoun_style, "")

        context_lines = "\n".join(f"- {src} => {vi}" for src, vi in self._history)
        ctx_block = f"Recent context:\n{context_lines}\n" if context_lines else ""

        schema = {
            "type": "object",
            "properties": {
                "vi": {"type": "string"},
                "emotion": {
                    "type": "string",
                    "enum": ["neutral", "happy", "excited", "angry", "sad", "fearful", "whisper", "tender", "sarcastic"],
                },
            },
            "required": ["vi", "emotion"],
        }

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Vietnamese movie dubbing translator. "
                        "Translate the spoken line into concise, natural, emotional Vietnamese spoken dialogue. "
                        "Output ONLY pure Vietnamese script (never Chinese, Japanese, or Cyrillic characters). "
                        f"{style_hint}"
                    ),
                },
                {
                    "role": "user",
                    "content": f"{ctx_block}Translate ({source_lang}) to Vietnamese: {text}",
                },
            ],
            "format": schema,
            "stream": False,
            "keep_alive": "15m",
            "options": {"temperature": 0.25, "num_predict": 80},
        }
        r = await self._local_client.post("http://localhost:11434/api/chat", json=payload)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        parsed = json.loads(content)
        vi = (parsed.get("vi") or "").strip()
        emo = parsed.get("emotion")
        # Sanity check: reject hallucinated CJK/Cyrillic or empty output
        if not vi or _FOREIGN_SCRIPT_RE.search(vi):
            raise ValueError("Ollama output contained foreign script or empty string")
        return vi, emo

    async def translate(
        self,
        text: str,
        source_lang: str,
        acoustic: Optional[AcousticProfile] = None,
        engine: str = "cinema_fast",
        ollama_model: str = "gemma3:4b",
        pronoun_style: str = "auto",
    ) -> TranslationResult:
        t0 = time.time()
        clean_src = text.strip()
        if not clean_src:
            return TranslationResult("", source_lang, "", "neutral", "", 0.0, engine)

        # Already Vietnamese -> pass through with emotion detection
        if source_lang == "vi":
            emo, cue = _detect_emotion_and_cue(clean_src, clean_src, acoustic)
            return TranslationResult(clean_src, "vi", clean_src, emo, cue, 0.0, "passthrough")

        llm_emo: Optional[str] = None
        used = engine
        vi_text = ""

        if engine == "ollama":
            try:
                vi_text, llm_emo = await self._translate_ollama(
                    clean_src, source_lang, ollama_model, pronoun_style
                )
            except Exception:
                used = "cinema_fast (fallback)"
                vi_text = await self._translate_gtrans(clean_src, source_lang)
        else:
            vi_text = await self._translate_gtrans(clean_src, source_lang)

        vi_text = _naturalize_vietnamese_dialogue(vi_text, pronoun_style)
        emotion, inline_cue = _detect_emotion_and_cue(clean_src, vi_text, acoustic, llm_emo)

        if vi_text:
            self._history.append((clean_src, vi_text))

        return TranslationResult(
            source_text=clean_src,
            source_lang=source_lang,
            vi_text=vi_text,
            emotion=emotion,
            inline_cue=inline_cue,
            latency_s=round(time.time() - t0, 3),
            engine_used=used,
        )
