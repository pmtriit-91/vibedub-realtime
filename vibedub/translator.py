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
class PronounPair:
    self_p: str             # e.g. "anh", "em", "tao", "mình", "tôi", "con", "chị", "ta"
    addr_p: str             # e.g. "em", "anh", "mày", "cậu", "bạn", "bố", "ngươi"
    locked: bool = False    # True if pinned by user or confirmed by strong kinship cue
    source: str = "auto"    # "user_pin" | "preset" | "kinship_cue" | "gender_sticky" | "auto"

    @property
    def label(self) -> str:
        return f"{self.self_p.capitalize()} → {self.addr_p.capitalize()}"


@dataclass
class TranslationResult:
    source_text: str
    source_lang: str
    vi_text: str
    emotion: str              # neutral | happy | excited | angry | sad | fearful | whisper | tender | sarcastic
    inline_cue: str           # "" | "[cười]" | "[thở dài]"
    latency_s: float
    engine_used: str
    pronoun_pair: str = ""    # e.g. "Anh → Em"


# Reciprocal mapping for Vietnamese kinship & relationship pairs
_RECIPROCAL_MAP: dict[tuple[str, str], tuple[str, str]] = {
    ("anh", "em"): ("em", "anh"),
    ("em", "anh"): ("anh", "em"),
    ("chị", "em"): ("em", "chị"),
    ("em", "chị"): ("chị", "em"),
    ("con", "bố"): ("bố", "con"),
    ("bố", "con"): ("con", "bố"),
    ("con", "mẹ"): ("mẹ", "con"),
    ("mẹ", "con"): ("con", "mẹ"),
    ("cháu", "ông"): ("ông", "cháu"),
    ("ông", "cháu"): ("cháu", "ông"),
    ("cháu", "bà"): ("bà", "cháu"),
    ("bà", "cháu"): ("cháu", "bà"),
    ("em", "thầy"): ("thầy", "em"),
    ("thầy", "em"): ("em", "thầy"),
    ("em", "cô"): ("cô", "em"),
    ("cô", "em"): ("em", "cô"),
    ("tao", "mày"): ("tao", "mày"),
    ("mình", "cậu"): ("mình", "cậu"),
    ("ta", "ngươi"): ("ta", "ngươi"),
    ("tôi", "bạn"): ("tôi", "bạn"),
    ("tôi", "cậu"): ("tôi", "cậu"),
    ("tôi", "anh"): ("tôi", "em"),
    ("tôi", "em"): ("tôi", "anh"),
    ("tôi", "cô"): ("tôi", "anh"),
    ("tôi", "ông"): ("tôi", "anh"),
    ("tôi", "bà"): ("tôi", "anh"),
}


def _reciprocal_of(self_p: str, addr_p: str) -> tuple[str, str]:
    key = (self_p.lower(), addr_p.lower())
    if key in _RECIPROCAL_MAP:
        return _RECIPROCAL_MAP[key]
    return (addr_p.lower(), self_p.lower())


# Multilingual kinship & register cues detected directly from source dialogue
# Tuple: (regex_pattern, self_p, addr_p, strength)
# Special token "{addr_senior}" resolves to "anh" if addressee is male else "chị"
_KINSHIP_CUES: list[tuple[re.Pattern, str, str, int]] = [
    # Japanese kinship & addressee titles (highest accuracy for anime/drama!)
    (re.compile(r"お兄ちゃん|お兄さん|おにいちゃん|おにいさん|兄貴|兄さん|にいちゃん|にいさん"), "em", "anh", 10),
    (re.compile(r"お姉ちゃん|お姉さん|おねえちゃん|おねえさん|姉貴|姉さん|ねえちゃん|ねえさん"), "em", "chị", 10),
    (re.compile(r"先輩|せんぱい"), "em", "{addr_senior}", 9),
    (re.compile(r"お父さん|おとうさん|パパ|親父|おやじ"), "con", "bố", 10),
    (re.compile(r"お母さん|おかあさん|ママ|おふくろ"), "con", "mẹ", 10),
    (re.compile(r"おじいちゃん|おじいさん|爺ちゃん"), "cháu", "ông", 10),
    (re.compile(r"おばあちゃん|おばあさん|婆ちゃん"), "cháu", "bà", 10),
    (re.compile(r"先生|せんせい"), "em", "{addr_teacher}", 8),
    (re.compile(r"てめえ|てめぇ|貴様|きさま|この野郎|くそ野郎"), "tao", "mày", 7),
    # Chinese kinship
    (re.compile(r"哥哥|大哥|师兄|學長|学长|老公"), "em", "anh", 10),
    (re.compile(r"姐姐|大姐|师姐|學姐|学姐"), "em", "chị", 10),
    (re.compile(r"妹妹|妹子|老婆|宝贝|媳妇"), "anh", "em", 8),
    (re.compile(r"弟弟|师弟"), "{self_senior}", "em", 8),
    (re.compile(r"爸爸|老爸|父亲|爹"), "con", "bố", 10),
    (re.compile(r"妈妈|老妈|母亲|娘"), "con", "mẹ", 10),
    (re.compile(r"老子|混蛋|王八蛋|滚蛋"), "tao", "mày", 6),
    # Russian / English strong relationship cues
    (re.compile(r"\b(honey|darling|sweetheart|babe|baby)\b|милый|милая|родной|родная|любимый|любимая", re.IGNORECASE), "{couple_self}", "{couple_addr}", 8),
    (re.compile(r"\b(dad|daddy|father)\b|\b(папа|отец)\b", re.IGNORECASE), "con", "bố", 9),
    (re.compile(r"\b(mom|mommy|mother)\b|\b(мама|мать)\b", re.IGNORECASE), "con", "mẹ", 9),
    (re.compile(r"\b(bastard|motherfucker|piece of shit|asshole|fuck you)\b|ублюдок|сволочь|сука", re.IGNORECASE), "tao", "mày", 6),
]

# Japanese 1st/2nd person register signals (softer than explicit kinship)
_JA_MALE_FIRST_RE = re.compile(r"俺|おれ|僕|ぼく")
_JA_FEMALE_FIRST_RE = re.compile(r"あたし|あたい|うち")
_JA_CASUAL_SECOND_RE = re.compile(r"お前|おまえ|あんた")
_JA_TENDER_SECOND_RE = re.compile(r"君|きみ|あなた")


class RelationshipTracker:
    """
    Persistent directed relationship & Vietnamese pronoun graph across characters.
    Ensures that once two characters establish a relationship (e.g. Anh <-> Em via 'お兄ちゃん'
    or gender/preset), their Vietnamese pronouns NEVER flip-flop between anh-em / tôi-bạn / cậu-mình!
    """

    def __init__(self) -> None:
        self._pairs: dict[tuple[str, str], PronounPair] = {}

    def clear(self) -> None:
        self._pairs.clear()

    def merge_speaker(self, old_id: str, new_id: str) -> None:
        updated: dict[tuple[str, str], PronounPair] = {}
        for (a, b), pair in self._pairs.items():
            na = new_id if a == old_id else a
            nb = new_id if b == old_id else b
            if na == nb:
                continue
            if (na, nb) not in updated or pair.locked:
                updated[(na, nb)] = pair
        self._pairs = updated

    def set_pair(
        self,
        speaker_id: str,
        addressee_id: str,
        self_p: str,
        addr_p: str,
        locked: bool = True,
        source: str = "user_pin",
    ) -> PronounPair:
        pair = PronounPair(self_p=self_p.lower(), addr_p=addr_p.lower(), locked=locked, source=source)
        self._pairs[(speaker_id, addressee_id)] = pair
        if addressee_id != "__any__":
            r_self, r_addr = _reciprocal_of(self_p, addr_p)
            rev_source = "user_pin_reciprocal" if source == "user_pin" else source
            existing_rev = self._pairs.get((addressee_id, speaker_id))
            if existing_rev is None or not existing_rev.locked or locked:
                self._pairs[(addressee_id, speaker_id)] = PronounPair(
                    self_p=r_self, addr_p=r_addr, locked=locked, source=rev_source
                )
        return pair

    def apply_user_pin(self, speaker_id: str, self_p: str, addr_p: str) -> None:
        """Apply a user pronoun pin to `__any__` AND all existing concrete pairs + reciprocals."""
        self.set_pair(speaker_id, "__any__", self_p, addr_p, locked=True, source="user_pin")
        partners = {
            b for (a, b) in list(self._pairs.keys()) if a == speaker_id and b != "__any__"
        } | {
            a for (a, b) in list(self._pairs.keys()) if b == speaker_id and a != "__any__"
        }
        for other_id in partners:
            self.set_pair(speaker_id, other_id, self_p, addr_p, locked=True, source="user_pin")

    def clear_user_pin(self, speaker_id: str) -> None:
        """Remove all user-pinned pronouns originating from `speaker_id` (and their reciprocals)."""
        to_remove = [
            (a, b)
            for (a, b), pair in self._pairs.items()
            if (a == speaker_id and pair.source == "user_pin")
            or (b == speaker_id and pair.source == "user_pin_reciprocal")
        ]
        for k in to_remove:
            self._pairs.pop(k, None)

    def clear_auto_for_speaker(self, speaker_id: str) -> None:
        """Invalidate auto/gender-inferred pairs involving `speaker_id` (e.g. after user flips gender)."""
        to_remove = [
            (a, b)
            for (a, b), pair in self._pairs.items()
            if (a == speaker_id or b == speaker_id)
            and pair.source not in ("user_pin", "user_pin_reciprocal")
        ]
        for k in to_remove:
            self._pairs.pop(k, None)

    def list_relationships(self) -> list[dict]:
        out: list[dict] = []
        for (a, b), pair in self._pairs.items():
            out.append({
                "from": a,
                "to": b,
                "self_p": pair.self_p,
                "addr_p": pair.addr_p,
                "label": pair.label,
                "locked": pair.locked,
                "source": pair.source,
            })
        return out

    def _detect_source_cue(
        self,
        source_text: str,
        source_lang: str,
        speaker_gender: str,
        addressee_gender: Optional[str],
    ) -> Optional[tuple[str, str, int]]:
        best: Optional[tuple[str, str, int]] = None
        for rx, sp, ap, strength in _KINSHIP_CUES:
            if rx.search(source_text):
                resolved_sp = sp
                resolved_ap = ap
                if resolved_ap == "{addr_senior}":
                    resolved_ap = "anh" if addressee_gender != "female" else "chị"
                elif resolved_ap == "{addr_teacher}":
                    resolved_ap = "thầy" if addressee_gender != "female" else "cô"
                if resolved_sp == "{self_senior}":
                    resolved_sp = "anh" if speaker_gender == "male" else "chị"
                if resolved_sp == "{couple_self}":
                    if speaker_gender == "male":
                        resolved_sp, resolved_ap = "anh", "em"
                    else:
                        resolved_sp, resolved_ap = "em", "anh"
                if best is None or strength > best[2]:
                    best = (resolved_sp, resolved_ap, strength)

        if best is not None:
            return best

        # Soft Japanese pronoun cues (俺/僕/あたし/君/お前)
        if source_lang == "ja":
            if _JA_MALE_FIRST_RE.search(source_text):
                if addressee_gender == "female" or _JA_TENDER_SECOND_RE.search(source_text):
                    return ("anh", "em", 5)
            if _JA_FEMALE_FIRST_RE.search(source_text) and addressee_gender == "male":
                return ("em", "anh", 5)
            if _JA_TENDER_SECOND_RE.search(source_text):
                if speaker_gender == "male" and addressee_gender != "male":
                    return ("anh", "em", 5)
                if speaker_gender == "female" and addressee_gender == "male":
                    return ("em", "anh", 5)
            if _JA_CASUAL_SECOND_RE.search(source_text) and speaker_gender == "male" and addressee_gender == "male":
                return ("tao", "mày", 4)
        return None

    def resolve(
        self,
        source_text: str,
        source_lang: str,
        pronoun_style: str = "auto",
        speaker_id: str = "spk_1",
        speaker_gender: str = "female",
        addressee_id: Optional[str] = None,
        addressee_gender: Optional[str] = None,
        manual_self: str = "",
        manual_addr: str = "",
    ) -> PronounPair:
        target_id = addressee_id or "__any__"
        key = (speaker_id, target_id)

        # 1. Explicit per-character pin from Cast UI ALWAYS wins!
        if manual_self and manual_addr:
            return self.set_pair(speaker_id, target_id, manual_self, manual_addr, locked=True, source="user_pin")

        # If caller explicitly has no manual pin, drop any stale outgoing `user_pin` for this speaker
        existing_cur = self._pairs.get(key)
        if existing_cur is not None and existing_cur.source == "user_pin":
            self.clear_user_pin(speaker_id)

        # 2. Explicit global genre/pronoun preset (gender-aware for Anh <-> Em / Chị <-> Em!)
        if pronoun_style == "casual_anh_em":
            # Smart direction: Male -> Female is Anh/Em, Female -> Male is Em/Anh!
            if speaker_gender == "male" and addressee_gender != "male":
                return self.set_pair(speaker_id, target_id, "anh", "em", locked=False, source="preset")
            if speaker_gender == "female" and addressee_gender == "male":
                return self.set_pair(speaker_id, target_id, "em", "anh", locked=False, source="preset")
            # If already established between same-gender pair (e.g. one is anh/chị, one is em), keep it!
            existing = self._pairs.get(key)
            if existing and existing.source in ("kinship_cue", "preset"):
                # Guard against a female speaker ever having "anh" as self pronoun
                if not (speaker_gender == "female" and existing.self_p == "anh"):
                    return existing
            if speaker_gender == "female" and addressee_gender == "female":
                return self.set_pair(speaker_id, target_id, "chị", "em", locked=False, source="preset")
            if speaker_gender == "male":
                return self.set_pair(speaker_id, target_id, "anh", "em", locked=False, source="preset")
            return self.set_pair(speaker_id, target_id, "em", "anh", locked=False, source="preset")

        if pronoun_style == "friends_minh_cau":
            return self.set_pair(speaker_id, target_id, "mình", "cậu", locked=False, source="preset")
        if pronoun_style == "action_tao_may":
            return self.set_pair(speaker_id, target_id, "tao", "mày", locked=False, source="preset")
        if pronoun_style == "historical_ta_nguoi":
            return self.set_pair(speaker_id, target_id, "ta", "ngươi", locked=False, source="preset")
        if pronoun_style == "formal_toi_ban":
            addr = "anh" if addressee_gender == "male" else ("cô" if addressee_gender == "female" else "bạn")
            return PronounPair(self_p="tôi", addr_p=addr, locked=False, source="preset")

        # 3. Auto mode: check strong kinship cues in source dialogue (locks pair & reciprocal!)
        existing = self._pairs.get(key)
        cue = self._detect_source_cue(source_text, source_lang, speaker_gender, addressee_gender)
        if cue is not None:
            sp, ap, strength = cue
            # Strong kinship cue (e.g. お兄ちゃん, お母さん, 哥哥) overrides soft guesses and locks permanently!
            if existing is None or (not existing.locked) or strength >= 9:
                return self.set_pair(
                    speaker_id,
                    target_id,
                    sp,
                    ap,
                    locked=(strength >= 8),
                    source="kinship_cue",
                )

        # 4. Stick to already established pair between these two characters (prevents flip-flopping!)
        if existing is not None:
            return existing

        # Check if speaker already has a locked relationship with "__any__" (solo/early turn before addressee appeared)
        any_pair = self._pairs.get((speaker_id, "__any__"))
        if any_pair is not None and addressee_id is not None:
            # Promote solo pair to concrete (speaker_id, addressee_id) pair unless it would force female="anh"
            if not (speaker_gender == "female" and any_pair.self_p == "anh") and not (
                addressee_gender == "female" and any_pair.addr_p == "anh"
            ):
                return self.set_pair(
                    speaker_id,
                    target_id,
                    any_pair.self_p,
                    any_pair.addr_p,
                    locked=any_pair.locked,
                    source=any_pair.source,
                )

        # 5. Smart sticky default based on genders (for movie/anime dialogue, M<->F defaults to Anh<->Em!)
        if speaker_gender == "male" and addressee_gender == "female":
            return self.set_pair(speaker_id, target_id, "anh", "em", locked=False, source="gender_sticky")
        if speaker_gender == "female" and addressee_gender == "male":
            return self.set_pair(speaker_id, target_id, "em", "anh", locked=False, source="gender_sticky")

        # Same-gender or solo first utterance: stick consistently to one natural pair
        if source_lang == "ja":
            if speaker_gender == "female" and addressee_gender == "female":
                return self.set_pair(speaker_id, target_id, "mình", "cậu", locked=False, source="auto")
            if speaker_gender == "male":
                return self.set_pair(speaker_id, target_id, "anh", "em", locked=False, source="auto")
            return self.set_pair(speaker_id, target_id, "em", "anh", locked=False, source="auto")

        return self.set_pair(speaker_id, target_id, "tôi", "bạn", locked=False, source="auto")


# Multilingual lexical emotion cues (EN / ZH / JA / RU / VI)
_EMOTION_LEXICON: dict[str, list[str]] = {
    "angry": [
        "damn", "hell", "shut up", "bastard", "idiot", "kill", "dare you", "get out", "fuck", "shit", "stop it",
        "混蛋", "闭嘴", "滚", "去死", "疯了", "可恶", "王八蛋", "该死",
        "ふざけるな", "黙れ", "バカ", "馬鹿", "くそ", "出て行け", "出ていけ", "殺す", "やめろ", "てめえ", "うるさい", "うるせえ",
        "чёрт", "заткнись", "идиот", "убирайся", "сволочь", "блин", "проклятье", "пошёл",
        "chết tiệt", "im đi", "cút", "khốn nạn", "đồ điên", "đừng hòng", "biến đi", "đùa giỡn", "đừng có đùa", "vớ vẩn",
    ],
    "fearful": [
        "help", "run!", "watch out", "careful", "oh no", "please don't", "monster", "scared", "afraid", "gun",
        "救命", "快跑", "小心", "别过来", "不要", "害怕", "糟了",
        "助けて", "逃げて", "危ない", "やめて", "怖い", "怖かった", "嘘だろ", "やばい",
        "помогите", "бежим", "осторожно", "боюсь", "не надо", "страшно",
        "cứu", "chạy mau", "chạy đi", "cẩn thận", "đừng lại gần", "sợ quá", "hơi sợ", "nguy hiểm", "nguy rồi",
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
        "愛してる", "好き", "大丈夫", "そばにいる", "信じて", "待っていた", "怖がらないで", "守って",
        "люблю", "не бойся", "я рядом", "верь мне", "родная", "милый",
        "yêu em", "yêu anh", "thích em", "thích anh", "đừng sợ", "có anh ở đây", "có em ở đây", "tin anh", "tin em", "đừng lo",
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
        "行くぞ", "急げ", "信じられない", "見て", "ついに", "行こう",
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

    inline_cue = ""
    if any(w in combined for w in ("haha", "hehe", "哈哈", "ハハ", "ха-ха", "hahaha")):
        inline_cue = "[cười]"
    elif best_emo == "sad" and ellip and (acoustic is None or acoustic.rms_db < -24.0):
        inline_cue = "[thở dài]"

    return best_emo, inline_cue


def _match_case(original: str, replacement: str) -> str:
    if not original or not replacement:
        return replacement
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _apply_japanese_film_fixes(source_text: str, vi_text: str, pair: PronounPair) -> str:
    """
    Fix classic Google Translate mistranslations & stiff literalisms from Japanese cinema/anime dialogue
    using direct knowledge of the Japanese source text and the locked character pronoun pair.
    """
    t = vi_text
    sp = pair.self_p
    ap = pair.addr_p
    SP = sp.capitalize()
    AP = ap.capitalize()

    # 1. Exact/high-frequency Japanese idiom mistranslations by Google Translate
    ja_post_fixes: list[tuple[str, str, str]] = [
        # (source_ja_pattern, bad_vi_pattern, natural_vi_replacement)
        (r"ふざけるな|ふざけんな", r"Đừng đùa giỡn với chính mình|Đừng ngu ngốc nữa|Đừng đùa với tôi", "đừng có đùa nữa"),
        (r"お疲れ様|おつかれさま", r"Cảm ơn bạn đã làm việc chăm chỉ|Cảm ơn vì sự chăm chỉ của bạn|Cảm ơn sự vất vả của bạn", f"{ap} vất vả rồi"),
        (r"嘘だろ|嘘でしょ|うそだろ|うそでしょ", r"Đó không phải là một lời nói dối sao|Đó là một lời nói dối|Nói dối phải không|Bạn đang nói dối", "đùa chắc"),
        (r"仕方ない|しょうがない", r"Không có cách nào khác|Không thể giúp được", "hết cách rồi"),
        (r"ただいま", r"Tôi đã trở lại|Tôi đã về nhà rồi", f"{sp} về rồi đây"),
        (r"おかえり", r"Chào mừng trở lại|Chào mừng về nhà", f"mừng {ap} về nhà"),
        (r"行ってきます|いってきます", r"Tôi đi đây|Tôi sẽ đi", f"{sp} đi đây"),
        (r"行ってらっしゃい|いってらっしゃい", r"Chúc bạn một ngày tốt lành|Hãy đi đi", f"{ap} đi cẩn thận nhé"),
        (r"まさか", r"Bằng cách nào đó|Không có cách nào", "không thể nào"),
        (r"全然大丈夫", r"nó hoàn toàn ổn|hoàn toàn ổn", "không sao đâu"),
        (r"大丈夫か|大丈夫\?|大丈夫？", r"Bạn có ổn không|Bạn ổn chứ|Có ổn không", f"{ap} có sao không"),
        (r"怖がらないで", r"Đừng sợ hãi", "đừng sợ"),
        (r"怖かった", r"hơi sợ hãi|đã rất sợ hãi", "hơi sợ"),
        (r"そばにいる", r"sẽ ở bên cạnh bạn|ở bên cạnh bạn|ở ngay bên cạnh bạn", f"ở ngay bên {ap}"),
        (r"ずっと好きだった|好きだった", r"đã yêu bạn từ lâu rồi|luôn thích bạn|đã thích bạn từ lâu", f"thích {ap} từ lâu rồi"),
        (r"待たせた", r"phải chờ đợi", "đợi lâu"),
        (r"何やってんだよ|何やってるの|何してるの", r"Bạn đang làm gì thế|Bạn đang làm gì vậy", f"{ap} đang làm gì thế"),
        (r"ちょっと待って", r"Đợi một chút|Chờ một chút", "đợi chút đã"),
        (r"待って", r"Chờ đợi", "đợi đã"),
        (r"もう遅いから", r"Giờ cũng đã muộn rồi|Bây giờ đã muộn rồi", "muộn rồi"),
        (r"早く帰ろう|帰ろう", r"chúng ta hãy về nhà sớm nhé|hãy về nhà sớm nhé|chúng ta hãy về nhà", "mình về sớm thôi"),
        (r"一緒に行こう|一緒に行く", r"cũng sẽ đi với bạn|sẽ đi với bạn|hãy đi cùng nhau|cùng đi nhé", f"cũng đi cùng {ap}"),
        (r"わざとじゃなかった", r"không cố ý làm vậy|không cố ý", "không cố ý đâu"),
        (r"気をつけて", r"Hãy cẩn thận", f"{ap} cẩn thận nhé"),
        (r"うるさい|うるせえ", r"Ồn ào quá|Thật ồn ào", "ồn quá đi"),
        (r"出て行け|出ていけ", r"Hãy ra khỏi đây ngay|Ra khỏi đây ngay lập tức|Ra khỏi đây ngay", "cút khỏi đây ngay"),
    ]
    for ja_pat, vi_pat, rep in ja_post_fixes:
        if re.search(ja_pat, source_text):
            t = re.sub(vi_pat, lambda m, r=rep: _match_case(m.group(0), r), t, flags=re.IGNORECASE)

    # 2. Clean literal Japanese kinship vocatives ("anh trai" -> "anh", "chị gái" -> "chị")
    if re.search(r"お兄ちゃん|お兄さん|兄さん|兄貴|にいちゃん", source_text):
        t = re.sub(r",?\s*\banh trai\b", " anh", t, flags=re.IGNORECASE)
        t = re.sub(r"^\s*Anh trai\b", "Anh", t)
    if re.search(r"お姉ちゃん|お姉さん|姉さん|姉貴|ねえちゃん", source_text):
        t = re.sub(r",?\s*\bchị gái\b", " chị", t, flags=re.IGNORECASE)
        t = re.sub(r"^\s*Chị gái\b", "Chị", t)

    # 3. Casual Japanese "うん" -> "Ừ" (instead of stiff "Vâng" in Anh/Em or Tao/Mày dialogue!)
    if re.match(r"^\s*(うん|ああ|おう)[、,\s]", source_text) and sp in ("anh", "em", "tao", "mình"):
        t = re.sub(r"^\s*Vâng\b", "Ừ" if sp != "em" else "Ừm", t)

    # 4. Polish "hôm nay bạn đã làm hết sức mình" after お疲れ様
    if "頑張った" in source_text:
        t = re.sub(r"hôm nay bạn đã làm hết sức mình", f"hôm nay {ap} cố gắng nhiều rồi", t, flags=re.IGNORECASE)

    return t


# Vietnamese compound words & 3rd-person phrases that MUST NEVER be rewritten as 1st/2nd-person pronouns!
_SELF_PRONOUN_RE = re.compile(
    r"(?<!chúng\s)(?<!một\s)(?<!tự\s)(?<!chính\s)(?<!riêng\s)(?<!bản thân\s)(?<!người\s)"
    r"\b(tôi|tớ|mình|tao|ta)\b"
    r"(?!\s+(?:ấy|ta|luyện|tớ|mẩy|nhỉ|ơi))",
    flags=re.IGNORECASE,
)

_ADDR_PRONOUN_RE = re.compile(
    r"(?<!người\s)(?<!các\s)(?<!kết\s)(?<!làm\s)(?<!tình\s)(?<!đôi\s)(?<!bạn\s)"
    r"\b(bạn|cậu|mày|ngươi)\b"
    r"(?!\s+(?:bè|thân|học|đời|trai|gái|đồng hành|ấy|ta|nhà|hàng|đọc|tốt|cũ|mới|cùng\s+lớp|cùng\s+phòng))",
    flags=re.IGNORECASE,
)

# Narrow, high-precision 1st-person declaration cues where Google Translate hardcodes Male/Female `anh`/`em`
# (never matches questions or valid 2nd-person clauses like "Anh đã giúp em" / "Em đang làm gì thế?")
_ANH_SELF_DECL_RE = re.compile(
    r"(?:\b(?:có|như)\s+anh\s+(?:ở\s+đây|đây)\b|"
    r"(?<!có\s)\banh\s+(?:yêu|thích|nhớ|xin\s+lỗi|sẽ\s+bảo\s+vệ|hứa\s+với|muốn\s+bảo\s+vệ)\b)",
    flags=re.IGNORECASE,
)
_EM_SELF_DECL_RE = re.compile(
    r"(?:\b(?:có|như)\s+em\s+(?:ở\s+đây|đây)\b|"
    r"(?<!có\s)\bem\s+(?:yêu|thích|nhớ|xin\s+lỗi|sẽ\s+bảo\s+vệ|hứa\s+với|muốn\s+bảo\s+vệ)\b)",
    flags=re.IGNORECASE,
)


def _enforce_consistent_pronouns(
    vi_text: str,
    pair: PronounPair,
    speaker_gender: Optional[str] = None,
) -> str:
    """
    Enforce consistent Vietnamese pronouns `(pair.self_p, pair.addr_p)` throughout the translated line,
    strictly protecting compound nouns (bạn bè, bạn thân, bạn của tôi, một mình, tự mình, chúng tôi,
    anh ấy, anh trai, trẻ em...) and fixing Google Translate's inverted/mismatched `anh`/`em` guesses.
    """
    t = vi_text
    sp = pair.self_p
    ap = pair.addr_p

    # Protect fixed Vietnamese idioms & 3rd-person compounds via temporary placeholders
    protected_patterns = [
        r"\bchúng\s+tôi\b",
        r"\bchúng\s+ta\b",
        r"\bchúng\s+mình\b",
        r"\bngười\s+ta\b",
        r"\bmột\s+mình\b",
        r"\btự\s+mình\b",
        r"\bchính\s+mình\b",
        r"\bbản\s+thân\s+mình\b",
        r"\bcủa\s+riêng\s+mình\b",
        r"\bhết\s+sức\s+mình\b",
        r"\bmình\s+mẩy\b",
        r"\bcác\s+(?:bạn|anh|chị|em)\b",
        r"\bngười\s+bạn\b",
        r"\bbạn\s+(?:bè|thân|học|đời|trai|gái|đồng\s+hành|tốt|cũ|mới|cùng\s+lớp|cùng\s+phòng)\b",
        r"\b(?:kết|làm|tình)\s+bạn\b",
        # Protect noun "bạn" (= friend) in "bạn của tôi" / "bạn tôi" while still allowing "tôi" -> sp!
        r"\bbạn(?=\s+(?:của\s+)?(?:tôi|mình|tớ|anh|em|chị|tao|cậu|họ|chúng))",
        r"\b(?:cậu|anh|chị|em|cô|ông|bà)\s+(?:ấy|ta|này|kia|đó)\b",
        r"\b(?:anh\s+trai|anh\s+em|anh\s+chị|chị\s+gái|chị\s+em|em\s+trai|em\s+gái|trẻ\s+em|đàn\s+anh|đàn\s+em|ông\s+anh|cô\s+em|anh\s+hùng|nước\s+anh|tiếng\s+anh)\b",
        r"\btôi\s+luyện\b",
    ]
    placeholders: dict[str, str] = {}

    def _stash(m: re.Match) -> str:
        tok = f"__VP{len(placeholders)}__"
        placeholders[tok] = m.group(0)
        return tok

    for pat in protected_patterns:
        t = re.sub(pat, _stash, t, flags=re.IGNORECASE)

    # Also protect "mình" when used as inclusive "we" in "mình về thôi" / "mình đi thôi"
    t = re.sub(r"\bmình\s+(về|đi|ăn|chạy|trốn)\s+(?:sớm\s+)?(?:thôi|nhé|nha|đi)\b", _stash, t, flags=re.IGNORECASE)

    # Align Google Translate's guessed `anh`/`em` when reversed or overriding an explicit preset/pin
    is_question = "?" in t
    has_anh = bool(re.search(r"\banh\b", t, flags=re.IGNORECASE))
    has_em = bool(re.search(r"\bem\b", t, flags=re.IGNORECASE))

    if not is_question:
        if (sp, ap) == ("em", "anh") and has_anh and _ANH_SELF_DECL_RE.search(t) and not _EM_SELF_DECL_RE.search(t):
            # Female (Em -> Anh), but translator hardcoded Male declaration "Anh yêu em" / "có anh ở đây... em"
            t = re.sub(r"\banh\b", lambda m: "__SW_A_U__" if m.group(0)[0].isupper() else "__SW_A_L__", t, flags=re.IGNORECASE)
            t = re.sub(r"\bem\b", lambda m: _match_case(m.group(0), "anh"), t, flags=re.IGNORECASE)
            t = t.replace("__SW_A_U__", "Em").replace("__SW_A_L__", "em")
        elif (sp, ap) == ("anh", "em") and has_em and _EM_SELF_DECL_RE.search(t) and not _ANH_SELF_DECL_RE.search(t):
            # Male (Anh -> Em), but translator hardcoded Female declaration "Em xin lỗi anh" / "Em yêu anh"
            t = re.sub(r"\bem\b", lambda m: "__SW_E_U__" if m.group(0)[0].isupper() else "__SW_E_L__", t, flags=re.IGNORECASE)
            t = re.sub(r"\banh\b", lambda m: _match_case(m.group(0), "em"), t, flags=re.IGNORECASE)
            t = t.replace("__SW_E_U__", "Anh").replace("__SW_E_L__", "anh")
        elif (
            (pair.source in ("user_pin", "preset") or (speaker_gender == "female" and sp != "anh"))
            and sp not in ("anh", "em")
            and ap not in ("anh", "em")
        ):
            # Explicit preset/pin (e.g. Tao->Mày, Mình->Cậu) OR female speaker wrongly given male "anh" by MT
            if has_anh and _ANH_SELF_DECL_RE.search(t) and not _EM_SELF_DECL_RE.search(t):
                t = re.sub(r"\banh\b", lambda m: _match_case(m.group(0), sp), t, flags=re.IGNORECASE)
                if has_em:
                    t = re.sub(r"\bem\b", lambda m: _match_case(m.group(0), ap), t, flags=re.IGNORECASE)
            elif pair.source in ("user_pin", "preset") and has_em and _EM_SELF_DECL_RE.search(t) and not _ANH_SELF_DECL_RE.search(t):
                t = re.sub(r"\bem\b", lambda m: _match_case(m.group(0), sp), t, flags=re.IGNORECASE)
                if has_anh:
                    t = re.sub(r"\banh\b", lambda m: _match_case(m.group(0), ap), t, flags=re.IGNORECASE)

    # Replace 1st-person pronouns -> pair.self_p
    t = _SELF_PRONOUN_RE.sub(lambda m: _match_case(m.group(0), sp), t)
    # Replace 2nd-person pronouns -> pair.addr_p
    t = _ADDR_PRONOUN_RE.sub(lambda m: _match_case(m.group(0), ap), t)

    # Restore protected idioms
    for tok, orig in placeholders.items():
        t = t.replace(tok, orig)

    # Fix accidental adjacent duplicate pronouns (e.g. "cảm ơn anh, anh" -> "cảm ơn anh")
    t = re.sub(rf"\b({re.escape(sp)})\s+\1\b", r"\1", t, flags=re.IGNORECASE)
    t = re.sub(rf"\b({re.escape(ap)})\s+\1\b", r"\1", t, flags=re.IGNORECASE)

    # Fix awkward punctuation around vocatives ("Cảm ơn, anh." -> "Cảm ơn anh.")
    t = re.sub(r"\b(Cảm ơn|Xin lỗi),\s+(anh|em|chị|bố|mẹ|thầy|cô)\b", r"\1 \2", t, flags=re.IGNORECASE)

    return t


def _naturalize_vietnamese_dialogue(
    vi_text: str,
    source_text: str = "",
    source_lang: str = "auto",
    pair: Optional[PronounPair] = None,
    speaker_gender: Optional[str] = None,
) -> str:
    """Polish raw translation into concise, natural spoken Vietnamese film dialogue with consistent pronouns."""
    t = vi_text.strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r'^["“”\'「」『』]+|["“”\'「」『』]+$', "", t).strip()
    if not t:
        return ""

    # Apply Japanese-specific cinema idiom fixes BEFORE general cleanup & pronoun enforcement
    if source_lang == "ja" and pair is not None:
        t = _apply_japanese_film_fixes(source_text, t, pair)

    # Common stiff literal phrases across all languages -> natural spoken Vietnamese dubbing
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
        (r"\bTôi hiểu\.", "tôi hiểu rồi."),
        (r"\bHãy cẩn thận\b", "Cẩn thận đấy"),
    ]
    for pat, rep in replacements:
        t = re.sub(pat, lambda m, r=rep: _match_case(m.group(0), r), t, flags=re.IGNORECASE)

    if pair is not None:
        t = _enforce_consistent_pronouns(t, pair, speaker_gender=speaker_gender)

    # Clean accidental duplicate adverbs/particles (e.g. "cũng cũng" -> "cũng")
    t = re.sub(r"\b(cũng|rất|đã|sẽ|đang|hãy)\s+\1\b", r"\1", t, flags=re.IGNORECASE)

    # Clean stray double spaces or punctuation spacing
    t = re.sub(r"\s+([,\.\!\?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


class FilmTranslator:
    """
    100% Free Real-time Context-Aware Film Dialogue Translator -> Vietnamese (v2).
    - Persistent `RelationshipTracker` maintains consistent Vietnamese pronouns (Anh/Em, Chị/Em,
      Tao/Mày, Mình/Cậu, Con/Bố...) across character pairs so Japanese/Chinese/English/Russian
      dialogue NEVER flip-flops mid-scene.
    - Japanese cinema idiom & natural spoken Vietnamese polish engine (~100-180ms total!).
    - Optional local Ollama LLM mode passing full character names, locked pronoun pairs, and
      speaker-tagged dialogue context, with automatic fallback to `cinema_fast`.
    """

    def __init__(self) -> None:
        self._web_client = httpx.AsyncClient(
            timeout=httpx.Timeout(3.5, connect=2.0),
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=12),
        )
        # Direct localhost client (bypass any system HTTP_PROXY for Ollama)
        self._local_client = httpx.AsyncClient(
            timeout=httpx.Timeout(6.0, connect=1.5),
            proxy=None,
            trust_env=False,
        )
        self._history: deque[tuple[str, str, str]] = deque(maxlen=6)  # (speaker_name, src, vi)
        self.relationships = RelationshipTracker()

    async def close(self) -> None:
        await self._web_client.aclose()
        await self._local_client.aclose()

    def clear_history(self, clear_relationships: bool = False) -> None:
        self._history.clear()
        if clear_relationships:
            self.relationships.clear()

    async def list_ollama_models(self) -> list[str]:
        try:
            r = await self._local_client.get("http://127.0.0.1:11434/api/tags", timeout=1.2)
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
        pair: PronounPair,
        speaker_name: str,
        addressee_name: Optional[str],
    ) -> tuple[str, Optional[str]]:
        context_lines = "\n".join(f"- [{spk}] {src} => {vi}" for spk, src, vi in self._history)
        ctx_block = f"Hội thoại gần nhất:\n{context_lines}\n" if context_lines else ""
        addr_info = f" nói với {addressee_name}" if addressee_name else ""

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
                        "Bạn là biên dịch viên lồng tiếng phim chuyên nghiệp sang tiếng Việt. "
                        "Dịch thật tự nhiên, ngắn gọn như lời thoại phim nói, KHÔNG dịch máy móc. "
                        f"BẮT BUỘC giữ đúng xưng hô nhất quán: người nói tự xưng '{pair.self_p}' và gọi đối phương là '{pair.addr_p}'. "
                        "Chỉ dùng 100% chữ tiếng Việt (tuyệt đối không lẫn chữ Nhật/Trung/Nga)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{ctx_block}"
                        f"Người nói: {speaker_name}{addr_info} (xưng '{pair.self_p}' - gọi '{pair.addr_p}').\n"
                        f"Dịch câu ({source_lang}) sang tiếng Việt: {text}"
                    ),
                },
            ],
            "format": schema,
            "stream": False,
            "keep_alive": "5m",
            "options": {"temperature": 0.2, "num_predict": 70},
        }
        r = await self._local_client.post("http://127.0.0.1:11434/api/chat", json=payload)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        parsed = json.loads(content)
        vi = (parsed.get("vi") or "").strip()
        emo = parsed.get("emotion")
        if not vi or _FOREIGN_SCRIPT_RE.search(vi):
            raise ValueError("Ollama output contained foreign script or empty string")
        return vi, emo

    async def translate(
        self,
        text: str,
        source_lang: str,
        acoustic: Optional[AcousticProfile] = None,
        engine: str = "cinema_fast",
        ollama_model: str = "qwen2.5:1.5b",
        pronoun_style: str = "auto",
        speaker_id: str = "spk_1",
        speaker_name: str = "NV1",
        speaker_gender: Optional[str] = None,
        addressee_id: Optional[str] = None,
        addressee_name: Optional[str] = None,
        addressee_gender: Optional[str] = None,
        manual_pronoun_self: str = "",
        manual_pronoun_addr: str = "",
    ) -> TranslationResult:
        t0 = time.time()
        clean_src = text.strip()
        if not clean_src:
            return TranslationResult("", source_lang, "", "neutral", "", 0.0, engine)

        eff_gender = speaker_gender or (acoustic.gender if acoustic else "female")
        pair = self.relationships.resolve(
            source_text=clean_src,
            source_lang=source_lang,
            pronoun_style=pronoun_style,
            speaker_id=speaker_id,
            speaker_gender=eff_gender,
            addressee_id=addressee_id,
            addressee_gender=addressee_gender,
            manual_self=manual_pronoun_self,
            manual_addr=manual_pronoun_addr,
        )

        # Already Vietnamese -> pass through with emotion detection
        if source_lang == "vi":
            emo, cue = _detect_emotion_and_cue(clean_src, clean_src, acoustic)
            return TranslationResult(clean_src, "vi", clean_src, emo, cue, 0.0, "passthrough", pair.label)

        llm_emo: Optional[str] = None
        used = engine
        vi_text = ""

        if engine == "ollama":
            try:
                vi_text, llm_emo = await self._translate_ollama(
                    clean_src, source_lang, ollama_model, pair, speaker_name, addressee_name
                )
            except Exception:
                used = "cinema_fast (fallback)"
                vi_text = await self._translate_gtrans(clean_src, source_lang)
        else:
            vi_text = await self._translate_gtrans(clean_src, source_lang)

        vi_text = _naturalize_vietnamese_dialogue(
            vi_text, source_text=clean_src, source_lang=source_lang, pair=pair, speaker_gender=eff_gender
        )
        emotion, inline_cue = _detect_emotion_and_cue(clean_src, vi_text, acoustic, llm_emo)

        if vi_text:
            self._history.append((speaker_name, clean_src, vi_text))

        return TranslationResult(
            source_text=clean_src,
            source_lang=source_lang,
            vi_text=vi_text,
            emotion=emotion,
            inline_cue=inline_cue,
            latency_s=round(time.time() - t0, 3),
            engine_used=used,
            pronoun_pair=pair.label,
        )
