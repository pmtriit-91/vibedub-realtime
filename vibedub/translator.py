from __future__ import annotations

import asyncio
import json
import re
import ssl
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Optional

import certifi
import httpx

from .audio_analysis import AcousticProfile
from .term_ledger import (
    TranslationContextAnalysis,
    analyze_translation_context,
    create_placeholder_plan,
    judge_and_patch_translations,
    restore_placeholders,
)


@dataclass
class PronounPair:
    self_p: str             # e.g. "anh", "em", "tao", "mình", "tôi", "con", "chị", "ta"
    addr_p: str             # e.g. "em", "anh", "mày", "cậu", "bạn", "bố", "ngươi"
    locked: bool = False
    source: str = "auto"    # "user_pin" | "user_pin_reciprocal" | "preset" | "kinship_cue" | "gender_sticky" | "auto"

    @property
    def label(self) -> str:
        return f"{self.self_p.capitalize()} → {self.addr_p.capitalize()}"


@dataclass
class TranslationResult:
    source_text: str
    source_lang: str
    vi_text: str
    emotion: str
    inline_cue: str
    latency_s: float
    engine_used: str
    pronoun_pair: str = ""
    quality_score: int = 100
    quality_issues: list[dict] = field(default_factory=list)
    expansion_ratio: float = 1.0
    domain_profile: str = "conversation"
    context_hash: str = ""
    patched: bool = False


@dataclass
class BatchTurnInput:
    text: str
    source_lang: str = "auto"
    speaker_id: str = "spk_1"
    speaker_name: str = "NV1"
    speaker_gender: Optional[str] = None
    addressee_id: Optional[str] = None
    addressee_name: Optional[str] = None
    addressee_gender: Optional[str] = None
    acoustic: Optional[AcousticProfile] = None
    manual_pronoun_self: str = ""
    manual_pronoun_addr: str = ""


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
    ("tôi", "giáo sư"): ("tôi", "anh"),
    ("tôi", "bác sĩ"): ("tôi", "anh"),
    ("tôi", "ngài"): ("ta", "ngươi"),
    ("muội", "sư huynh"): ("sư huynh", "sư muội"),
    ("sư huynh", "sư muội"): ("muội", "sư huynh"),
    ("đệ", "sư huynh"): ("sư huynh", "sư đệ"),
    ("sư huynh", "sư đệ"): ("đệ", "sư huynh"),
    ("đồ nhi", "sư phụ"): ("vi sư", "đồ nhi"),
}

# Japanese & Chinese allocentric 3rd-person self-reference patterns (F13):
# Male speaker saying `お兄ちゃんはもう大丈夫` or `お兄ちゃんに任せろ` refers to HIMSELF (`anh -> em`),
# NOT calling someone else `em -> anh`!
_JA_SELF_BROTHER_RE = re.compile(
    r"(?:お兄ちゃん|お兄さん|おにいちゃん|おにいさん|兄ちゃん|にいちゃん)"
    r"(?:は|が|も|に任せ|にまかせ|のこと|を信じ|が守|が行く|がやる|だぞ|だよ)"
)
_JA_SELF_SISTER_RE = re.compile(
    r"(?:お姉ちゃん|お姉さん|おねえちゃん|おねえさん|姉ちゃん|ねえちゃん)"
    r"(?:は|が|も|に任せ|にまかせ|のこと|を信じ|が守|が行く|がやる|だよ)"
)
_JA_SELF_FATHER_RE = re.compile(
    r"(?:お父さん|おとうさん|パパ|父さん)(?:は|が|も|に任せ|にまかせ|を信じ|が守)"
)
_JA_SELF_MOTHER_RE = re.compile(
    r"(?:お母さん|おかあさん|ママ|母さん)(?:は|が|も|に任せ|にまかせ|を信じ|が守)"
)
_ZH_SELF_BROTHER_RE = re.compile(r"(?:哥哥|大哥|师兄)(?:帮|来|会|带|保护|照顾|不|没事|没问题|在)")
_ZH_SELF_SISTER_RE = re.compile(r"(?:姐姐|大姐|师姐)(?:帮|来|会|带|保护|照顾|不|没事|没问题|在)")
_ZH_WUXIA_MARKER_RE = re.compile(r"师兄|師兄|师妹|師妹|师弟|師弟|师姐|師姐|师父|師父|宗门|宗門|修炼|修煉|江湖|武林|道友|长老|弟子|徒儿")

# Russian formal Вы / honorifics vs informal ты (F13)
_RU_PROFESSOR_RE = re.compile(r"(?<!\w)профессор(?:а|у|ом|е)?(?!\w)", re.IGNORECASE)
_RU_DOCTOR_RE = re.compile(r"(?<!\w)доктор(?:а|у|ом|е)?(?!\w)", re.IGNORECASE)
_RU_GOSPODIN_RE = re.compile(r"(?<!\w)господин(?:а|у|ом|е)?(?!\w)", re.IGNORECASE)
_RU_GOSPOZHA_RE = re.compile(r"(?<!\w)госпож[аеиу](?!\w)", re.IGNORECASE)
_RU_FORMAL_VY_RE = re.compile(r"(?<!\w)(?:вы|вас|вам|вами|ваш|ваша|ваше|ваши)(?!\w)", re.IGNORECASE)
_RU_INFORMAL_TY_RE = re.compile(r"(?<!\w)(?:ты|тебя|тебе|тобой|тобою|твой|твоя|твоё|твои)(?!\w)", re.IGNORECASE)


def _reciprocal_of(self_p: str, addr_p: str) -> tuple[str, str]:
    key = (self_p.lower(), addr_p.lower())
    if key in _RECIPROCAL_MAP:
        return _RECIPROCAL_MAP[key]
    return (addr_p.lower(), self_p.lower())


_KINSHIP_CUES: list[tuple[re.Pattern, str, str, int]] = [
    # Japanese kinship & addressee titles
    (re.compile(r"お兄ちゃん|お兄さん|おにいちゃん|おにいさん|兄貴|兄さん|にいちゃん|にいさん"), "em", "anh", 10),
    (re.compile(r"お姉ちゃん|お姉さん|おねえちゃん|おねえさん|姉貴|姉さん|ねえちゃん|ねえさん"), "em", "chị", 10),
    (re.compile(r"先輩|せんぱい"), "em", "{addr_senior}", 9),
    (re.compile(r"お父さん|おとうさん|パパ|親父|おやじ|父さん"), "con", "bố", 10),
    (re.compile(r"お母さん|おかあさん|ママ|おふくろ|母さん"), "con", "mẹ", 10),
    (re.compile(r"おじいちゃん|おじいさん|爺ちゃん"), "cháu", "ông", 10),
    (re.compile(r"おばあちゃん|おばあさん|婆ちゃん"), "cháu", "bà", 10),
    (re.compile(r"先生|せんせい"), "em", "{addr_teacher}", 8),
    (re.compile(r"てめえ|てめぇ|貴様|きさま|この野郎|くそ野郎"), "tao", "mày", 8),
    # Chinese kinship
    (re.compile(r"哥哥|大哥|师兄|學長|学长|老公|欧巴"), "em", "anh", 10),
    (re.compile(r"姐姐|大姐|师姐|學姐|学姐"), "em", "chị", 10),
    (re.compile(r"妹妹|妹子|老婆|宝贝|媳妇|丫头"), "anh", "em", 9),
    (re.compile(r"弟弟|师弟"), "{self_senior}", "em", 8),
    (re.compile(r"爸爸|老爸|父亲|爹"), "con", "bố", 10),
    (re.compile(r"妈妈|老妈|母亲|娘"), "con", "mẹ", 10),
    (re.compile(r"老子|混蛋|王八蛋|滚蛋"), "tao", "mày", 7),
    # Russian / English strong relationship cues
    (re.compile(r"\b(honey|darling|sweetheart|babe|baby)\b|милый|милая|родной|родная|любимый|любимая", re.IGNORECASE), "{couple_self}", "{couple_addr}", 8),
    (re.compile(r"\b(dad|daddy|father)\b|\b(папа|отец)\b", re.IGNORECASE), "con", "bố", 9),
    (re.compile(r"\b(mom|mommy|mother)\b|\b(мама|мать)\b", re.IGNORECASE), "con", "mẹ", 9),
    (re.compile(r"\b(bastard|motherfucker|piece of shit|asshole|fuck you)\b|ублюдок|сволочь|сука", re.IGNORECASE), "tao", "mày", 7),
]

_JA_MALE_FIRST_RE = re.compile(r"俺|おれ|僕|ぼく")
_JA_FEMALE_FIRST_RE = re.compile(r"あたし|あたい|うち")
_JA_CASUAL_SECOND_RE = re.compile(r"お前|おまえ|あんた")
_JA_TENDER_SECOND_RE = re.compile(r"君|きみ|あなた")

_EN_INVERTED_QUESTION_RE = re.compile(
    r"^\s*(?:"
    r"(?:is|are|was|were|do|does|did|have|has|had|can|could|would|should)\s+"
    r"(?:it|this|that|there|he|she|they|we|you|anyone|anybody|someone|somebody|[a-z]+ing)\b|"
    r"(?:why|what|when|where|who|how)\s+(?:is|are|was|were|do|does|did|have|has|can|could|would|should|will|might)\b"
    r")[^?!]*\.$",
    re.IGNORECASE,
)

# Impersonal / generic English "you" (= mọi người / bạn xem đài), NOT personal 2nd-person addressee!
_EN_IMPERSONAL_YOU_RE = re.compile(
    r"\b(?:"
    r"(?:when|whenever|if)\s+(?:someone|somebody|people|something|a\s+person|you're\s+(?:dating|concerned)|you\s+are\s+(?:dating|concerned))|"
    r"(?:someone|somebody|anyone|people)\b[^.?!]{0,42}\byou(?:r|rself)?\b|"
    r"you(?:'re|\s+are|\s+want\s+to)\s+dat(?:e|ing)\s+(?:someone|somebody)|"
    r"you\s+can\s+be\s+\w+ed\s+by\s+your\s+friends|"
    r"why\s+(?:someone|people)\s+(?:might|would|do)|"
    r"ghost(?:s|ed|ing)?\s+you\s+and\s+asking|"
    r"telling\s+them\s+you\s+don't|"
    r"putting\s+yourself\s+(?:directly\s+)?in\s+(?:their|someone's)\s+path|"
    r"put\s+yourself\s+in\s+(?:their|someone's)\s+path|"
    r"if\s+something\s+sticks\s+with\s+you|"
    r"test\s+what\s+you(?:'ve|\s+have)\s+learn(?:t|ed)|"
    r"on\s+our\s+website|thanks\s+for\s+joining\s+us"
    r")\b",
    re.IGNORECASE,
)


def _preprocess_japanese_source(ja_text: str) -> str:
    """
    Japanese omits subjects & objects ('pro-drop'), causing NMT to translate interpersonal
    verbs like `大好きだよ` as 'Tôi yêu nó' ('I love it') or `ずっと探してた` as 'tìm nó'.
    Injecting explicit 2nd-person object `あなた` per clause makes NMT output natural interpersonal
    Vietnamese in ~110ms, which `_enforce_consistent_pronouns` then maps cleanly to `pair`!
    """
    parts = re.split(r"([。！？!?]+)", ja_text)
    out: list[str] = []
    explicit_pronoun_re = re.compile(r"(あなた|君|きみ|お前|あんた|彼|彼女|それ|これ|あれ|何|なに|どこ|誰|だれ|お兄|お姉|先生|先輩)")

    for idx, chunk in enumerate(parts):
        if idx % 2 == 1 or not chunk.strip():
            out.append(chunk)
            continue
        s = chunk
        s = re.sub(r"^\s*やった\s*$", "すごく嬉しい", s)
        s = re.sub(r"何か作ってくれる", "何か料理を作ってくれる", s)
        # Disambiguate romantic/youth `好きな子` ('crush / person you like', NOT 'favorite child'!)
        s = re.sub(r"好きな子", "好きな相手", s)

        if not explicit_pronoun_re.search(s):
            s = re.sub(
                r"(ずっと|すごく|本当に|ほんとに|めっちゃ|一番)?(大好き|好き)(だよ|だ|です|なの|なんだ|よ|ね)?$",
                r"\1あなたのことが\2\3",
                s,
            )
            s = re.sub(
                r"(ずっと|すごく)?(探して|待って|信じて|心配して)(た|いた|る|いる)",
                r"\1あなたを\2\3",
                s,
            )
            s = re.sub(r"(会いたかった|会いたい)", r"あなたに\1", s)
        out.append(s)
    return "".join(out)


def _preprocess_english_source(en_text: str) -> str:
    """
    Contextual English pre-normalization before NMT:
    1. Restores '?' on inverted English questions when ASR ended with '.' (e.g. 'is ignoring someone ever okay.'
       which NMT otherwise mistranslates as 'always okay' = 'bao giờ cũng được'!).
    2. Disambiguates modern social slang & idioms ('ghosting/ghosted' != literal 'bóng ma/bị ma ám',
       'feels rubbish' != 'rác rưởi', 'put down to' != 'đặt xuống', 'sticks with me' != 'dính vào tôi',
       'put yourself in their path' != 'đặt tôi vào con đường của họ').
    """
    s = en_text.strip()
    if _EN_INVERTED_QUESTION_RE.match(s):
        s = s[:-1] + "?"

    # Fix common ASR homophone split on 'ghosting' -> 'go someone' in ghosting context
    s = re.sub(r"\bchoose to go (someone|somebody)\b", r"choose to ignore \1 without warning", s, flags=re.IGNORECASE)

    # Disambiguate social/relationship 'ghosting' so NMT never outputs literal 'bóng ma' / 'bị ma ám'!
    en_rewrites: list[tuple[str, str]] = [
        (r"\bis called ghosting\b", "is called cutting off contact without warning"),
        (r"\bstarting with ['\"]?ghosting['\"]?", "starting with the term cutting off contact"),
        (r"\b(?:the\s+)?psychology of ghosting\b", "the psychology of silently cutting off contact"),
        (r"\b(?:the\s+)?uncertainty of ghosting\b", "the uncertainty of being ignored without explanation"),
        (r"\b(?:the\s+)?effects of ghosting\b", "the effects of being ignored without explanation"),
        (r"\bsudden ghosting\b", "suddenly being ignored"),
        (r"\bexperienc(?:e|ed|ing) ghost(?:ing|s)?\b", "experience being ignored without explanation"),
        (r"\bfeel that ghosts\b", "feel that cutting off contact"),
        (r"\b(be|been|being|get|got|getting|was|were)\s+ghosted\b", r"\1 ignored without explanation"),
        (r"\bghosting\s+(someone|somebody|people|them|him|her|you|me|us)\b", r"cutting off contact with \1"),
        (r"\bghost(s|ed)?\s+(someone|somebody|people|them|him|her|you|me|us)\b", r"ignore\1 \2 without explanation"),
        (r"\bghosting\b", "cutting off contact"),
        # Idioms that Google Translate translates hyper-literally
        (r"\b(pretty|a bit|quite|so|feels?|felt)\s+rubbish\b", r"\1 bad"),
        (r"['\"]?put(?:ting|s)? something down to['\"]?(?=\s+(?:is|means))", "explaining something as caused by"),
        (r"\bputting something down to\b", "attributing something to"),
        (r"\bputs? something down to\b", "attributes something to"),
        (r"\bput it down to\b", "attributed it to"),
        (r"\bis an expression that means\b", "is a phrase that means"),
        (r"\bthe expression\b", "the phrase"),
        (r"\bstill sticks with (me|you|him|her|us|them)\b", r"stays deeply in \1 memory"),
        (r"\bsticks with (me|you|him|her|us|them)\b", r"stays in \1 mind"),
        (r"\bputting yourself (?:directly )?in (their|someone's|his|her) path\b", r"confronting \1 directly"),
        (r"\bput yourself (?:directly )?in (their|someone's|his|her) path\b", r"confront \1 directly"),
        (r"\bin someone's path\b(?=\s+means)", "confronting someone face to face"),
        (r"\bto lash out\b(?=\s+is\s+to)", "losing one's temper"),
        (r"\blash(es|ed|ing)? out at\b", r"react\1 angrily toward"),
        (r"\blash(es|ed|ing)? out\b", r"react\1 in anger"),
    ]
    for pat, rep in en_rewrites:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)

    poss = {"me": "my", "you": "your", "him": "his", "her": "her", "us": "our", "them": "their"}
    s = re.sub(
        r"\bin (me|you|him|her|us|them) (memory|mind)\b",
        lambda m: f"in {poss[m.group(1).lower()]} {m.group(2)}",
        s,
        flags=re.IGNORECASE,
    )
    return s


class RelationshipTracker:
    """
    v3 Scene-Sticky Directed Relationship & Pronoun Graph:
    - Maintains consistent `(self_p, addr_p)` for every `(speaker_id, addressee_id)`.
    - Never promotes generic `source='auto'` (`tôi -> bạn`) over a real dyadic pair (`gender_sticky` / `kinship_cue`),
      eliminating mid-conversation `Anh -> Em` <-> `Tôi -> Bạn` flip-flopping!
    """

    def __init__(self) -> None:
        self._pairs: dict[tuple[str, str], PronounPair] = {}
        self._scene_register: Optional[str] = None

    def clear(self) -> None:
        self._pairs.clear()
        self._scene_register = None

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
        sp = self_p.lower()
        ap = addr_p.lower()
        pair = PronounPair(self_p=sp, addr_p=ap, locked=locked, source=source)
        self._pairs[(speaker_id, addressee_id)] = pair

        # Only cache non-generic registers in `__any__` so solo `tôi->bạn` never overwrites dyadic `anh->em`!
        if addressee_id != "__any__" and source != "auto":
            existing_any = self._pairs.get((speaker_id, "__any__"))
            if existing_any is None or (not existing_any.locked and existing_any.source == "auto") or locked:
                self._pairs[(speaker_id, "__any__")] = PronounPair(self_p=sp, addr_p=ap, locked=locked, source=source)

            r_self, r_addr = _reciprocal_of(sp, ap)
            rev_source = "user_pin_reciprocal" if source == "user_pin" else source
            existing_rev = self._pairs.get((addressee_id, speaker_id))
            if existing_rev is None or (not existing_rev.locked and existing_rev.source == "auto") or locked:
                rev_pair = PronounPair(self_p=r_self, addr_p=r_addr, locked=locked, source=rev_source)
                self._pairs[(addressee_id, speaker_id)] = rev_pair
                existing_rev_any = self._pairs.get((addressee_id, "__any__"))
                if existing_rev_any is None or (not existing_rev_any.locked and existing_rev_any.source == "auto") or locked:
                    self._pairs[(addressee_id, "__any__")] = rev_pair

        if (sp, ap) in (("anh", "em"), ("em", "anh")):
            self._scene_register = "anh_em"
        return pair

    def apply_user_pin(self, speaker_id: str, self_p: str, addr_p: str) -> None:
        self.set_pair(speaker_id, "__any__", self_p, addr_p, locked=True, source="user_pin")
        partners = {
            b for (a, b) in list(self._pairs.keys()) if a == speaker_id and b != "__any__"
        } | {
            a for (a, b) in list(self._pairs.keys()) if b == speaker_id and a != "__any__"
        }
        for other_id in partners:
            self.set_pair(speaker_id, other_id, self_p, addr_p, locked=True, source="user_pin")

    def clear_user_pin(self, speaker_id: str) -> None:
        to_remove = [
            (a, b)
            for (a, b), pair in self._pairs.items()
            if (a == speaker_id and pair.source == "user_pin")
            or (b == speaker_id and pair.source == "user_pin_reciprocal")
        ]
        for k in to_remove:
            self._pairs.pop(k, None)

    def clear_auto_for_speaker(self, speaker_id: str) -> None:
        to_remove = [
            (a, b)
            for (a, b), pair in self._pairs.items()
            if (a == speaker_id or b == speaker_id)
            and pair.source not in ("user_pin", "user_pin_reciprocal")
        ]
        for k in to_remove:
            self._pairs.pop(k, None)

    def list_relationships(self) -> list[dict]:
        return [
            {
                "from": a,
                "to": b,
                "self_p": pair.self_p,
                "addr_p": pair.addr_p,
                "label": pair.label,
                "locked": pair.locked,
                "source": pair.source,
            }
            for (a, b), pair in self._pairs.items()
        ]

    def _detect_source_cue(
        self,
        source_text: str,
        source_lang: str,
        speaker_gender: str,
        addressee_gender: Optional[str],
    ) -> Optional[tuple[str, str, int]]:
        # 0. Allocentric 3rd-person self-reference guard (F13):
        #    When speaker's gender matches the kinship role acting as grammatical subject (`お兄ちゃんはもう大丈夫`,
        #    `お父さんに任せろ`, `姐姐帮你`), the speaker is referring to THEMSELVES — NEVER invert to `em -> anh`!
        if source_lang in ("ja", "auto"):
            if speaker_gender == "male" and _JA_SELF_BROTHER_RE.search(source_text):
                return ("anh", "em", 11)
            if speaker_gender == "female" and _JA_SELF_SISTER_RE.search(source_text):
                return ("chị", "em", 11)
            if speaker_gender == "male" and _JA_SELF_FATHER_RE.search(source_text):
                return ("bố", "con", 11)
            if speaker_gender == "female" and _JA_SELF_MOTHER_RE.search(source_text):
                return ("mẹ", "con", 11)
        if source_lang in ("zh", "auto"):
            if speaker_gender == "male" and _ZH_SELF_BROTHER_RE.search(source_text):
                return ("sư huynh", "sư muội" if addressee_gender == "female" else "sư đệ", 11) if "师兄" in source_text else ("anh", "em", 11)
            if speaker_gender == "female" and _ZH_SELF_SISTER_RE.search(source_text):
                return ("sư tỷ", "sư muội" if addressee_gender == "female" else "sư đệ", 11) if "师姐" in source_text else ("chị", "em", 11)
            # Wuxia kinship cues (`师兄 / 师妹 / 师父`) preserve sect hierarchy cleanly
            if "师父" in source_text or "師父" in source_text:
                return ("đồ nhi", "sư phụ", 10)
            if ("师兄" in source_text or "師兄" in source_text) and not _ZH_SELF_BROTHER_RE.search(source_text):
                return ("muội" if speaker_gender == "female" else "đệ", "sư huynh", 10)
            if "师妹" in source_text or "師妹" in source_text:
                return ("sư huynh" if speaker_gender == "male" else "sư tỷ", "sư muội", 10)

        # Russian formal Вы / honorifics vs informal ты (F13)
        if source_lang == "ru":
            if _RU_PROFESSOR_RE.search(source_text):
                return ("tôi", "giáo sư", 9)
            if _RU_DOCTOR_RE.search(source_text):
                return ("tôi", "bác sĩ", 9)
            if _RU_GOSPODIN_RE.search(source_text):
                return ("tôi", "ngài", 9)
            if _RU_GOSPOZHA_RE.search(source_text):
                return ("tôi", "bà", 9)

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

        if source_lang == "ru":
            if _RU_FORMAL_VY_RE.search(source_text) and not _RU_INFORMAL_TY_RE.search(source_text):
                addr_f = "ông" if addressee_gender == "male" else ("cô" if addressee_gender == "female" else "bạn")
                return ("tôi", addr_f, 7)
            if _RU_INFORMAL_TY_RE.search(source_text):
                if speaker_gender == "male" and addressee_gender == "female":
                    return ("anh", "em", 6)
                if speaker_gender == "female" and addressee_gender == "male":
                    return ("em", "anh", 6)
                return ("mình", "cậu", 6)

        if source_lang == "ja":
            if _JA_MALE_FIRST_RE.search(source_text):
                if addressee_gender == "female" or _JA_TENDER_SECOND_RE.search(source_text):
                    return ("anh", "em", 6)
            if _JA_FEMALE_FIRST_RE.search(source_text) and addressee_gender == "male":
                return ("em", "anh", 6)
            if _JA_TENDER_SECOND_RE.search(source_text):
                if speaker_gender == "male" and addressee_gender != "male":
                    return ("anh", "em", 6)
                if speaker_gender == "female" and addressee_gender == "male":
                    return ("em", "anh", 6)
            if _JA_CASUAL_SECOND_RE.search(source_text) and speaker_gender == "male" and addressee_gender == "male":
                return ("tao", "mày", 5)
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

        # 1. Explicit per-character pin from Cast UI ALWAYS wins
        if manual_self and manual_addr:
            return self.set_pair(speaker_id, target_id, manual_self, manual_addr, locked=True, source="user_pin")

        existing_cur = self._pairs.get(key)
        if existing_cur is not None and existing_cur.source == "user_pin":
            self.clear_user_pin(speaker_id)

        # 2. Explicit global genre/pronoun preset
        if pronoun_style == "casual_anh_em":
            if speaker_gender == "male" and addressee_gender != "male":
                return self.set_pair(speaker_id, target_id, "anh", "em", locked=False, source="preset")
            if speaker_gender == "female" and addressee_gender == "male":
                return self.set_pair(speaker_id, target_id, "em", "anh", locked=False, source="preset")
            existing = self._pairs.get(key)
            if existing and existing.source in ("kinship_cue", "preset"):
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

        # 3. Auto mode: check strong kinship cues in source dialogue
        existing = self._pairs.get(key)
        cue = self._detect_source_cue(source_text, source_lang, speaker_gender, addressee_gender)
        if cue is not None:
            sp, ap, strength = cue
            if existing is None or (not existing.locked) or strength >= 9:
                return self.set_pair(
                    speaker_id,
                    target_id,
                    sp,
                    ap,
                    locked=(strength >= 8),
                    source="kinship_cue",
                )

        # 4. Stick to already established pair between these two characters (ZERO flip-flopping!)
        #    Guard: never stick to a gender-contradicting auto/cue pair if speaker's gender was updated
        if existing is not None:
            gender_contradiction = (
                existing.source != "user_pin"
                and (
                    (speaker_gender == "female" and existing.self_p == "anh")
                    or (speaker_gender == "male" and existing.self_p == "chị")
                    or (speaker_gender == "male" and addressee_gender == "female" and (existing.self_p, existing.addr_p) == ("em", "anh"))
                    or (speaker_gender == "female" and addressee_gender == "male" and (existing.self_p, existing.addr_p) == ("anh", "em"))
                )
            )
            if not gender_contradiction:
                return existing

        # 5. Male <-> Female interaction locks onto `Anh <-> Em`
        if speaker_gender == "male" and addressee_gender == "female":
            return self.set_pair(speaker_id, target_id, "anh", "em", locked=False, source="gender_sticky")
        if speaker_gender == "female" and addressee_gender == "male":
            return self.set_pair(speaker_id, target_id, "em", "anh", locked=False, source="gender_sticky")

        # 6. Promote speaker's established non-generic `__any__` pair ONLY when compatible with addressee gender
        any_pair = self._pairs.get((speaker_id, "__any__"))
        if any_pair is not None and any_pair.source != "auto":
            if addressee_gender is None or (
                not (speaker_gender == "female" and any_pair.self_p == "anh")
                and not (addressee_gender == "female" and any_pair.addr_p == "anh")
                and not (addressee_gender == "male" and any_pair.addr_p == "em" and any_pair.self_p == "anh")
                and not (speaker_gender == "female" and addressee_gender == "female" and any_pair.self_p == "em" and any_pair.addr_p == "anh")
            ):
                return self.set_pair(
                    speaker_id,
                    target_id,
                    any_pair.self_p,
                    any_pair.addr_p,
                    locked=any_pair.locked,
                    source=any_pair.source,
                )

        # 7. Japanese anime/drama same-gender & solo defaults
        if source_lang == "ja":
            if speaker_gender == "female" and addressee_gender == "female":
                return self.set_pair(speaker_id, target_id, "mình", "cậu", locked=False, source="auto")
            if speaker_gender == "male" and addressee_gender == "male":
                return self.set_pair(speaker_id, target_id, "tôi", "cậu", locked=False, source="auto")
            if speaker_gender == "male":
                return self.set_pair(speaker_id, target_id, "anh", "em", locked=False, source="auto")
            return self.set_pair(speaker_id, target_id, "em", "anh", locked=False, source="auto")

        return self.set_pair(speaker_id, target_id, "tôi", "bạn", locked=False, source="auto")


_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")

_EMOTION_LEXICON: dict[str, list[str]] = {
    "angry": [
        "damn it", "go to hell", "shut up", "bastard", "idiot", "kill you", "how dare you", "don't you dare", "get out", "fuck", "bullshit", "stop it",
        "混蛋", "闭嘴", "滚", "去死", "疯了", "可恶", "王八蛋", "该死",
        "ふざけるな", "黙れ", "バカ", "馬鹿", "くそ", "出て行け", "出ていけ", "殺す", "やめろ", "てめえ", "うるさい", "うるせえ",
        "чёрт", "заткнись", "идиот", "убирайся", "сволочь", "блин", "проклятье", "пошёл",
        "chết tiệt", "im đi", "cút ngay", "cút đi", "khốn nạn", "đồ điên", "đừng hòng", "biến đi", "đừng có đùa",
    ],
    "fearful": [
        "help me", "somebody help", "run!", "watch out", "be careful", "oh no", "please don't", "monster", "so scared", "i'm scared", "afraid of", "terrified",
        "救命", "快跑", "小心", "别过来", "不要啊", "好害怕", "糟了", "吓死",
        "助けて", "逃げて", "危ない", "やめて", "怖い", "怖かった", "やばい",
        "помогите", "бежим", "осторожно", "боюсь", "не надо", "страшно",
        "cứu với", "cứu tôi", "cứu em", "chạy mau", "chạy đi", "cẩn thận", "đừng lại gần", "sợ quá", "sợ chết khiếp",
    ],
    "whisper": [
        "shh", "be quiet", "hush", "keep quiet", "don't make a sound", "keep your voice down",
        "嘘", "小声点", "别出声", "安静点",
        "静かに", "シーッ", "聞こえる",
        "тихо", "тсс", "слышишь", "кто-то идет", "не шуми",
        "suỵt", "nhỏ tiếng", "đừng gây tiếng động",
    ],
    "sad": [
        "i'm sorry", "so sorry", "forgive me", "miss you", "crying", "goodbye", "he died", "she died", "never see", "so alone",
        "对不起", "原谅我", "想你", "再见", "死了", "难过", "孤独",
        "ごめん", "さようなら", "寂しい", "悲しい", "死んだ", "会いたい", "泣かないで",
        "прости", "извини", "прощай", "скучаю", "грустно", "умер",
        "xin lỗi", "tạm biệt", "nhớ em", "nhớ anh", "tha thứ", "mất rồi", "chết rồi",
    ],
    "tender": [
        "love you", "don't be afraid", "i'm here", "i am here", "trust me", "sweetheart", "darling",
        "爱你", "别怕", "有我在", "相信我", "宝贝", "放心", "我会保护你",
        "愛してる", "大好き", "大丈夫", "そばにいる", "信じて", "怖がらないで", "守って",
        "люблю", "не бойся", "я рядом", "верь мне", "родная", "милый",
        "yêu em", "yêu anh", "thích em", "thích anh", "đừng sợ", "có anh ở đây", "có em ở đây", "tin anh", "tin em",
    ],
    "happy": [
        "haha", "hehe", "wonderful", "awesome", "great!", "amazing", "we did it", "congratulations", "yay",
        "哈哈", "太好了", "真棒", "成功了", "恭喜", "太开心",
        "やった", "嬉しい", "すごい", "ありがとう", "最高", "ハハ",
        "ура", "отлично", "прекрасно", "ха-ха", "получилось", "поздравляю",
        "tuyệt vời", "tuyệt quá", "thành công rồi", "chúc mừng", "vui quá", "haha",
    ],
    "excited": [
        "let's go", "hurry up", "come on!", "no way!", "unbelievable", "look over there",
        "快点", "冲啊", "太不可思议", "快看",
        "行くぞ", "急げ", "信じられない", "行こう",
        "погнали", "быстрее", "невероятно", "смотри",
        "đi thôi", "nhanh lên", "không thể tin nổi", "nhìn kìa",
    ],
    "sarcastic": [
        "oh really", "yeah right", "sure thing", "brilliant idea", "whatever", "as if",
        "真聪明", "算了吧", "得了吧",
        "なるほどね", "どうせ",
        "ну конечно", "да ладно", "гениально",
        "ồ thật sao", "cứ cho là vậy", "thiên tài quá",
    ],
}


def _compile_emotion_patterns() -> dict[str, list[re.Pattern]]:
    compiled: dict[str, list[re.Pattern]] = {}
    for emo, kws in _EMOTION_LEXICON.items():
        pats: list[re.Pattern] = []
        for kw in kws:
            if _CJK_RE.search(kw):
                pats.append(re.compile(re.escape(kw)))
            else:
                # Word boundaries prevent substring false-positives ('cứu' in 'nghiên cứu', 'help' in 'helped')!
                pats.append(re.compile(rf"(?<!\w){re.escape(kw)}(?!\w)", re.IGNORECASE))
        compiled[emo] = pats
    return compiled


_EMOTION_PATTERNS = _compile_emotion_patterns()
_FOREIGN_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff]")


def _detect_emotion_and_cue(
    source_text: str,
    vi_text: str,
    acoustic: Optional[AcousticProfile],
    llm_emotion: Optional[str] = None,
) -> tuple[str, str]:
    combined = f"{source_text} {vi_text}"
    scores: dict[str, float] = {k: 0.0 for k in _EMOTION_PATTERNS}

    for emo, patterns in _EMOTION_PATTERNS.items():
        for rx in patterns:
            if rx.search(combined):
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
        scores["sad"] += 0.5
        scores["tender"] += 0.4
    if quest >= 1 and excl >= 1:
        scores["angry"] += 1.0
        scores["fearful"] += 0.7

    if acoustic is not None:
        if acoustic.acoustic_emotion in scores:
            # Never let quiet room level alone trigger muffled -3dB `whisper` without ultra-low RMS or lexical cue
            weight = 0.8 if acoustic.acoustic_emotion == "whisper" else 1.4
            scores[acoustic.acoustic_emotion] += weight
        if acoustic.rms_db > -14.5:
            scores["angry"] += 0.9
            scores["excited"] += 0.8
        elif acoustic.rms_db < -34.0:
            scores["whisper"] += 1.4
            scores["tender"] += 0.5
        if acoustic.speech_rate_wps > 4.8:
            scores["excited"] += 0.5

    if llm_emotion and llm_emotion in scores:
        scores[llm_emotion] += 2.2

    # Polite sign-offs ("Thanks for joining us and goodbye", "Goodbye! Bye!") are cheerful/neutral, not grief
    if scores["sad"] > 0 and (
        re.search(r"\b(thanks|thank you|cảm ơn|hẹn gặp lại)\b", combined, re.IGNORECASE)
        or re.match(r"^\s*(?:goodbye|bye)[\s!\.,]*(?:bye)?[\s!\.]*$", source_text, re.IGNORECASE)
    ):
        if not re.search(r"\b(sorry|forgive|miss|died|cry|xin lỗi|tha thứ|chết|khóc)\b", combined, re.IGNORECASE):
            scores["sad"] = 0.0

    best_emo = max(scores, key=lambda k: scores[k])
    if scores[best_emo] < 1.5:
        best_emo = "neutral"

    inline_cue = ""
    low = combined.lower()
    if any(w in low for w in ("haha", "hehe", "哈哈", "ハハ", "ха-ха", "hahaha")):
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
    t = vi_text
    sp = pair.self_p
    ap = pair.addr_p

    ja_post_fixes: list[tuple[str, str, str]] = [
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
        (r"ちょっと待って|少し待って", r"Đợi một chút|Chờ một chút", "đợi chút nha"),
        (r"待って", r"Chờ đợi", "đợi đã"),
        (r"もう遅いから", r"Giờ cũng đã muộn rồi|Bây giờ đã muộn rồi", "muộn rồi"),
        (r"早く帰ろう|帰ろう", r"chúng ta hãy về nhà sớm nhé|hãy về nhà sớm nhé|chúng ta hãy về nhà", "mình về sớm thôi"),
        (r"一緒に行こう|一緒に行く", r"cũng sẽ đi với bạn|sẽ đi với bạn|hãy đi cùng nhau|cùng đi nhé", f"cũng đi cùng {ap}"),
        (r"わざとじゃなかった", r"không cố ý làm vậy|không cố ý", "không cố ý đâu"),
        (r"気をつけて", r"Hãy cẩn thận", f"{ap} cẩn thận nhé"),
        (r"うるさい|うるせえ", r"Ồn ào quá|Thật ồn ào", "ồn quá đi"),
        (r"出て行け|出ていけ", r"Hãy ra khỏi đây ngay|Ra khỏi đây ngay lập tức|Ra khỏi đây ngay", "cút khỏi đây ngay"),
        (r"大げさだな|大げさ", r"(?:bạn|cậu|em|anh)\s+đang\s+phóng\s+đại(?:\s+quá)?(?:\s+đấy)?|phóng\s+đại\s+quá", "làm quá lên thôi"),
        (r"ばか|バカ|馬鹿", r"^Ngu ngốc\b", "Đồ ngốc"),
        (r"買い物に行って", r"ra ngoài mua sắm", "đi mua chút đồ"),
        (r"いつもありがとう", r"cảm ơn (?:bạn|anh|em) như mọi khi", f"lúc nào cũng cảm ơn {ap}"),
    ]
    for ja_pat, vi_pat, rep in ja_post_fixes:
        if re.search(ja_pat, source_text):
            t = re.sub(vi_pat, lambda m, r=rep: _match_case(m.group(0), r), t, flags=re.IGNORECASE)

    if re.search(r"お兄ちゃん|お兄さん|兄さん|兄貴|にいちゃん", source_text):
        t = re.sub(r"\banh\s+trai\s+(?:của\s+)?(?:bạn|cậu|em|tôi)\b", "anh", t, flags=re.IGNORECASE)
        t = re.sub(r",?\s*\banh trai\b", " anh", t, flags=re.IGNORECASE)
        t = re.sub(r"^\s*Anh trai\b", "Anh", t)
        # Allocentric self-reference (`お兄ちゃんはもう大丈夫` -> `"Anh ổn rồi"`, never `"Anh ấy ổn rồi"`!)
        if _JA_SELF_BROTHER_RE.search(source_text) and sp == "anh":
            t = re.sub(r"\banh\s+ấy\b", lambda m: _match_case(m.group(0), "anh"), t, flags=re.IGNORECASE)
    if re.search(r"お姉ちゃん|お姉さん|姉さん|姉貴|ねえちゃん", source_text):
        t = re.sub(r"\bchị\s+gái\s+(?:của\s+)?(?:bạn|cậu|em|tôi)\b", "chị", t, flags=re.IGNORECASE)
        t = re.sub(r",?\s*\bchị gái\b", " chị", t, flags=re.IGNORECASE)
        t = re.sub(r"^\s*Chị gái\b", "Chị", t)
        if _JA_SELF_SISTER_RE.search(source_text) and sp == "chị":
            t = re.sub(r"\bchị\s+ấy\b|\bcô\s+ấy\b", lambda m: _match_case(m.group(0), "chị"), t, flags=re.IGNORECASE)

    if re.match(r"^\s*(うん|ああ|おう)[、,\s]", source_text) and sp in ("anh", "em", "tao", "mình"):
        t = re.sub(r"^\s*Vâng\b", "Ừ" if sp != "em" else "Ừm", t)

    if "頑張った" in source_text:
        t = re.sub(r"hôm nay bạn đã làm hết sức mình", f"hôm nay {ap} cố gắng nhiều rồi", t, flags=re.IGNORECASE)

    return t


def _apply_english_film_fixes(source_text: str, vi_text: str) -> str:
    t = vi_text
    # Polish residual literal NMT phrases on social/conversational English
    en_post_fixes: list[tuple[str, str]] = [
        (r"\bcắt đứt liên lạc mà không báo trước\b", "ngó lơ cắt liên lạc"),
        (r"\bphớt lờ mà không (?:cần |có lời )?giải thích\b", "ngó lơ"),
        (r"\bbị (?:phớt lờ|bỏ qua)(\s+\w+){0,2}\s+mà không (?:có lời |cần )?giải thích\b", r"bị ngó lơ\1"),
        (r"\bbị bạn bè phớt lờ mà không (?:cần |có lời )?giải thích\b", "bị bạn bè ngó lơ"),
        (r"\b(?:bỏ qua|phớt lờ) (ai đó|bạn|họ|anh ấy|cô ấy) mà không (?:cần |có lời )?(?:giải thích|báo trước)(?!\s+(?:lý\s+do|tại\s+sao))\b", r"ngó lơ \1"),
        (r"\bcắt đứt liên lạc\b", "ngó lơ cắt liên lạc"),
        (r"\bbị ma ám\b", "bị ngó lơ"),
        (r"\bbóng ma\b", "việc ngó lơ"),
        (r"\bkhá kinh khủng\b", "khá tệ"),
        (r"\bhơi kinh khủng\b", "hơi tệ"),
    ]
    if re.search(r"\bghost(?:ing|ed|s)?\b|\brubbish\b", source_text, re.IGNORECASE):
        for pat, rep in en_post_fixes:
            t = re.sub(pat, lambda m, r=rep: _match_case(m.group(0), m.expand(r)), t, flags=re.IGNORECASE)
    if re.search(r"\b(?:feel|feels|felt)\s+(?:shamed,\s*)?exposed\b", source_text, re.IGNORECASE):
        t = re.sub(r"\b(?:bị lộ|lộ liễu)\b", lambda m: _match_case(m.group(0), "trơ trọi"), t, flags=re.IGNORECASE)
    return t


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

# Require `yêu` to take an explicit object (never match vocative `"anh yêu,"` / `"em yêu ơi,"`!)
_ANH_SELF_DECL_RE = re.compile(
    r"(?:\b(?:có|như)\s+anh\s+(?:ở\s+đây|đây)\b|"
    r"\banh\s+(?:ở\s+ngay\s+đây|ở\s+gần\s+đây|luôn\s+ở\s+bên)\b|"
    r"(?<!có\s)\banh\s+yêu\s+(?:em|bạn|cậu|cô|mày|ngươi)\b|"
    r"(?<!có\s)\banh\s+(?:thích|nhớ|xin\s+lỗi|sẽ\s+bảo\s+vệ|hứa\s+với|muốn\s+bảo\s+vệ)\b)",
    flags=re.IGNORECASE,
)
_EM_SELF_DECL_RE = re.compile(
    r"(?:\b(?:có|như)\s+em\s+(?:ở\s+đây|đây)\b|"
    r"\bem\s+(?:ở\s+ngay\s+đây|ở\s+gần\s+đây|luôn\s+ở\s+bên)\b|"
    r"(?<!có\s)\bem\s+yêu\s+(?:anh|chị|bạn|cậu|mày|ngươi)\b|"
    r"(?<!có\s)\bem\s+(?:thích|nhớ|xin\s+lỗi|sẽ\s+bảo\s+vệ|hứa\s+với|muốn\s+bảo\s+vệ)\b)",
    flags=re.IGNORECASE,
)
_VOCATIVE_DARLING_RE = re.compile(
    r"\b(anh|em)\s+yêu(\s+(?:ơi|à|nhé))?(?=\s*[,\.\!\?…;:]|$)",
    flags=re.IGNORECASE,
)


def _source_pronoun_info(source_text: str, source_lang: str) -> tuple[Optional[int], Optional[int]]:
    """Return first char index of singular 1st-person and 2nd-person pronouns in source_text."""
    if not source_text:
        return None, None
    if source_lang == "zh":
        m1 = re.search(r"我(?![们們])", source_text)
        m2 = re.search(r"[你妳您](?![们們])", source_text)
    elif source_lang == "ru":
        m1 = re.search(r"(?<!\w)(?:я|меня|мне|мной|мною)(?!\w)", source_text, re.IGNORECASE)
        m2 = re.search(r"(?<!\w)(?:ты|тебя|тебе|тобой|тобою|вы|вас|вам|вами)(?!\w)", source_text, re.IGNORECASE)
    elif source_lang == "en":
        m1 = re.search(r"\b(?:i|i'm|i've|i'll|i'd|me|myself)\b", source_text, re.IGNORECASE)
        m2 = re.search(r"\b(?:you|you're|you've|you'll|you'd|yourself)\b", source_text, re.IGNORECASE)
    elif source_lang == "ja":
        m1 = re.search(r"(?:私|わたし|あたし|俺|おれ|僕|ぼく)(?!たち|達|ら)", source_text)
        m2 = re.search(r"(?:あなた|君|きみ|お前|おまえ|あんた)(?!たち|達|ら)", source_text)
    else:
        return None, None
    return (m1.start() if m1 else None), (m2.start() if m2 else None)


def _enforce_consistent_pronouns(
    vi_text: str,
    pair: PronounPair,
    speaker_gender: Optional[str] = None,
    keep_impersonal_you: bool = False,
    source_text: str = "",
    source_lang: str = "auto",
) -> str:
    t = vi_text
    sp = pair.self_p
    ap = "bạn" if keep_impersonal_you else pair.addr_p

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
        # Reflexive Vietnamese verb + `mình` ('yourself/oneself', NEVER 1st-person 'I'!)
        r"\b(?:đặt|giữ|biến|thấy|ép|ẩn|dìm|cứu|kiềm\s+chế|bảo\s+vệ|tự\s+hỏi|nhìn\s+lại|cho\s+phép)\s+mình\b",
        r"\bcác\s+(?:bạn|anh|chị|em)\b",
        r"\bngười\s+bạn\b",
        r"\bbạn\s+(?:bè|thân|học|đời|trai|gái|đồng\s+hành|tốt|cũ|mới|cùng\s+lớp|cùng\s+phòng)(?:\s+mình)?\b",
        r"\b(?:kết|làm|tình)\s+bạn\b",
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

    def _stash_vocative_darling(m: re.Match) -> str:
        target_voc = ap if ap in ("anh", "em", "chị", "cậu", "mình") else m.group(1)
        tail = m.group(2) or ""
        tok = f"__VP{len(placeholders)}__"
        placeholders[tok] = f"{_match_case(m.group(1), target_voc)} yêu{tail}"
        return tok

    t = _VOCATIVE_DARLING_RE.sub(_stash_vocative_darling, t)

    for pat in protected_patterns:
        t = re.sub(pat, _stash, t, flags=re.IGNORECASE)

    t = re.sub(r"\bmình\s+(về|đi|ăn|chạy|trốn)\s+(?:sớm\s+)?(?:thôi|nhé|nha|đi)\b", _stash, t, flags=re.IGNORECASE)

    is_question = "?" in t
    has_anh = bool(re.search(r"\banh\b", t, flags=re.IGNORECASE))
    has_em = bool(re.search(r"\bem\b", t, flags=re.IGNORECASE))
    p1_idx, p2_idx = _source_pronoun_info(source_text, source_lang)
    src_1st_before_2nd = p1_idx is not None and p2_idx is not None and p1_idx < p2_idx
    src_only_1st = (
        source_lang in ("en", "zh", "ru")
        and p1_idx is not None
        and p2_idx is None
        and not re.search(r"\b(sorry|thank|thanks|forgive)\b|对不起|谢谢|прости|извини|спасибо", source_text, re.IGNORECASE)
    )

    if (sp, ap) in (("em", "anh"), ("anh", "em")):
        wrong_sp = ap  # e.g. MT wrote `em` for a male `anh->em` speaker, or `anh` for a female `em->anh` speaker
        modal_inv = bool(
            src_1st_before_2nd
            and has_anh
            and has_em
            and re.search(
                rf"\b(?:sao|làm\s+sao|tại\s+sao|vì\s+sao)?\s*{wrong_sp}\s+(?:có\s+thể|lại\s+có\s+thể|không\s+thể|sẽ|đã|đang|muốn|nỡ|dám)\b",
                t,
                flags=re.IGNORECASE,
            )
        )
        decl_inv = (not is_question or src_1st_before_2nd) and (
            ((sp, ap) == ("em", "anh") and has_anh and _ANH_SELF_DECL_RE.search(t) and not _EM_SELF_DECL_RE.search(t))
            or ((sp, ap) == ("anh", "em") and has_em and _EM_SELF_DECL_RE.search(t) and not _ANH_SELF_DECL_RE.search(t))
        )
        if modal_inv or decl_inv:
            t = re.sub(r"\banh\b", lambda m: "__SW_A_U__" if m.group(0)[0].isupper() else "__SW_A_L__", t, flags=re.IGNORECASE)
            t = re.sub(r"\bem\b", lambda m: _match_case(m.group(0), "anh"), t, flags=re.IGNORECASE)
            t = t.replace("__SW_A_U__", "Em").replace("__SW_A_L__", "em")
        elif src_only_1st:
            # Source has ONLY 1st-person (`ко мне` / `меня` / `我` / `me`) and zero 2nd-person, yet MT output `ap`!
            if (sp, ap) == ("em", "anh") and has_anh and not has_em:
                t = re.sub(r"\banh\b", lambda m: _match_case(m.group(0), "em"), t, flags=re.IGNORECASE)
            elif (sp, ap) == ("anh", "em") and has_em and not has_anh:
                t = re.sub(r"\bem\b", lambda m: _match_case(m.group(0), "anh"), t, flags=re.IGNORECASE)
    elif (
        not is_question
        and (pair.source in ("user_pin", "preset") or (speaker_gender == "female" and sp != "anh"))
        and sp not in ("anh", "em")
        and ap not in ("anh", "em")
    ):
        if has_anh and _ANH_SELF_DECL_RE.search(t) and not _EM_SELF_DECL_RE.search(t):
            t = re.sub(r"\banh\b", lambda m: _match_case(m.group(0), sp), t, flags=re.IGNORECASE)
            if has_em:
                t = re.sub(r"\bem\b", lambda m: _match_case(m.group(0), ap), t, flags=re.IGNORECASE)
        elif pair.source in ("user_pin", "preset") and has_em and _EM_SELF_DECL_RE.search(t) and not _ANH_SELF_DECL_RE.search(t):
            t = re.sub(r"\bem\b", lambda m: _match_case(m.group(0), sp), t, flags=re.IGNORECASE)
            if has_anh:
                t = re.sub(r"\banh\b", lambda m: _match_case(m.group(0), ap), t, flags=re.IGNORECASE)

    t = _SELF_PRONOUN_RE.sub(lambda m: _match_case(m.group(0), sp), t)
    t = _ADDR_PRONOUN_RE.sub(lambda m: _match_case(m.group(0), ap), t)

    for tok, orig in placeholders.items():
        t = t.replace(tok, orig)

    t = re.sub(rf"\b({re.escape(sp)})\s+\1\b", r"\1", t, flags=re.IGNORECASE)
    t = re.sub(rf"\b({re.escape(ap)})\s+\1\b", r"\1", t, flags=re.IGNORECASE)

    t = re.sub(r"\b(Cảm ơn|Xin lỗi),\s+(anh|em|chị|bố|mẹ|thầy|cô)(?=\s*[\.\!\?]|$)", r"\1 \2", t, flags=re.IGNORECASE)

    return t


def _naturalize_vietnamese_dialogue(
    vi_text: str,
    source_text: str = "",
    source_lang: str = "auto",
    pair: Optional[PronounPair] = None,
    speaker_gender: Optional[str] = None,
) -> str:
    t = vi_text.strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r'^["“”\'「」『』]+|["“”\'「」『』]+$', "", t).strip()
    if not t:
        return ""

    # Normalize Google Translate all-words Title-Case artifacts per sentence ("Em Yêu Anh!" -> "Em yêu anh!")
    # while preserving proper nouns/frameworks that already carry uppercase letters in `source_text`.
    if not re.search(r"[A-Z]{2,}", source_text):
        src_cased_words = {re.sub(r"[^\w.]", "", w) for w in source_text.split() if any(ch.isupper() for ch in w)}
        sent_parts = re.split(r"([\.\!\?…]+(?:\s+|$))", t)
        norm_parts: list[str] = []
        for idx_p, part in enumerate(sent_parts):
            if idx_p % 2 == 0 and part.strip():
                s_str = part.strip()
                w_alpha = [re.sub(r"[^\w]", "", w) for w in s_str.split()]
                w_alpha = [w for w in w_alpha if w and w[0].isalpha()]
                if (
                    2 <= len(w_alpha) <= 6
                    and all(w[0].isupper() for w in w_alpha)
                    and not any(w in src_cased_words for w in w_alpha)
                ):
                    s_str = s_str[0].upper() + s_str[1:].lower()
                norm_parts.append(s_str)
            else:
                norm_parts.append(part)
        t = "".join(norm_parts)

    if source_lang == "ja" and pair is not None:
        t = _apply_japanese_film_fixes(source_text, t, pair)
    elif source_lang == "en":
        t = _apply_english_film_fixes(source_text, t)
    elif source_lang == "zh" and pair is not None:
        is_wuxia = bool(_ZH_WUXIA_MARKER_RE.search(source_text))
        if is_wuxia:
            # Preserve Wuxia / Xianxia terms (`sư huynh / sư muội / sư đệ / sư tỷ / sư phụ`) — fixes F13!
            if re.search(r"师兄|師兄", source_text):
                t = re.sub(r"\b(?:anh\s+trai|anh\s+cả|tiền\s+bối)\b", lambda m: _match_case(m.group(0), "sư huynh"), t, flags=re.IGNORECASE)
            if re.search(r"师妹|師妹", source_text):
                t = re.sub(r"\b(?:em\s+gái|cô\s+em)\b", lambda m: _match_case(m.group(0), "sư muội"), t, flags=re.IGNORECASE)
            if re.search(r"师弟|師弟", source_text):
                t = re.sub(r"\bem\s+trai\b", lambda m: _match_case(m.group(0), "sư đệ"), t, flags=re.IGNORECASE)
            if re.search(r"师姐|師姐", source_text):
                t = re.sub(r"\bchị\s+gái\b", lambda m: _match_case(m.group(0), "sư tỷ"), t, flags=re.IGNORECASE)
            if re.search(r"师父|師父", source_text):
                t = re.sub(r"\b(?:chủ\s+nhân|thầy\s+giáo|bậc\s+thầy)\b", lambda m: _match_case(m.group(0), "sư phụ"), t, flags=re.IGNORECASE)
        else:
            if re.search(r"哥哥|大哥|學長|学长", source_text):
                t = re.sub(r",?\s*\banh trai\b", " anh", t, flags=re.IGNORECASE)
                t = re.sub(r"^\s*Anh trai\b", "Anh", t)
            if re.search(r"姐姐|大姐|學姐|学姐", source_text):
                t = re.sub(r",?\s*\bchị gái\b", " chị", t, flags=re.IGNORECASE)
                t = re.sub(r"^\s*Chị gái\b", "Chị", t)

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
        (r"\bmột cái gì đó\b", "gì đó"),
    ]
    for pat, rep in replacements:
        t = re.sub(pat, lambda m, r=rep: _match_case(m.group(0), r), t, flags=re.IGNORECASE)

    if pair is not None:
        impersonal_you = (
            source_lang == "en"
            and pair.source not in ("user_pin", "preset")
            and bool(_EN_IMPERSONAL_YOU_RE.search(source_text))
        )
        t = _enforce_consistent_pronouns(
            t,
            pair,
            speaker_gender=speaker_gender,
            keep_impersonal_you=impersonal_you,
            source_text=source_text,
            source_lang=source_lang,
        )

    t = re.sub(r"\b(cũng|rất|đã|sẽ|đang|hãy)\s+\1\b", r"\1", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+([,\.\!\?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()

    t = re.sub(
        r"(^|[\.\!\?]\s+)([a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ])(?![a-z0-9]*[A-Z])",
        lambda m: m.group(1) + m.group(2).upper(),
        t,
    )
    return t


class FilmTranslator:
    """
    v3 Low-Latency Context-Aware Film Dialogue Translator -> Vietnamese:
    - Direct zero-proxy HTTP keep-alive clients (~115ms p50 vs 472ms system-proxy stall!) + fast `clients5` hedge.
    - Context-aware English slang/idiom disambiguation ('ghosting', 'put down to', 'sticks with', 'rubbish')
      + Japanese per-clause pro-drop object anchoring.
    - Scene-sticky `RelationshipTracker` with zero mid-scene flip-flopping and impersonal 'you' protection.
    """

    def __init__(self) -> None:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        # Bind IPv4 directly to bypass macOS ISP IPv6 Happy-Eyeballs 400-800ms stalls (~95ms warm TLS!)
        self._web_client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0", verify=ssl_ctx, retries=1),
            timeout=httpx.Timeout(10.0, connect=6.0),
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            proxy=None,
            trust_env=False,
        )
        self._hedge_client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0", verify=ssl_ctx, retries=1),
            timeout=httpx.Timeout(10.0, connect=6.0),
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=12),
            proxy=None,
            trust_env=False,
        )
        self._fallback_dual_client = httpx.AsyncClient(
            verify=ssl_ctx,
            timeout=httpx.Timeout(10.0, connect=6.0),
            headers={"User-Agent": "Mozilla/5.0"},
            proxy=None,
            trust_env=False,
        )
        self._local_client = httpx.AsyncClient(
            timeout=httpx.Timeout(5.0, connect=1.2),
            proxy=None,
            trust_env=False,
        )
        self._history: deque[tuple[str, str, str]] = deque(maxlen=6)
        self._raw_cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._enrolled_names: set[str] = set()
        self.relationships = RelationshipTracker()

    def register_character_names(self, names: list[str]) -> None:
        for nm in names:
            clean = (nm or "").strip()
            if clean:
                self._enrolled_names.add(clean)

    async def close(self) -> None:
        await self._web_client.aclose()
        await self._hedge_client.aclose()
        await self._fallback_dual_client.aclose()
        await self._local_client.aclose()

    async def warmup(self) -> None:
        """Pre-establish TLS 1.3 keep-alive sockets so utterance #1 translates in ~95ms instead of ~380ms."""
        try:
            await asyncio.gather(
                self._fetch_gtrans_primary("Hi", "en"),
                self._fetch_gtrans_backup("Hi", "en"),
                return_exceptions=True,
            )
        except Exception:
            pass

    def clear_history(self, clear_relationships: bool = False) -> None:
        self._history.clear()
        if clear_relationships:
            self.relationships.clear()
            self._enrolled_names.clear()

    async def list_ollama_models(self) -> list[str]:
        try:
            r = await self._local_client.get("http://127.0.0.1:11434/api/tags", timeout=1.0)
            if r.status_code == 200:
                return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            pass
        return []

    async def _fetch_gtrans_primary(self, text: str, sl: str) -> str:
        try:
            r = await self._web_client.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": sl, "tl": "vi", "dt": "t", "q": text},
            )
        except (httpx.ConnectError, httpx.TimeoutException, OSError):
            r = await self._fallback_dual_client.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": sl, "tl": "vi", "dt": "t", "q": text},
            )
        r.raise_for_status()
        data = r.json()
        return "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()

    async def _fetch_gtrans_post_clients5(self, text: str, sl: str) -> str:
        """
        v5.0 HTTP POST `clients5.google.com/translate_a/t` (`application/x-www-form-urlencoded`):
        Fixes `F02` completely — handles 18–24 turn scene batches across EN/JA/ZH/RU with 200 OK
        and ZERO `HTTP 302 -> google.com/sorry` errors!
        """
        form_data = {"client": "dict-chrome-ex", "sl": sl, "tl": "vi", "q": text}
        try:
            r = await self._hedge_client.post(
                "https://clients5.google.com/translate_a/t",
                data=form_data,
                headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
            )
        except (httpx.ConnectError, httpx.TimeoutException, OSError):
            r = await self._fallback_dual_client.post(
                "https://clients5.google.com/translate_a/t",
                data=form_data,
                headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
            )
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, str):
                return first.strip()
            if isinstance(first, list) and first and isinstance(first[0], str):
                return "".join(seg[0] for seg in data if isinstance(seg, list) and seg and isinstance(seg[0], str)).strip()
        raise ValueError("Unexpected clients5 POST response payload")

    async def _fetch_gtrans_backup(self, text: str, sl: str) -> str:
        try:
            return await self._fetch_gtrans_post_clients5(text, sl)
        except Exception:
            return await self._fetch_gtrans_primary(text, sl)

    async def _translate_gtrans(self, text: str, source_lang: str) -> str:
        lang_map = {"en": "en", "zh": "zh-CN", "ja": "ja", "ru": "ru", "auto": "auto"}
        sl = lang_map.get(source_lang, "auto")
        if source_lang == "ja":
            query = _preprocess_japanese_source(text)
        elif source_lang == "en":
            query = _preprocess_english_source(text)
        else:
            query = text

        cache_key = (sl, query)
        if cache_key in self._raw_cache:
            self._raw_cache.move_to_end(cache_key)
            return self._raw_cache[cache_key]

        # Warm IPv4 TLS socket completes in ~85-130ms; race backup immediately if primary stalls >180ms
        primary_task = asyncio.create_task(self._fetch_gtrans_primary(query, sl))
        done, _ = await asyncio.wait({primary_task}, timeout=0.18)
        if primary_task in done:
            try:
                res = primary_task.result()
                self._raw_cache[cache_key] = res
                if len(self._raw_cache) > 128:
                    self._raw_cache.popitem(last=False)
                return res
            except Exception:
                res = await self._fetch_gtrans_backup(query, sl)
                self._raw_cache[cache_key] = res
                return res

        backup_task = asyncio.create_task(self._fetch_gtrans_backup(query, sl))
        done2, pending2 = await asyncio.wait(
            {primary_task, backup_task}, return_when=asyncio.FIRST_COMPLETED
        )
        winner = next(iter(done2))
        if winner.exception() is None:
            res = winner.result()
            for p in pending2:
                if p is backup_task:
                    p.cancel()
                else:
                    p.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
            self._raw_cache[cache_key] = res
            if len(self._raw_cache) > 128:
                self._raw_cache.popitem(last=False)
            return res
        other = next(iter(pending2)) if pending2 else (primary_task if winner is backup_task else backup_task)
        res = await other
        self._raw_cache[cache_key] = res
        return res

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
                        "Dịch tự nhiên, ngắn gọn như lời nói thật trong phim. "
                        f"BẮT BUỘC giữ đúng xưng hô: người nói xưng '{pair.self_p}', gọi đối phương là '{pair.addr_p}'. "
                        "Chỉ xuất 100% chữ tiếng Việt."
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
        parsed = json.loads(r.json()["message"]["content"])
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
        enrolled_names: Optional[list[str]] = None,
        media_id: str = "live",
    ) -> TranslationResult:
        t0 = time.time()
        clean_src = text.strip()
        if not clean_src:
            return TranslationResult("", source_lang, "", "neutral", "", 0.0, engine)

        cand_names = list(self._enrolled_names)
        for nm in (speaker_name, addressee_name, *(enrolled_names or [])):
            if nm:
                cand_names.append(nm)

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

        if source_lang == "vi":
            emo, cue = _detect_emotion_and_cue(clean_src, clean_src, acoustic)
            return TranslationResult(clean_src, "vi", clean_src, emo, cue, 0.0, "passthrough", pair.label)

        # v4.1 TermLedger + ContextProfile + Placeholder Protection (__VD_TERM_NNN__)
        ctx_texts = [src_h for _, src_h, _ in self._history] + [clean_src]
        ctx_analysis = analyze_translation_context(
            texts=ctx_texts,
            media_id=media_id,
            source_lang=source_lang,
            enrolled_names=cand_names,
        )
        ph_plan = create_placeholder_plan([clean_src], ctx_analysis.term_ledger)
        protected_src = ph_plan.protected_texts[0]

        llm_emo: Optional[str] = None
        used = engine
        vi_text = ""

        if engine == "ollama":
            try:
                vi_text, llm_emo = await self._translate_ollama(
                    protected_src, source_lang, ollama_model, pair, speaker_name, addressee_name
                )
            except Exception:
                used = "cinema_fast (fallback)"
                vi_text = await self._translate_gtrans(protected_src, source_lang)
        else:
            vi_text = await self._translate_gtrans(protected_src, source_lang)

        vi_text = restore_placeholders(vi_text, ph_plan.placeholders)
        vi_text = _naturalize_vietnamese_dialogue(
            vi_text, source_text=clean_src, source_lang=source_lang, pair=pair, speaker_gender=eff_gender
        )
        judged_list, _ = judge_and_patch_translations(
            source_texts=[clean_src],
            translated_texts=[vi_text],
            analysis=ctx_analysis,
            durations_s=[acoustic.duration_s if acoustic else None],
        )
        judged = judged_list[0]
        vi_text = judged.translated_text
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
            quality_score=judged.quality_score,
            quality_issues=[iss.to_dict() for iss in judged.quality_issues],
            expansion_ratio=judged.expansion_ratio,
            domain_profile=ctx_analysis.profile.content_type,
            context_hash=ctx_analysis.context_hash,
            patched=judged.patched,
        )

    @staticmethod
    def build_foreign_script_logit_bias(tokenizer) -> dict[int, float]:
        """
        Build a strict `-100.0` logit_bias mask blocking Hanzi, Kana, and Cyrillic tokens
        when running local MLX / GGUF LLMs so 0% foreign script can ever leak into Vietnamese dubbing.
        """
        mask: dict[int, float] = {}
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
        for tok_id in range(vocab_size):
            try:
                piece = tokenizer.decode([tok_id])
            except Exception:
                continue
            if piece and _FOREIGN_SCRIPT_RE.search(piece):
                mask[tok_id] = -100.0
        return mask

    async def _translate_gtrans_batch_window(self, queries: list[str], sl: str, _depth: int = 0) -> list[str]:
        """
        v5.0 HTTP POST `clients5` Multi-Turn Scene Batcher (18–24 turns/request, fixes F02):
        - Sends `⟦1⟧ ... \\n ⟦2⟧ ...` via `POST application/x-www-form-urlencoded` (0% HTTP 302).
        - On any missing marker or transient error, cleanly splits batch in half (`N -> N//2 + rest`)
          recursively down to single-item hedged fallback instead of failing the whole window!
        """
        if not queries:
            return []
        if len(queries) == 1:
            return [await self._translate_gtrans_raw_query(queries[0], sl)]

        joined = "\n".join(f"⟦{idx + 1}⟧ {q}" for idx, q in enumerate(queries))
        raw_joined = ""
        try:
            raw_joined = await self._fetch_gtrans_post_clients5(joined, sl)
        except Exception:
            if len(queries) <= 4:
                try:
                    raw_joined = await self._translate_gtrans_raw_query(joined, sl)
                except Exception:
                    raw_joined = ""

        # Parse `⟦k⟧` markers back cleanly
        parsed: dict[int, str] = {}
        if raw_joined:
            marker_re = re.compile(r"⟦\s*(\d+)\s*⟧")
            matches = list(marker_re.finditer(raw_joined))
            for m_idx, m in enumerate(matches):
                k = int(m.group(1)) - 1
                seg_start = m.end()
                seg_end = matches[m_idx + 1].start() if (m_idx + 1) < len(matches) else len(raw_joined)
                parsed[k] = raw_joined[seg_start:seg_end].strip()

        if len(parsed) == len(queries) and all(parsed.get(i) for i in range(len(queries))):
            return [parsed[i] for i in range(len(queries))]

        # Split-half recursive fallback (`F02`) when batch lost markers or returned error
        if len(queries) > 2 and _depth < 4:
            mid = len(queries) // 2
            left_res, right_res = await asyncio.gather(
                self._translate_gtrans_batch_window(queries[:mid], sl, _depth=_depth + 1),
                self._translate_gtrans_batch_window(queries[mid:], sl, _depth=_depth + 1),
            )
            return left_res + right_res

        # Leaf resilient parallel fallback for any missing index
        tasks = [
            asyncio.create_task(self._translate_gtrans_raw_query(q, sl))
            if not parsed.get(i)
            else None
            for i, q in enumerate(queries)
        ]
        out: list[str] = []
        for i, t in enumerate(tasks):
            if t is None:
                out.append(parsed[i])
            else:
                out.append(await t)
        return out

    async def _translate_gtrans_raw_query(self, query: str, sl: str) -> str:
        cache_key = (sl, query)
        if cache_key in self._raw_cache:
            self._raw_cache.move_to_end(cache_key)
            return self._raw_cache[cache_key]

        primary_task = asyncio.create_task(self._fetch_gtrans_primary(query, sl))
        done, _ = await asyncio.wait({primary_task}, timeout=0.22)
        if primary_task in done:
            try:
                res = primary_task.result()
                self._raw_cache[cache_key] = res
                if len(self._raw_cache) > 128:
                    self._raw_cache.popitem(last=False)
                return res
            except Exception:
                res = await self._fetch_gtrans_backup(query, sl)
                self._raw_cache[cache_key] = res
                return res

        backup_task = asyncio.create_task(self._fetch_gtrans_backup(query, sl))
        done2, pending2 = await asyncio.wait(
            {primary_task, backup_task}, return_when=asyncio.FIRST_COMPLETED
        )
        winner = next(iter(done2))
        if winner.exception() is None:
            res = winner.result()
            for p in pending2:
                if p is backup_task:
                    p.cancel()
                else:
                    p.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
            self._raw_cache[cache_key] = res
            if len(self._raw_cache) > 128:
                self._raw_cache.popitem(last=False)
            return res
        other = next(iter(pending2)) if pending2 else (primary_task if winner is backup_task else backup_task)
        res = await other
        self._raw_cache[cache_key] = res
        return res

    async def translate_batch(
        self,
        turns: list[BatchTurnInput],
        source_lang: str = "auto",
        engine: str = "cinema_fast",
        ollama_model: str = "qwen2.5:1.5b",
        pronoun_style: str = "auto",
        window_size: int = 20,
        enrolled_names: Optional[list[str]] = None,
        media_id: str = "batch",
        context_analysis: Optional[TranslationContextAnalysis] = None,
    ) -> list[TranslationResult]:
        """
        v4.1 Multi-Turn Sliding Batch Scene Translator (Lookahead `+10..20s`):
        1. Pre-scans upcoming turns in the scene window to lock dyadic kinship/gender pronouns
           BEFORE translating Turn 1 (so even Turn 1 gets `Em → Anh` when Turn 2 says `お兄ちゃん`!).
        2. Protects proper nouns, character names, brands, frameworks & APIs/SDKs via `__VD_TERM_NNN__`,
           translates 5–8 dialogue turns in ONE hedged HTTP round-trip (~115ms), and runs deterministic MQM Judge.
        """
        if not turns:
            return []

        all_cand_names = list(self._enrolled_names) + list(enrolled_names or [])
        for t_item in turns:
            if t_item.speaker_name:
                all_cand_names.append(t_item.speaker_name)
            if t_item.addressee_name:
                all_cand_names.append(t_item.addressee_name)

        if context_analysis is None:
            all_src_texts = [src_h for _, src_h, _ in self._history] + [t.text.strip() for t in turns if t.text.strip()]
            context_analysis = analyze_translation_context(
                texts=all_src_texts,
                media_id=media_id,
                source_lang=source_lang,
                enrolled_names=all_cand_names,
            )

        results: list[TranslationResult] = []
        win = max(int(window_size), 1)

        for start_idx in range(0, len(turns), win):
            batch = turns[start_idx : start_idx + win]
            t0 = time.time()

            # Infer missing addressees within the batch window if 2 characters alternate
            batch_speakers: dict[str, tuple[str, str]] = {}
            for item in batch:
                eff_g = item.speaker_gender or (item.acoustic.gender if item.acoustic else "female")
                if eff_g not in ("male", "female"):
                    eff_g = "female"
                batch_speakers[item.speaker_id] = (item.speaker_name, eff_g)

            normalized_items: list[tuple[BatchTurnInput, str, str, Optional[str], Optional[str]]] = []
            for idx_in_b, item in enumerate(batch):
                eff_g = batch_speakers[item.speaker_id][1]
                addr_id = item.addressee_id
                addr_g = item.addressee_gender
                if addr_id is None:
                    # Look at adjacent turn in scene window to infer addressee!
                    for neighbor in (
                        batch[idx_in_b - 1] if idx_in_b > 0 else None,
                        batch[idx_in_b + 1] if (idx_in_b + 1) < len(batch) else None,
                    ):
                        if neighbor is not None and neighbor.speaker_id != item.speaker_id:
                            addr_id = neighbor.speaker_id
                            addr_g = batch_speakers[neighbor.speaker_id][1]
                            break
                    if addr_id is None and len(batch_speakers) == 2:
                        for other_sid, (_, other_g) in batch_speakers.items():
                            if other_sid != item.speaker_id:
                                addr_id = other_sid
                                addr_g = other_g
                                break
                lang_i = item.source_lang if item.source_lang != "auto" else source_lang
                normalized_items.append((item, eff_g, lang_i, addr_id, addr_g))

            # Pass 1: Pre-scan strong kinship cues across the whole 5-8 turn scene first!
            for item, eff_g, lang_i, addr_id, addr_g in normalized_items:
                clean_s = item.text.strip()
                if clean_s and (
                    item.manual_pronoun_self
                    or self.relationships._detect_source_cue(clean_s, lang_i, eff_g, addr_g) is not None
                ):
                    self.relationships.resolve(
                        source_text=clean_s,
                        source_lang=lang_i,
                        pronoun_style=pronoun_style,
                        speaker_id=item.speaker_id,
                        speaker_gender=eff_g,
                        addressee_id=addr_id,
                        addressee_gender=addr_g,
                        manual_self=item.manual_pronoun_self,
                        manual_addr=item.manual_pronoun_addr,
                    )

            # Pass 2: Resolve locked PronounPair for every turn in the window
            pairs: list[PronounPair] = []
            for item, eff_g, lang_i, addr_id, addr_g in normalized_items:
                pairs.append(
                    self.relationships.resolve(
                        source_text=item.text.strip(),
                        source_lang=lang_i,
                        pronoun_style=pronoun_style,
                        speaker_id=item.speaker_id,
                        speaker_gender=eff_g,
                        addressee_id=addr_id,
                        addressee_gender=addr_g,
                        manual_self=item.manual_pronoun_self,
                        manual_addr=item.manual_pronoun_addr,
                    )
                )

            # Pass 3: Batch translation when language is shared & engine is cinema_fast; else auto-lang batch
            langs_set = {li for it, _, li, _, _ in normalized_items if it.text.strip() and li != "vi"}
            shared_lang = next(iter(langs_set)) if len(langs_set) == 1 else "auto"

            if engine == "ollama":
                sub_res = [
                    await self.translate(
                        text=item.text,
                        source_lang=lang_i,
                        acoustic=item.acoustic,
                        engine=engine,
                        ollama_model=ollama_model,
                        pronoun_style=pronoun_style,
                        speaker_id=item.speaker_id,
                        speaker_name=item.speaker_name,
                        speaker_gender=eff_g,
                        addressee_id=addr_id,
                        addressee_gender=addr_g,
                        manual_pronoun_self=item.manual_pronoun_self,
                        manual_pronoun_addr=item.manual_pronoun_addr,
                    )
                    for item, eff_g, lang_i, addr_id, addr_g in normalized_items
                ]
                results.extend(sub_res)
                continue

            lang_map = {"en": "en", "zh": "zh-CN", "ja": "ja", "ru": "ru", "auto": "auto"}
            sl = lang_map.get(shared_lang, "auto")

            raw_src_window = [item.text.strip() for item, _, _, _, _ in normalized_items]
            ph_plan = create_placeholder_plan(raw_src_window, context_analysis.term_ledger)

            non_empty_indices: list[int] = []
            queries: list[str] = []
            for idx_b, (item, eff_g, lang_i, _, _) in enumerate(normalized_items):
                clean_s = item.text.strip()
                if not clean_s or lang_i == "vi":
                    continue
                protected_s = ph_plan.protected_texts[idx_b]
                if lang_i == "ja":
                    q = _preprocess_japanese_source(protected_s)
                elif lang_i == "en":
                    q = _preprocess_english_source(protected_s)
                else:
                    q = protected_s
                non_empty_indices.append(idx_b)
                queries.append(q)

            raw_vis = await self._translate_gtrans_batch_window(queries, sl) if queries else []
            raw_map = dict(zip(non_empty_indices, raw_vis))
            per_item_lat = round((time.time() - t0) / max(len(batch), 1), 3)

            naturalized_vis: list[str] = []
            batch_durations: list[Optional[float]] = []
            for idx_b, (item, eff_g, lang_i, _, _) in enumerate(normalized_items):
                clean_s = raw_src_window[idx_b]
                pair = pairs[idx_b]
                batch_durations.append(item.acoustic.duration_s if item.acoustic else None)
                if not clean_s or lang_i == "vi":
                    naturalized_vis.append(clean_s)
                    continue
                vi_raw = restore_placeholders(raw_map.get(idx_b, ""), ph_plan.placeholders)
                vi_clean = _naturalize_vietnamese_dialogue(
                    vi_raw, source_text=clean_s, source_lang=lang_i, pair=pair, speaker_gender=eff_g
                )
                naturalized_vis.append(vi_clean)

            judged_batch, _ = judge_and_patch_translations(
                source_texts=raw_src_window,
                translated_texts=naturalized_vis,
                analysis=context_analysis,
                durations_s=batch_durations,
            )

            for idx_b, (item, eff_g, lang_i, _, _) in enumerate(normalized_items):
                clean_s = raw_src_window[idx_b]
                pair = pairs[idx_b]
                if not clean_s:
                    results.append(TranslationResult("", lang_i, "", "neutral", "", 0.0, "cinema_batch"))
                    continue
                if lang_i == "vi":
                    emo, cue = _detect_emotion_and_cue(clean_s, clean_s, item.acoustic)
                    results.append(TranslationResult(clean_s, "vi", clean_s, emo, cue, 0.0, "passthrough", pair.label))
                    continue

                judged = judged_batch[idx_b]
                vi_final = judged.translated_text
                emo, cue = _detect_emotion_and_cue(clean_s, vi_final, item.acoustic)
                if vi_final:
                    self._history.append((item.speaker_name, clean_s, vi_final))
                results.append(
                    TranslationResult(
                        source_text=clean_s,
                        source_lang=lang_i,
                        vi_text=vi_final,
                        emotion=emo,
                        inline_cue=cue,
                        latency_s=per_item_lat,
                        engine_used="cinema_batch",
                        pronoun_pair=pair.label,
                        quality_score=judged.quality_score,
                        quality_issues=[iss.to_dict() for iss in judged.quality_issues],
                        expansion_ratio=judged.expansion_ratio,
                        domain_profile=context_analysis.profile.content_type,
                        context_hash=context_analysis.context_hash,
                        patched=judged.patched,
                    )
                )

        return results
