# vibedub/term_ledger.py — TermLedger, Placeholder Protection (__VD_TERM_NNN__), ContextProfile & MQM Judge (v4.1)
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

TermType = Literal[
    "brand",
    "product",
    "framework",
    "api",
    "sdk",
    "acronym",
    "person",
    "technical_term",
    "ambiguous",
]

TermPolicy = Literal["preserve", "translate", "preserve_with_vi_hint"]

DomainContentType = Literal[
    "ai_systems",
    "technical_tutorial",
    "wuxia_historical",
    "entertainment",
    "conversation",
]

MQMSeverity = Literal["critical", "major", "minor", "punctuation"]
MQMIssueType = Literal[
    "terminology_consistency",
    "name_preservation",
    "forbidden_translation",
    "over_expansion",
    "empty_translation",
]

TERM_TYPES: tuple[str, ...] = (
    "brand",
    "product",
    "framework",
    "api",
    "sdk",
    "acronym",
    "person",
    "technical_term",
    "ambiguous",
)
TERM_POLICIES: tuple[str, ...] = ("preserve", "translate", "preserve_with_vi_hint")

MAX_PLACEHOLDERS_PER_BATCH = 40
MAX_MAJOR_EXPANSION_RATIO = 1.65
MIN_TEXT_FOR_EXPANSION_CHECK = 24
DEFAULT_EXPANSION_WARNING_RATIO = 1.35

_SEVERITY_PENALTY: dict[str, int] = {
    "critical": 35,
    "major": 20,
    "minor": 8,
    "punctuation": 3,
}

#Generic auto-generated speaker tags that are NOT real character proper names
_GENERIC_SPEAKER_TAG_RE = re.compile(
    r"^(?:nv\s*\d+|speaker\s*\d+|spk[_\s]*\d+|nhân\s+vật\s*\d+|unknown|narrator)(?:\s*\([^)]*\))?$",
    re.IGNORECASE,
)

# Common all-caps English words/interjections that must NOT be frozen as technical acronyms
_ACRONYM_STOP_WORDS: set[str] = {
    "OK", "OH", "NO", "SO", "GO", "DO", "TO", "IN", "ON", "AT", "BY", "OR", "IF",
    "IT", "IS", "AM", "BE", "WE", "HE", "ME", "US", "MY", "UP", "HI", "YO", "AH",
    "UH", "UM", "WOW", "HEY", "YES", "YAY", "BYE", "NOW", "OUT", "RUN", "WHY", "HOW",
    "WHO", "ALL", "ONE", "TWO", "NOT", "BUT", "AND", "FOR", "THE", "YOU", "ARE", "WAS",
    "HAHA", "HEHE",
}

# Known brands / frameworks / products preserved even at sentence start
_KNOWN_BRAND_TERMS: dict[str, tuple[str, TermType]] = {
    k.lower(): (k, t)
    for k, t in (
        ("OpenAI", "brand"),
        ("Anthropic", "brand"),
        ("DeepMind", "brand"),
        ("Google", "brand"),
        ("Microsoft", "brand"),
        ("Apple", "brand"),
        ("Nvidia", "brand"),
        ("NVIDIA", "brand"),
        ("Meta", "brand"),
        ("GitHub", "product"),
        ("GitLab", "product"),
        ("YouTube", "product"),
        ("Bilibili", "product"),
        ("Netflix", "brand"),
        ("Discord", "product"),
        ("Telegram", "product"),
        ("Slack", "product"),
        ("VibeDub", "product"),
        ("LiveTube", "product"),
        ("VoiceStudio", "product"),
        ("VieNeu", "product"),
        ("Claude", "product"),
        ("Gemini", "product"),
        ("ChatGPT", "product"),
        ("Ollama", "product"),
        ("Whisper", "product"),
        ("Cursor", "product"),
        ("Docker", "product"),
        ("Kubernetes", "product"),
        ("Redis", "product"),
        ("Postgres", "product"),
        ("PostgreSQL", "product"),
        ("SQLite", "product"),
        ("Supabase", "product"),
        ("Firebase", "product"),
        ("Vercel", "brand"),
        ("Cloudflare", "brand"),
        ("Python", "framework"),
        ("TypeScript", "framework"),
        ("JavaScript", "framework"),
        ("Rust", "framework"),
        ("Golang", "framework"),
        ("Swift", "framework"),
        ("Kotlin", "framework"),
        ("React", "framework"),
        ("Next.js", "framework"),
        ("Node.js", "framework"),
        ("Vue.js", "framework"),
        ("Svelte", "framework"),
        ("Tailwind", "framework"),
        ("Vite", "framework"),
        ("FastAPI", "framework"),
        ("PyTorch", "framework"),
        ("TensorFlow", "framework"),
        ("LangChain", "framework"),
        ("LlamaIndex", "framework"),
        ("GraphQL", "framework"),
        ("WebAudio", "api"),
        ("WebSocket", "api"),
        ("WebSockets", "api"),
        ("WebRTC", "api"),
        ("SourceBuffer", "api"),
        ("MediaSource", "api"),
        ("CoreAudio", "api"),
        ("ShadowDOM", "api"),
        ("Chrome", "product"),
        ("Safari", "product"),
        ("Firefox", "product"),
        ("Linux", "product"),
        ("macOS", "product"),
        ("iOS", "product"),
        ("Android", "product"),
        ("MacBook", "product"),
        ("iPhone", "product"),
    )
}

# Common capitalized English words that appear mid-sentence (pronouns, days, months, languages, titles)
# or after quotes/commas and must NOT be treated as untranslatable brand/person placeholders
_COMMON_CAPITALIZED_WORDS: set[str] = {
    "A", "An", "And", "Are", "As", "At", "Be", "Because", "Been", "Before", "Being",
    "Behind", "Below", "Between", "Both", "But", "By", "Can", "Come", "Could", "Did",
    "Do", "Does", "Doing", "Done", "Dont", "Down", "During", "Each", "Either", "Else",
    "English", "Chinese", "Japanese", "Russian", "Vietnamese", "French", "Spanish", "Korean",
    "Even", "Ever", "Every", "Everyone", "Everything", "Few", "First", "For", "Forgive",
    "From", "Get", "Give", "Go", "Going", "Good", "Goodbye", "Got", "Great", "Had",
    "Has", "Have", "Having", "He", "Hello", "Help", "Her", "Here", "Hers", "Hey",
    "Him", "His", "Hold", "Home", "Honey", "How", "However", "Hurry", "I", "If",
    "Ignore", "Ignoring", "In", "Inside", "Into", "Is", "It", "Its", "Just", "Keep",
    "Know", "Last", "Let", "Lets", "Like", "Listen", "Look", "Love", "Make", "Many",
    "May", "Maybe", "Me", "Might", "Miss", "Mom", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April",
    "June", "July", "August", "September", "October", "November", "December",
    "More", "Most", "Move", "Much", "Must", "My", "Myself", "Need", "Never", "New",
    "Next", "No", "Nobody", "None", "Nor", "Not", "Nothing", "Now", "Of", "Off",
    "Oh", "Okay", "Old", "On", "Once", "One", "Only", "Open", "Or", "Other", "Our",
    "Out", "Outside", "Over", "Own", "People", "Perhaps", "Please", "Put", "Putting",
    "Quite", "Really", "Right", "Run", "Said", "Same", "See", "She", "Should", "Shut",
    "Since", "Sit", "So", "Some", "Somebody", "Someone", "Something", "Sometimes", "Soon",
    "Sorry", "Stay", "Still", "Stop", "Such", "Sure", "Take", "Talk", "Tell", "Thank",
    "Thanks", "That", "The", "Their", "Them", "Then", "There", "These", "They", "Thing",
    "Think", "This", "Those", "Though", "Through", "Time", "To", "Today", "Together",
    "Tomorrow", "Tonight", "Too", "Trust", "Try", "Turn", "Two", "Under", "Until", "Up",
    "Upon", "Us", "Use", "Very", "Wait", "Walk", "Want", "Was", "Watch", "Way", "We",
    "Welcome", "Well", "Were", "What", "Whatever", "When", "Whenever", "Where", "Whether",
    "Which", "While", "Who", "Whole", "Whom", "Whose", "Why", "Will", "With", "Within",
    "Without", "Wonderful", "Work", "World", "Would", "Yeah", "Year", "Yes", "Yesterday",
    "Yet", "You", "Your", "Yours", "Yourself", "God", "Lord", "Sir", "Madam", "Dad",
    "Live", "Cloud", "Pro", "Studio", "Core", "Max", "Mini", "Ultra", "Plus", "Flash",
    "Nano", "Turbo", "Code", "Server", "Client", "Data", "Auto", "Real", "System",
    "Systems", "Model", "Models", "Agent", "Agents", "Tool", "Tools", "Service",
    "Services", "App", "Apps", "Web", "Local", "Voice", "Audio", "Video", "Stream",
    "Player", "Mode", "Sync", "Cache", "Engine", "Router", "Runtime", "Build", "Test",
}

_ASCII_LEFT_B = r"(?<![A-Za-z0-9_])"
_ASCII_RIGHT_B = r"(?![A-Za-z0-9_])"
_CJK_ADJ_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

_API_SDK_RE = re.compile(
    rf"{_ASCII_LEFT_B}[A-Z][A-Za-z0-9]*(?:[./-][A-Za-z0-9]+)*(?:\s+[A-Z][A-Za-z0-9]*(?:[./-][A-Za-z0-9]+)*){{0,2}}\s+(?:API|SDK)s?{_ASCII_RIGHT_B}"
)
_ACRONYM_RE = re.compile(rf"{_ASCII_LEFT_B}[A-Z]{{2,}}(?:[/-][A-Z0-9]{{1,6}})*s?{_ASCII_RIGHT_B}")
_VERSIONED_TECH_RE = re.compile(
    rf"{_ASCII_LEFT_B}(?:GPT-[0-9A-Za-z.-]+|Claude\s+\d+(?:\.\d+)?|Gemini\s+\d+(?:\.\d+)?|Qwen[0-9.-]*|Llama-?\d+(?:\.\d+)?|OAuth\d*){_ASCII_RIGHT_B}"
)
_CAMEL_OR_DOT_FRAMEWORK_RE = re.compile(
    rf"{_ASCII_LEFT_B}(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z][A-Za-z0-9]+\.(?:js|ts|py|rs|go|io|ai)|iOS|macOS){_ASCII_RIGHT_B}"
)
# Vocative or mid-sentence capitalized proper names (e.g. "Phil, have you...", "... about you Becca?")
_VOCATIVE_NAME_RE = re.compile(r"(?:^\s*|\b(?:hi|hey|hello|thanks|sorry|about\s+you)\s+)([A-Z][a-z]{2,14})(?=\s*[,?!])")
_MIDSENTENCE_PROPER_RE = re.compile(r"(?<=[a-z0-9,;:]\s)([A-Z][a-z]{2,15})(?:\s+([A-Z][a-z]{2,15}))?\b")

_PLACEHOLDER_RESTORE_RE = re.compile(r"__\s*VD[_\s]*TERM[_\s]*0*(\d+)\s*__", re.IGNORECASE)


@dataclass
class AmbiguousTechnicalTermPolicy:
    source: str
    aliases: list[str]
    policy: TermPolicy
    preferred_vi: str
    forbidden_vi: list[str] = field(default_factory=list)
    confidence: float = 0.85


AMBIGUOUS_TECHNICAL_TERM_POLICIES: list[AmbiguousTechnicalTermPolicy] = [
    AmbiguousTechnicalTermPolicy(
        source="agent",
        aliases=["agent", "agents", "エージェント", "智能体"],
        policy="translate",
        preferred_vi="tác nhân AI",
        forbidden_vi=["tổng đài viên", "đại lý", "người môi giới", "nhân viên tổng đài", "điệp viên"],
        confidence=0.92,
    ),
    AmbiguousTechnicalTermPolicy(
        source="memory",
        aliases=["memory", "メモリ"],
        policy="translate",
        preferred_vi="bộ nhớ",
        forbidden_vi=["ký ức", "kỷ niệm"],
        confidence=0.84,
    ),
    AmbiguousTechnicalTermPolicy(
        source="tool",
        aliases=["tool", "tools", "ツール"],
        policy="translate",
        preferred_vi="công cụ",
        forbidden_vi=["dụng cụ cầm tay"],
        confidence=0.82,
    ),
    AmbiguousTechnicalTermPolicy(
        source="shell",
        aliases=["shell", "shell session", "shell sessions", "シェル"],
        policy="preserve_with_vi_hint",
        preferred_vi="shell",
        forbidden_vi=["vỏ sò", "vỏ ốc", "đạn pháo"],
        confidence=0.88,
    ),
    AmbiguousTechnicalTermPolicy(
        source="token",
        aliases=["token", "tokens", "トークン"],
        policy="preserve_with_vi_hint",
        preferred_vi="token",
        forbidden_vi=["đồng xu", "thẻ bài", "vật kỷ niệm"],
        confidence=0.86,
    ),
    AmbiguousTechnicalTermPolicy(
        source="prompt",
        aliases=["prompt", "prompts", "system prompt", "プロンプト", "提示词"],
        policy="preserve_with_vi_hint",
        preferred_vi="prompt",
        forbidden_vi=["lời nhắc nhở"],
        confidence=0.85,
    ),
]

WUXIA_GLOSSARY_POLICIES: list[AmbiguousTechnicalTermPolicy] = [
    AmbiguousTechnicalTermPolicy(
        source="师兄",
        aliases=["师兄", "師兄"],
        policy="translate",
        preferred_vi="sư huynh",
        forbidden_vi=["anh trai", "anh cả", "tiền bối"],
        confidence=0.95,
    ),
    AmbiguousTechnicalTermPolicy(
        source="师妹",
        aliases=["师妹", "師妹"],
        policy="translate",
        preferred_vi="sư muội",
        forbidden_vi=["em gái", "cô em"],
        confidence=0.95,
    ),
    AmbiguousTechnicalTermPolicy(
        source="师弟",
        aliases=["师弟", "師弟"],
        policy="translate",
        preferred_vi="sư đệ",
        forbidden_vi=["em trai"],
        confidence=0.94,
    ),
    AmbiguousTechnicalTermPolicy(
        source="师姐",
        aliases=["师姐", "師姐"],
        policy="translate",
        preferred_vi="sư tỷ",
        forbidden_vi=["chị gái"],
        confidence=0.94,
    ),
    AmbiguousTechnicalTermPolicy(
        source="师父",
        aliases=["师父", "師父", "师傅"],
        policy="translate",
        preferred_vi="sư phụ",
        forbidden_vi=["chủ nhân", "thầy giáo", "bậc thầy"],
        confidence=0.95,
    ),
    AmbiguousTechnicalTermPolicy(
        source="宗门",
        aliases=["宗门", "宗門"],
        policy="translate",
        preferred_vi="tông môn",
        forbidden_vi=["giáo phái", "cổng giáo"],
        confidence=0.93,
    ),
]


@dataclass
class TermLedgerEntry:
    source: str
    canonical_source: str
    type: TermType
    policy: TermPolicy
    preferred_vi: Optional[str] = None
    forbidden_vi: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    evidence_segment_indexes: list[int] = field(default_factory=lambda: [0])
    confidence: float = 0.85


@dataclass
class TermLedgerStats:
    total: int
    by_type: dict[str, int]
    by_policy: dict[str, int]


@dataclass
class TermLedger:
    entries: list[TermLedgerEntry]
    stats: TermLedgerStats
    created_at: float = field(default_factory=time.time)


@dataclass
class TranslationIsochronyPolicy:
    prefer_concise_vietnamese: bool = True
    max_expansion_ratio_warning: float = DEFAULT_EXPANSION_WARNING_RATIO


@dataclass
class TranslationContextProfile:
    media_id: str
    source_language: str
    target_language: str
    domain: str
    content_type: DomainContentType
    register: str
    isochrony_policy: TranslationIsochronyPolicy
    evidence: dict[str, int]
    created_at: float = field(default_factory=time.time)


@dataclass
class TranslationContextAnalysis:
    profile: TranslationContextProfile
    term_ledger: TermLedger
    proper_noun_count: int
    ambiguous_term_count: int
    top_terms: list[str]
    context_hash: str


@dataclass
class PlaceholderEntry:
    placeholder: str
    source: str
    type: TermType
    index: int


@dataclass
class PlaceholderPlan:
    placeholders: list[PlaceholderEntry]
    protected_texts: list[str]


@dataclass
class MQMIssue:
    segment_index: int
    type: MQMIssueType
    severity: MQMSeverity
    message: str
    source_term: Optional[str] = None
    expected: Optional[str] = None
    actual: Optional[str] = None
    evidence: Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "segment_index": self.segment_index,
            "type": self.type,
            "severity": self.severity,
            "message": self.message,
        }
        if self.source_term:
            d["source_term"] = self.source_term
        if self.expected:
            d["expected"] = self.expected
        if self.actual:
            d["actual"] = self.actual
        return d


@dataclass
class MQMSegmentScore:
    segment_index: int
    score: int
    issues: list[MQMIssue]
    expansion_ratio: float = 1.0


@dataclass
class JudgedSegment:
    segment_index: int
    source_text: str
    translated_text: str
    patched: bool = False
    patch_rounds: int = 0
    quality_score: int = 100
    quality_issues: list[MQMIssue] = field(default_factory=list)
    expansion_ratio: float = 1.0


def normalize_term(term: str) -> str:
    return re.sub(r"\s+", " ", (term or "").strip()).lower()


def canonicalize_term(term: str) -> str:
    return re.sub(r"\s+", " ", (term or "").strip())


def validate_term_ledger_entry(entry: TermLedgerEntry) -> list[str]:
    errors: list[str] = []
    if not entry.source.strip():
        errors.append("source is required")
    if not entry.canonical_source.strip():
        errors.append("canonical_source is required")
    if entry.type not in TERM_TYPES:
        errors.append(f"unknown type: {entry.type}")
    if entry.policy not in TERM_POLICIES:
        errors.append(f"unknown policy: {entry.policy}")
    if not entry.evidence_segment_indexes:
        errors.append("evidence_segment_indexes is required")
    if not (0.0 <= entry.confidence <= 1.0):
        errors.append("confidence must be between 0 and 1")
    return errors


def create_term_ledger(entries: list[TermLedgerEntry], now: Optional[float] = None) -> TermLedger:
    by_key: dict[str, TermLedgerEntry] = {}
    for entry in entries:
        canon = canonicalize_term(entry.canonical_source or entry.source)
        if not canon:
            continue
        key = normalize_term(canon)
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = TermLedgerEntry(
                source=canon,
                canonical_source=canon,
                type=entry.type,
                policy=entry.policy,
                preferred_vi=entry.preferred_vi,
                forbidden_vi=_unique_strings(entry.forbidden_vi),
                aliases=_unique_strings(entry.aliases),
                evidence_segment_indexes=sorted(set(entry.evidence_segment_indexes or [0])),
                confidence=float(entry.confidence),
            )
        else:
            existing.evidence_segment_indexes = sorted(
                set(existing.evidence_segment_indexes) | set(entry.evidence_segment_indexes)
            )
            existing.aliases = _unique_strings(existing.aliases + entry.aliases)
            existing.forbidden_vi = _unique_strings(existing.forbidden_vi + entry.forbidden_vi)
            existing.confidence = max(existing.confidence, float(entry.confidence))
            if not existing.preferred_vi and entry.preferred_vi:
                existing.preferred_vi = entry.preferred_vi

    valid = [e for e in by_key.values() if not validate_term_ledger_entry(e)]
    valid.sort(key=lambda e: (-e.confidence, e.source.lower()))

    by_type = {t: 0 for t in TERM_TYPES}
    by_policy = {p: 0 for p in TERM_POLICIES}
    for e in valid:
        by_type[e.type] += 1
        by_policy[e.policy] += 1

    return TermLedger(
        entries=valid,
        stats=TermLedgerStats(total=len(valid), by_type=by_type, by_policy=by_policy),
        created_at=now if now is not None else time.time(),
    )


_TECHNICAL_PATTERNS: tuple[re.Pattern, ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"{_ASCII_LEFT_B}APIs?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}SDKs?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}CI/CD{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}workflows?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}deploy(?:ed|ment|s|ing)?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}databases?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}shell{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}containers?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}Docker{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}Kubernetes{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}GitHub{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}TypeScript{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}JavaScript{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}Python{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}SQLite{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}backend{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}frontend{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}terminal{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}repository{_ASCII_RIGHT_B}",
        r"デプロイ|データベース|コンテナ|ワークフロー|エンドポイント|フレームワーク",
        r"部署|数据库|容器|工作流|框架|接口|代码",
        r"\b(?:деплой|баз[аы]\s+данных|контейнер|бэкенд|фронтенд|репозитори[йя])\b",
    )
)

_AI_SYSTEMS_PATTERNS: tuple[re.Pattern, ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"{_ASCII_LEFT_B}AI{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}agents?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}autonomous{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}LLMs?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}prompts?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}RAG{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}MCP{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}models?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}embeddings?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}inference{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}tool\s+call(?:s|ing)?{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}action\s+planning{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}OpenAI{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}Anthropic{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}Gemini{_ASCII_RIGHT_B}",
        rf"{_ASCII_LEFT_B}Claude{_ASCII_RIGHT_B}",
        r"エージェント|プロンプト|推論|言語モデル|生成AI",
        r"智能体|大模型|提示词|推理|语言模型|人工智能",
        r"\b(?:нейросет[ьи]|промпт|языков[а-я]+\s+модел[ьи]|ИИ)\b",
    )
)

_ENTERTAINMENT_PATTERNS: tuple[re.Pattern, ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"お兄ちゃん|お姉ちゃん|大好き|愛してる|先輩|先生|ばか|ふざけるな",
        r"哥哥|姐姐|喜欢你|爱你|混蛋|快跑",
        r"люблю|прости|боюсь|помогите",
        r"\b(?:sweetheart|darling|honey|forgive\s+me|i\s+love\s+you|shut\s+up|stay\s+behind\s+me|be\s+careful)\b",
    )
)

_WUXIA_PATTERNS: tuple[re.Pattern, ...] = tuple(
    re.compile(p)
    for p in (
        r"师兄|師兄",
        r"师妹|師妹",
        r"师弟|師弟",
        r"师姐|師姐",
        r"师父|師父",
        r"宗门|宗門|门派|門派",
        r"修炼|修煉|灵力|靈力|剑气|劍氣|真气|真氣",
        r"陛下|朕|本王|道友|长老|長老|江湖|武林|弟子|徒儿|徒兒|在下|老夫",
    )
)


def build_translation_context_profile(
    texts: list[str],
    media_id: str = "default",
    source_lang: str = "auto",
    domain_hint: str = "",
) -> TranslationContextProfile:
    joined = " ".join(t for t in texts if t)
    tech_score = sum(1 for rx in _TECHNICAL_PATTERNS if rx.search(joined))
    ai_score = sum(1 for rx in _AI_SYSTEMS_PATTERNS if rx.search(joined))
    wuxia_score = sum(1 for rx in _WUXIA_PATTERNS if rx.search(joined))
    ent_score = sum(1 for rx in _ENTERTAINMENT_PATTERNS if rx.search(joined))

    # Prevent spy/drama "secret agent / FBI agent" from triggering AI systems alone
    has_spy_agent = bool(re.search(r"\b(?:secret|fbi|cia|undercover|double|special)\s+agents?\b", joined, re.IGNORECASE))
    if has_spy_agent and ai_score <= 1 and tech_score == 0:
        ai_score = 0
        ent_score += 2

    if wuxia_score >= 2 or (wuxia_score >= 1 and tech_score == 0 and ai_score == 0):
        content_type: DomainContentType = "wuxia_historical"
        domain = domain_hint or "wuxia / xianxia historical drama"
        register = "historical_wuxia"
    elif ai_score >= 2 or (ai_score >= 1 and tech_score >= 1):
        content_type = "ai_systems"
        domain = domain_hint or ("AI systems & developer tooling" if tech_score >= 1 else "AI systems")
        register = "professional_approachable"
    elif tech_score >= 2:
        content_type = "technical_tutorial"
        domain = domain_hint or "technical tutorial"
        register = "professional_approachable"
    elif ent_score >= 1:
        content_type = "entertainment"
        domain = domain_hint or "cinema & entertainment"
        register = "dramatic_natural"
    else:
        content_type = "conversation"
        domain = domain_hint or "general conversation"
        register = "neutral_explanatory"

    return TranslationContextProfile(
        media_id=media_id,
        source_language=source_lang,
        target_language="vi",
        domain=domain,
        content_type=content_type,
        register=register,
        isochrony_policy=TranslationIsochronyPolicy(
            prefer_concise_vietnamese=True,
            max_expansion_ratio_warning=DEFAULT_EXPANSION_WARNING_RATIO,
        ),
        evidence={
            "technical_score": tech_score,
            "ai_systems_score": ai_score,
            "wuxia_score": wuxia_score,
            "entertainment_score": ent_score,
            "segment_count": len(texts),
        },
    )


def classify_proper_noun_type(term: str) -> TermType:
    canon = canonicalize_term(term)
    low = canon.lower()
    if low in _KNOWN_BRAND_TERMS:
        return _KNOWN_BRAND_TERMS[low][1]
    if re.search(r"\bAPIs?\b", canon):
        return "api"
    if re.search(r"\bSDKs?\b", canon):
        return "sdk"
    if re.match(r"^[A-Z0-9/.-]{2,}s?$", canon):
        return "acronym"
    if re.match(r"^[A-Z][A-Za-z0-9]+[A-Z][A-Za-z0-9]*$", canon) or re.search(r"\.(?:js|ts|py|rs|go|io|ai)$", canon):
        return "framework"
    return "product"


def extract_proper_noun_entries(
    texts: list[str],
    enrolled_names: Optional[list[str]] = None,
) -> list[TermLedgerEntry]:
    acc: dict[str, tuple[str, TermType, set[int], float]] = {}

    def _add(raw_term: str, t_type: TermType, seg_idx: int, conf: float) -> None:
        canon = canonicalize_term(raw_term)
        if not canon:
            return
        key = normalize_term(canon)
        if key in acc:
            src0, tp0, ev0, cf0 = acc[key]
            ev0.add(seg_idx)
            acc[key] = (src0, tp0, ev0, max(cf0, conf))
        else:
            acc[key] = (canon, t_type, {seg_idx}, conf)

    # 1. Enrolled character names (from SpeakerTracker / Cast UI)
    for raw_name in enrolled_names or []:
        clean_name = re.sub(r"\s*\([^)]*\)\s*$", "", (raw_name or "").strip()).strip()
        if len(clean_name) >= 2 and not _GENERIC_SPEAKER_TAG_RE.match(clean_name):
            for idx, txt in enumerate(texts):
                if _contains_whole_term(txt, clean_name):
                    _add(clean_name, "person", idx, 0.98)

    # 2. Structured technical & proper-noun patterns per segment
    for idx, txt in enumerate(texts):
        if not txt:
            continue
        raw_hits: list[tuple[str, TermType, float]] = []

        for m in _API_SDK_RE.finditer(txt):
            term = canonicalize_term(m.group(0))
            first_tok = term.split()[0]
            if first_tok in _COMMON_CAPITALIZED_WORDS and first_tok.upper() not in ("REST", "HTTP", "JSON", "WEB"):
                # Avoid capturing "The API" -> keep just "API"
                tail = " ".join(term.split()[1:])
                if tail:
                    term = tail
            tp: TermType = "api" if "API" in term else "sdk"
            raw_hits.append((term, tp, 0.96))

        for m in _VERSIONED_TECH_RE.finditer(txt):
            raw_hits.append((canonicalize_term(m.group(0)), "product", 0.95))

        for m in _CAMEL_OR_DOT_FRAMEWORK_RE.finditer(txt):
            term = canonicalize_term(m.group(0))
            raw_hits.append((term, classify_proper_noun_type(term), 0.92))

        for m in _ACRONYM_RE.finditer(txt):
            term = canonicalize_term(m.group(0))
            bare = term[:-1] if term.endswith("s") and len(term) > 3 else term
            if bare.upper() in _ACRONYM_STOP_WORDS:
                continue
            raw_hits.append((term, "acronym", 0.90))

        # Known tech brands/frameworks case-sensitively or whole-word matched
        for low_k, (canon_brand, brand_type) in _KNOWN_BRAND_TERMS.items():
            if _contains_whole_term_case_sensitive(txt, canon_brand):
                raw_hits.append((canon_brand, brand_type, 0.91))

        # Vocative & mid-sentence personal names (e.g. "Phil", "Becca", "Sarah Connor")
        for m in _VOCATIVE_NAME_RE.finditer(txt):
            nm = m.group(1)
            if nm not in _COMMON_CAPITALIZED_WORDS and nm.upper() not in _ACRONYM_STOP_WORDS:
                raw_hits.append((nm, "person", 0.86))

        for m in _MIDSENTENCE_PROPER_RE.finditer(txt):
            w1, w2 = m.group(1), m.group(2)
            if w1 in _COMMON_CAPITALIZED_WORDS:
                continue
            if w2 and w2 not in _COMMON_CAPITALIZED_WORDS:
                raw_hits.append((f"{w1} {w2}", "person", 0.88))
            elif w1.lower() not in _KNOWN_BRAND_TERMS:
                raw_hits.append((w1, "person", 0.82))

        # Deduplicate contained shorter matches inside the same segment (e.g. keep "Gemini Live API" over "API")
        unique_seg = _remove_contained_hits(raw_hits)
        for term, tp, cf in unique_seg:
            _add(term, tp, idx, cf)

    return [
        TermLedgerEntry(
            source=src,
            canonical_source=src,
            type=tp,
            policy="preserve",
            evidence_segment_indexes=sorted(ev),
            confidence=cf,
        )
        for src, tp, ev, cf in acc.values()
    ]


def extract_ambiguous_term_entries(
    texts: list[str],
    content_type: DomainContentType,
) -> list[TermLedgerEntry]:
    if content_type == "wuxia_historical":
        policies = WUXIA_GLOSSARY_POLICIES
    elif content_type in ("ai_systems", "technical_tutorial"):
        policies = AMBIGUOUS_TECHNICAL_TERM_POLICIES
    else:
        return []

    evidence_by_src: dict[str, tuple[AmbiguousTechnicalTermPolicy, set[int]]] = {}
    for idx, txt in enumerate(texts):
        if not txt:
            continue
        for pol in policies:
            if any(_contains_whole_term(txt, alias) for alias in pol.aliases):
                key = normalize_term(pol.source)
                if key not in evidence_by_src:
                    evidence_by_src[key] = (pol, {idx})
                else:
                    evidence_by_src[key][1].add(idx)

    return [
        TermLedgerEntry(
            source=pol.source,
            canonical_source=pol.source,
            type="ambiguous",
            policy=pol.policy,
            preferred_vi=pol.preferred_vi,
            forbidden_vi=list(pol.forbidden_vi),
            aliases=list(pol.aliases),
            evidence_segment_indexes=sorted(ev),
            confidence=pol.confidence,
        )
        for pol, ev in evidence_by_src.values()
    ]


def serialize_term_ledger(ledger: TermLedger) -> str:
    """Serialize `TermLedger` entries to compact JSON for `vod_media.term_ledger_json`."""
    return json.dumps(
        [
            {
                "source": e.source,
                "canonical_source": e.canonical_source,
                "type": e.type,
                "policy": e.policy,
                "preferred_vi": e.preferred_vi,
                "forbidden_vi": e.forbidden_vi,
                "aliases": e.aliases,
                "confidence": e.confidence,
            }
            for e in ledger.entries
        ],
        ensure_ascii=False,
    )


def deserialize_term_ledger(raw_json: str) -> TermLedger:
    """Restore a persisted `TermLedger` from `vod_media.term_ledger_json`."""
    try:
        items = json.loads(raw_json or "[]")
    except Exception:
        items = []
    entries = [
        TermLedgerEntry(
            source=str(it.get("source") or ""),
            canonical_source=str(it.get("canonical_source") or it.get("source") or ""),
            type=it.get("type", "product"),
            policy=it.get("policy", "preserve"),
            preferred_vi=it.get("preferred_vi"),
            forbidden_vi=list(it.get("forbidden_vi") or []),
            aliases=list(it.get("aliases") or []),
            evidence_segment_indexes=[0],
            confidence=float(it.get("confidence", 0.85)),
        )
        for it in items
        if isinstance(it, dict) and it.get("source")
    ]
    return create_term_ledger(entries)


def compute_context_hash(profile: TranslationContextProfile, ledger: TermLedger) -> str:
    payload = {
        "content_type": profile.content_type,
        "terms": [
            {
                "s": e.canonical_source,
                "p": e.policy,
                "vi": e.preferred_vi or "",
            }
            for e in sorted(ledger.entries, key=lambda x: x.canonical_source.lower())
        ],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compute_segment_context_hash(
    profile: TranslationContextProfile,
    ledger: TermLedger,
    segment_text: str,
    extra_salt: str = "",
) -> str:
    """
    Compute a deterministic, sliding-window-invariant context hash for a single segment:
    Hashes `(content_type, extra_salt, relevant_terms_appearing_in_segment_text)` so rewinding
    to any timestamp hits SQLite `DubCache` regardless of how adjacent window boundaries shift.
    """
    relevant = [e for e in ledger.entries if _source_contains_entry(segment_text, e)]
    payload = {
        "content_type": profile.content_type,
        "salt": extra_salt,
        "terms": [
            {
                "s": e.canonical_source,
                "p": e.policy,
                "vi": e.preferred_vi or "",
            }
            for e in sorted(relevant, key=lambda x: x.canonical_source.lower())
        ],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def analyze_translation_context(
    texts: list[str],
    media_id: str = "default",
    source_lang: str = "auto",
    enrolled_names: Optional[list[str]] = None,
    domain_hint: str = "",
) -> TranslationContextAnalysis:
    profile = build_translation_context_profile(
        texts=texts,
        media_id=media_id,
        source_lang=source_lang,
        domain_hint=domain_hint,
    )
    proper_entries = extract_proper_noun_entries(texts, enrolled_names=enrolled_names)
    ambiguous_entries = extract_ambiguous_term_entries(texts, profile.content_type)
    ledger = create_term_ledger(proper_entries + ambiguous_entries)
    ctx_hash = compute_context_hash(profile, ledger)
    return TranslationContextAnalysis(
        profile=profile,
        term_ledger=ledger,
        proper_noun_count=len(proper_entries),
        ambiguous_term_count=len(ambiguous_entries),
        top_terms=[e.source for e in ledger.entries[:12]],
        context_hash=ctx_hash,
    )


def create_placeholder_plan(texts: list[str], term_ledger: TermLedger) -> PlaceholderPlan:
    preserve_candidates = [
        e
        for e in term_ledger.entries
        if e.policy == "preserve"
        and e.type in ("brand", "product", "framework", "api", "sdk", "acronym", "person")
    ]
    preserve_candidates.sort(key=lambda e: (-len(e.source), -e.confidence, e.source.lower()))
    preserve_candidates = preserve_candidates[:MAX_PLACEHOLDERS_PER_BATCH]

    all_placeholders = [
        PlaceholderEntry(
            placeholder=f"__VD_TERM_{idx + 1:03d}__",
            source=entry.source,
            type=entry.type,
            index=idx + 1,
        )
        for idx, entry in enumerate(preserve_candidates)
    ]

    used: set[str] = set()
    protected_texts: list[str] = []
    for txt in texts:
        cur = txt
        for ph in all_placeholders:
            nxt = _replace_whole_term_case_sensitive(cur, ph.source, ph.placeholder)
            if nxt != cur:
                used.add(ph.placeholder)
                cur = nxt
        protected_texts.append(cur)

    active = [ph for ph in all_placeholders if ph.placeholder in used]
    return PlaceholderPlan(placeholders=active, protected_texts=protected_texts)


def restore_placeholders(text: str, placeholders: list[PlaceholderEntry]) -> str:
    if not text or not placeholders:
        return text
    out = text
    by_idx: dict[int, str] = {}
    for ph in placeholders:
        out = out.replace(ph.placeholder, ph.source)
        by_idx[ph.index] = ph.source

    # Tolerant fallback if NMT altered casing or injected spaces inside `__VD_TERM_001__`
    if "vd" in out.lower() and "term" in out.lower():
        def _repl(m: re.Match) -> str:
            idx = int(m.group(1))
            return by_idx.get(idx, m.group(0))

        out = _PLACEHOLDER_RESTORE_RE.sub(_repl, out)
    return out


def score_mqm_issues(issues: list[MQMIssue]) -> int:
    penalty = sum(_SEVERITY_PENALTY.get(i.severity, 5) for i in issues)
    return max(0, 100 - penalty)


def summarize_mqm_issues(issues: list[MQMIssue]) -> dict[str, int]:
    summary = {"critical": 0, "major": 0, "minor": 0, "punctuation": 0}
    for iss in issues:
        summary[iss.severity] = summary.get(iss.severity, 0) + 1
    return summary


def compute_expansion_ratio(source_text: str, vi_text: str) -> float:
    src_len = len(re.sub(r"\s+", "", source_text or ""))
    vi_len = len(re.sub(r"\s+", "", vi_text or ""))
    if src_len <= 0:
        return 1.0
    return round(vi_len / float(src_len), 3)


def critique_translations(
    source_texts: list[str],
    translated_texts: list[str],
    analysis: Optional[TranslationContextAnalysis] = None,
    durations_s: Optional[list[Optional[float]]] = None,
) -> tuple[list[MQMSegmentScore], dict]:
    scores: list[MQMSegmentScore] = []
    warn_ratio = (
        analysis.profile.isochrony_policy.max_expansion_ratio_warning
        if analysis is not None
        else DEFAULT_EXPANSION_WARNING_RATIO
    )

    for idx, src in enumerate(source_texts):
        vi = (translated_texts[idx] if idx < len(translated_texts) else "").strip()
        dur = durations_s[idx] if durations_s and idx < len(durations_s) else None
        issues: list[MQMIssue] = []
        exp_ratio = compute_expansion_ratio(src, vi)

        if not vi:
            issues.append(
                MQMIssue(
                    segment_index=idx,
                    type="empty_translation",
                    severity="critical",
                    message="Translated text is empty.",
                )
            )
            scores.append(MQMSegmentScore(segment_index=idx, score=score_mqm_issues(issues), issues=issues, expansion_ratio=exp_ratio))
            continue

        if analysis is not None:
            for entry in analysis.term_ledger.entries:
                if not _source_contains_entry(src, entry):
                    continue
                # 1. Forbidden domain mistranslation check
                for forbidden in entry.forbidden_vi:
                    if _contains_vietnamese_term(vi, forbidden):
                        issues.append(
                            MQMIssue(
                                segment_index=idx,
                                type="forbidden_translation",
                                severity="critical",
                                message=f'Forbidden translation "{forbidden}" used for "{entry.source}".',
                                source_term=entry.source,
                                expected=entry.preferred_vi or entry.source,
                                actual=forbidden,
                                evidence=vi,
                            )
                        )
                # 2. Name / technical identifier preservation check
                if entry.policy in ("preserve", "preserve_with_vi_hint"):
                    variants = [entry.source, entry.canonical_source, *entry.aliases]
                    if entry.preferred_vi:
                        variants.append(entry.preferred_vi)
                    if not any(_contains_whole_term(vi, v) for v in variants if v):
                        sev: MQMSeverity = (
                            "critical"
                            if entry.type in ("api", "sdk", "acronym", "person")
                            else "major"
                        )
                        issues.append(
                            MQMIssue(
                                segment_index=idx,
                                type="name_preservation",
                                severity=sev,
                                message=f'Preserved term "{entry.source}" missing from Vietnamese output.',
                                source_term=entry.source,
                                expected=entry.preferred_vi or entry.source,
                                evidence=vi,
                            )
                        )
                # 3. Domain terminology consistency check
                if entry.policy == "translate" and entry.preferred_vi:
                    if not _contains_vietnamese_term(vi, entry.preferred_vi):
                        issues.append(
                            MQMIssue(
                                segment_index=idx,
                                type="terminology_consistency",
                                severity="major",
                                message=f'Term "{entry.source}" should translate consistently as "{entry.preferred_vi}".',
                                source_term=entry.source,
                                expected=entry.preferred_vi,
                                evidence=vi,
                            )
                        )

        # 4. Isochrony expansion ratio check (>1.35x warning, >=1.65x major)
        src_comparable = len(re.sub(r"\s+", "", src or ""))
        vi_comparable = len(re.sub(r"\s+", "", vi))
        if src_comparable >= MIN_TEXT_FOR_EXPANSION_CHECK and exp_ratio >= warn_ratio:
            sev_exp: MQMSeverity = (
                "major"
                if (exp_ratio >= MAX_MAJOR_EXPANSION_RATIO or (dur is not None and dur < 3.0 and vi_comparable > 95))
                else "minor"
            )
            issues.append(
                MQMIssue(
                    segment_index=idx,
                    type="over_expansion",
                    severity=sev_exp,
                    message=f"Vietnamese translation is {exp_ratio:.2f}x source length (isochrony warning >= {warn_ratio:.2f}x).",
                    actual=f"{exp_ratio:.2f}",
                    evidence=vi,
                )
            )

        deduped = _dedupe_issues(issues)
        scores.append(
            MQMSegmentScore(
                segment_index=idx,
                score=score_mqm_issues(deduped),
                issues=deduped,
                expansion_ratio=exp_ratio,
            )
        )

    all_issues = [iss for sc in scores for iss in sc.issues]
    avg_score = 100 if not scores else round(sum(sc.score for sc in scores) / len(scores))
    summary = {
        "total_issues": len(all_issues),
        "by_severity": summarize_mqm_issues(all_issues),
        "average_score": avg_score,
    }
    return scores, summary


def judge_and_patch_translations(
    source_texts: list[str],
    translated_texts: list[str],
    analysis: Optional[TranslationContextAnalysis] = None,
    durations_s: Optional[list[Optional[float]]] = None,
    max_patch_rounds: int = 2,
) -> tuple[list[JudgedSegment], dict]:
    """
    Deterministic MQM Judge & Auto-Patcher:
    Critiques translated segments and applies up to `max_patch_rounds` deterministic fixes
    for domain mistranslations (`forbidden_vi -> preferred_vi`) and leaked raw terms.
    """
    current_vi = [t for t in translated_texts]
    patched_flags = [False] * len(current_vi)
    patch_rounds = [0] * len(current_vi)
    rounds = max(0, min(int(max_patch_rounds), 2))

    scores, summary = critique_translations(source_texts, current_vi, analysis, durations_s)

    for r_idx in range(1, rounds + 1):
        changed_any = False
        for sc in scores:
            i = sc.segment_index
            txt = current_vi[i]
            new_txt = txt
            for iss in sc.issues:
                if iss.severity not in ("critical", "major"):
                    continue
                entry = _find_entry(analysis, iss.source_term) if (analysis and iss.source_term) else None
                if iss.type == "forbidden_translation" and iss.actual and iss.expected:
                    new_txt = _replace_case_aware_vi(new_txt, iss.actual, iss.expected)
                elif iss.type == "terminology_consistency" and iss.expected and entry is not None:
                    # Replace raw untranslated English term if NMT left it in English
                    for cand in (entry.source, entry.canonical_source, *entry.aliases):
                        new_txt = _replace_whole_term_loose(new_txt, cand, iss.expected)
            if new_txt != txt:
                new_txt = re.sub(r"\b(tác nhân AI)\s+AI\b", r"\1", new_txt, flags=re.IGNORECASE)
                new_txt = re.sub(r"\bAI\s+(tác nhân AI)\b", r"\1", new_txt, flags=re.IGNORECASE)
                current_vi[i] = new_txt
                patched_flags[i] = True
                patch_rounds[i] = r_idx
                changed_any = True

        if not changed_any:
            break
        scores, summary = critique_translations(source_texts, current_vi, analysis, durations_s)

    judged = [
        JudgedSegment(
            segment_index=i,
            source_text=source_texts[i],
            translated_text=current_vi[i],
            patched=patched_flags[i],
            patch_rounds=patch_rounds[i],
            quality_score=scores[i].score,
            quality_issues=scores[i].issues,
            expansion_ratio=scores[i].expansion_ratio,
        )
        for i in range(len(source_texts))
    ]
    return judged, summary


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        c = canonicalize_term(v)
        k = c.lower()
        if c and k not in seen:
            seen.add(k)
            out.append(c)
    return out


def _remove_contained_hits(hits: list[tuple[str, TermType, float]]) -> list[tuple[str, TermType, float]]:
    dedup: dict[str, tuple[str, TermType, float]] = {}
    for term, tp, cf in hits:
        k = normalize_term(term)
        if k not in dedup or cf > dedup[k][2]:
            dedup[k] = (term, tp, cf)
    items = list(dedup.values())
    return [
        (term, tp, cf)
        for (term, tp, cf) in items
        if not any(
            other_term != term
            and len(other_term) > len(term)
            and _contains_whole_term(other_term, term)
            for (other_term, _, _) in items
        )
    ]


def _source_contains_entry(source_text: str, entry: TermLedgerEntry) -> bool:
    variants = [entry.source, entry.canonical_source, *entry.aliases]
    return any(_contains_whole_term(source_text, v) for v in variants if v)


def _contains_whole_term(text: str, term: str) -> bool:
    clean = canonicalize_term(term)
    if not clean or not text:
        return False
    if _CJK_ADJ_RE.search(clean):
        return clean in text
    escaped = re.sub(r"\\\s+", r"\\s+", re.escape(clean))
    if clean.isascii():
        pat = re.compile(rf"(?<![A-Za-z0-9_/-]){escaped}(?![A-Za-z0-9_/-])", re.IGNORECASE)
    else:
        pat = re.compile(rf"(?<![A-Za-zÀ-ỹА-яЁё0-9_/-]){escaped}(?![A-Za-zÀ-ỹА-яЁё0-9_/-])", re.IGNORECASE)
    return bool(pat.search(text))


def _contains_whole_term_case_sensitive(text: str, term: str) -> bool:
    clean = canonicalize_term(term)
    if not clean or not text:
        return False
    if _CJK_ADJ_RE.search(clean):
        return clean in text
    escaped = re.sub(r"\\\s+", r"\\s+", re.escape(clean))
    if clean.isascii():
        pat = re.compile(rf"(?<![A-Za-z0-9_/-]){escaped}(?![A-Za-z0-9_/-])")
    else:
        pat = re.compile(rf"(?<![A-Za-zÀ-ỹА-яЁё0-9_/-]){escaped}(?![A-Za-zÀ-ỹА-яЁё0-9_/-])")
    return bool(pat.search(text))


def _replace_whole_term_case_sensitive(text: str, source: str, placeholder: str) -> str:
    clean = canonicalize_term(source)
    if not clean or not text:
        return text
    escaped = re.sub(r"\\\s+", r"\\s+", re.escape(clean))
    if clean.isascii():
        pat = re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])")
    else:
        pat = re.compile(rf"(?<![A-Za-zÀ-ỹА-яЁё0-9_]){escaped}(?![A-Za-zÀ-ỹА-яЁё0-9_])")

    def _repl(m: re.Match) -> str:
        s_idx, e_idx = m.start(), m.end()
        left_pad = " " if (s_idx > 0 and _CJK_ADJ_RE.match(text[s_idx - 1])) else ""
        right_pad = " " if (e_idx < len(text) and _CJK_ADJ_RE.match(text[e_idx])) else ""
        return f"{left_pad}{placeholder}{right_pad}"

    return pat.sub(_repl, text)


def _replace_whole_term_loose(text: str, source: str, replacement: str) -> str:
    clean = canonicalize_term(source)
    if not clean or not text:
        return text
    if _CJK_ADJ_RE.search(clean):
        return text.replace(clean, f" {replacement} ")
    escaped = re.sub(r"\\\s+", r"\\s+", re.escape(clean))
    if clean.isascii():
        pat = re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)
    else:
        pat = re.compile(rf"(?<![A-Za-zÀ-ỹА-яЁё0-9_]){escaped}(?![A-Za-zÀ-ỹА-яЁё0-9_])", re.IGNORECASE)
    return pat.sub(replacement, text)


def _contains_vietnamese_term(text: str, term: str) -> bool:
    norm_t = _normalize_vi(text)
    norm_q = _normalize_vi(term)
    if not norm_q:
        return False
    pat = re.compile(rf"(?<!\w){re.escape(norm_q)}(?!\w)", re.IGNORECASE)
    return bool(pat.search(norm_t))


def _replace_case_aware_vi(text: str, actual: str, expected: str) -> str:
    clean = actual.strip()
    if not clean:
        return text
    escaped = re.sub(r"\\\s+", r"\\s+", re.escape(clean))
    pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)

    def _sub(m: re.Match) -> str:
        orig = m.group(0)
        if orig and orig[0].isupper() and not expected[0].isupper():
            return expected[0].upper() + expected[1:]
        return expected

    return pat.sub(_sub, text)


def _normalize_vi(text: str) -> str:
    s = re.sub(r"[“”\"'`]", "", (text or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _find_entry(analysis: TranslationContextAnalysis, source_term: str) -> Optional[TermLedgerEntry]:
    target = normalize_term(source_term)
    for e in analysis.term_ledger.entries:
        if (
            normalize_term(e.source) == target
            or normalize_term(e.canonical_source) == target
            or any(normalize_term(a) == target for a in e.aliases)
        ):
            return e
    return None


def _dedupe_issues(issues: list[MQMIssue]) -> list[MQMIssue]:
    seen: set[str] = set()
    out: list[MQMIssue] = []
    for iss in issues:
        key = f"{iss.segment_index}|{iss.type}|{iss.source_term or ''}|{iss.actual or ''}|{iss.expected or ''}"
        if key not in seen:
            seen.add(key)
            out.append(iss)
    return out
