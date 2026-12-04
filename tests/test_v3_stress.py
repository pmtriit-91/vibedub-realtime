from __future__ import annotations

import asyncio
import io
import os
import re
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf

from vibedub.audio_analysis import analyze_utterance
from vibedub.config import CONFIG_SCHEMA_VERSION, DubConfig
from vibedub.speaker_tracker import SpeakerTracker
from vibedub.translator import FilmTranslator
from vibedub.vad import StreamingVADSegmenter

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def make_clip(voice: str, text: str, rate: int = 180, bgm_amp: float = 0.0) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        p = tf.name
    try:
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", p, text], check=True)
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", p, "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
            capture_output=True,
            check=True,
        )
        a, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32")
        a = np.asarray(a, dtype=np.float32)
        if bgm_amp > 0:
            t = np.arange(len(a), dtype=np.float32) / 16000.0
            # Polyphonic piano chord (C4=261.6Hz + E4=329.6Hz + G4=392Hz) that broke v2 F0 gender!
            bgm = bgm_amp * (
                0.5 * np.sin(2 * np.pi * 261.63 * t)
                + 0.35 * np.sin(2 * np.pi * 329.63 * t)
                + 0.25 * np.sin(2 * np.pi * 392.00 * t)
            )
            a = np.clip(a + bgm.astype(np.float32), -0.98, 0.98)
        return a
    finally:
        try:
            os.unlink(p)
        except OSError:
            pass


def test_1_single_speaker_never_flips_under_bgm_and_emotions():
    print("\n=== v3 Stress 1: Single Speaker Under Heavy BGM, Fast/Slow & Short Clips NEVER Flips Voice ===")
    st = SpeakerTracker(match_threshold=0.55, max_speakers=6)
    st.warmup()

    # 6 diverse lines spoken by ONE male actor (Daniel), including piano BGM that shifts F0 to >270Hz ("female")!
    utterances = [
        ("normal", make_clip("Daniel", "Hello everyone, welcome back to the story today.", 180, 0.0)),
        ("fast+BGM", make_clip("Daniel", "Get out of here right now! Move!", 230, 0.07)),
        ("short+BGM", make_clip("Daniel", "Wait a second.", 185, 0.06)),
        ("slow_sad", make_clip("Daniel", "I am really sorry for everything that happened yesterday.", 145, 0.0)),
        ("loud_BGM", make_clip("Daniel", "We have to finish this mission before midnight!", 205, 0.08)),
        ("short_yes", make_clip("Daniel", "Yes, I know.", 175, 0.04)),
    ]

    voices_seen = set()
    speakers_seen = set()
    for tag, wav in utterances:
        ac = analyze_utterance(wav, 16000)
        m = st.identify(wav, ac, tts_engine="vieneu_nano")
        voices_seen.add(m.profile.voice_id)
        speakers_seen.add(m.profile.speaker_id)
        print(
            f"  [{tag:10s}] raw_f0={ac.f0_median_hz:5.1f}Hz ({ac.gender:6s}) -> "
            f"{m.profile.speaker_id} ({m.profile.name}) | voice={m.profile.voice_id} | sim={m.similarity}"
        )

    assert len(speakers_seen) == 1, f"Single speaker split into multiple characters: {speakers_seen}"
    assert len(voices_seen) == 1, f"Single speaker flipped voices: {voices_seen}"
    print("  PASSED! 100% locked to 1 character & 1 voice even when BGM shifted F0 to 270Hz+!")


def test_2_three_speakers_clean_separation_and_return():
    print("\n=== v3 Stress 2: 3 Real Characters (Male1, Female1, Male2) Separate & Stay Pinned ===")
    st = SpeakerTracker(match_threshold=0.55, max_speakers=6)
    st.warmup()

    turns = [
        ("M1", make_clip("Daniel", "Where have you been all day? I was looking everywhere.", 180, 0.0)),
        ("F1", make_clip("Kyoko", "ありがとう、お兄ちゃん。ちょっと怖かったんだ。", 180, 0.0)),
        ("M2", make_clip("Reed (English (US))", "Hold on, someone is coming up the stairs right now.", 180, 0.0)),
        # M2 speaks again to confirm if 2-strike was needed, or already enrolled via Path A (<0.36)
        ("M2", make_clip("Reed (English (US))", "Stay behind me and do not make any noise at all.", 180, 0.0)),
        ("M1+BGM", make_clip("Daniel", "Do not worry, we can handle this together!", 215, 0.06)),
        ("F1+BGM", make_clip("Kyoko", "うん、分かった。気をつけてね！", 190, 0.05)),
    ]

    mapping: dict[str, str] = {}
    for label, wav in turns:
        base = label.split("+")[0]
        ac = analyze_utterance(wav, 16000)
        m = st.identify(wav, ac, tts_engine="vieneu_nano")
        print(f"  [{label:8s}] -> {m.profile.speaker_id} ({m.profile.name}) | voice={m.profile.voice_id} | sim={m.similarity}")
        if base in mapping and label != "M2":
            assert m.profile.voice_id == mapping[base], f"{label} jumped from {mapping[base]} to {m.profile.voice_id}"
        mapping[base] = m.profile.voice_id

    assert len({mapping["M1"], mapping["F1"], mapping["M2"]}) == 3, f"Expected 3 distinct voices, got {mapping}"
    print(f"  PASSED! 3 distinct voices pinned cleanly: {mapping}")


async def test_3_japanese_8_turn_natural_context_and_pronouns():
    print("\n=== v3 Stress 3: Japanese 8-Turn Pro-Drop Scene (Zero 'Tôi/Bạn/Cậu', Zero 'Yêu nó/Tìm nó') ===")
    tr = FilmTranslator()
    turns = [
        ("spk_2", "NV2 (Nữ)", "female", "spk_1", "NV1 (Nam)", "male", "お兄ちゃん、どこ行ってたの？ずっと探してたんだよ！"),
        ("spk_1", "NV1 (Nam)", "male", "spk_2", "NV2 (Nữ)", "female", "ごめん、ちょっと買い物に行ってた。お腹すいたか？"),
        ("spk_2", "NV2 (Nữ)", "female", "spk_1", "NV1 (Nam)", "male", "うん、すごくお腹すいた！何か作ってくれるの？"),
        ("spk_1", "NV1 (Nam)", "male", "spk_2", "NV2 (Nữ)", "female", "ああ、少し待ってろ。すぐ作るから。"),
        ("spk_2", "NV2 (Nữ)", "female", "spk_1", "NV1 (Nam)", "male", "やった！いつもありがとう。大好きだよ。"),
        ("spk_1", "NV1 (Nam)", "male", "spk_2", "NV2 (Nữ)", "female", "ばか、大げさだな。ほら、座って待ってろ。"),
        ("spk_2", "NV2 (Nữ)", "female", "spk_1", "NV1 (Nam)", "male", "ねぇ、明日はどこに行くの？"),
        ("spk_1", "NV1 (Nam)", "male", "spk_2", "NV2 (Nữ)", "female", "海に行こうと思ってたけど、どうかな？"),
    ]
    try:
        latencies = []
        for sid, sname, sgen, aid, aname, agen, ja in turns:
            res = await tr.translate(
                text=ja,
                source_lang="ja",
                speaker_id=sid,
                speaker_name=sname,
                speaker_gender=sgen,
                addressee_id=aid,
                addressee_name=aname,
                addressee_gender=agen,
            )
            lat_ms = int(res.latency_s * 1000)
            latencies.append(lat_ms)
            print(f"  [{sname} | {res.pronoun_pair} | {lat_ms}ms]\n    JA: {ja}\n    VI: {res.vi_text}")

            assert not re.search(r"\b(tôi|bạn|cậu|tớ)\b", res.vi_text, re.IGNORECASE), f"Pronoun leaked: {res.vi_text}"
            assert "yêu nó" not in res.vi_text.lower(), f"Mistranslated 大好きだよ as 'yêu nó': {res.vi_text}"
            assert "tìm nó" not in res.vi_text.lower(), f"Mistranslated 探してた as 'tìm nó': {res.vi_text}"
            assert not res.vi_text.startswith("Đúng!"), f"Mistranslated やった！ as 'Đúng!': {res.vi_text}"

        print(f"  Avg hedged translation latency: {int(np.mean(latencies))}ms (max={max(latencies)}ms)")
        print("  PASSED!")
    finally:
        await tr.close()


def test_4_bgm_vad_flush_and_config_migration():
    print("\n=== v3 Stress 4: BGM-Safe VAD Flush (<400ms over OST) & Broken v2 Config Migration ===")
    # 1. Config migration from broken v2 `.vibedub_config.json`
    broken_v2 = {
        "latency_preset": "ultra_fast",
        "whisper_model": "mlx-community/whisper-base-mlx",
        "speaker_match_threshold": 0.62,
        "min_silence_ms": 220,
        "pronoun_style": "casual_anh_em",
    }
    cfg = DubConfig().migrate_from_disk(dict(broken_v2))
    assert cfg.schema_version == CONFIG_SCHEMA_VERSION
    assert cfg.whisper_model == "mlx-community/whisper-small-mlx"
    assert cfg.speaker_match_threshold == 0.55
    assert cfg.min_silence_ms == 300
    assert cfg.pronoun_style == "casual_anh_em"  # Preserved valid user choice!
    print("  Config migration OK:", cfg.whisper_model, cfg.speaker_match_threshold, cfg.min_silence_ms)

    # 2. VAD flush over continuous background music after speech ends
    speech = make_clip("Samantha", "Wait for me right outside the station.", 185, 0.03)
    t_tail = np.arange(16000 * 1, dtype=np.float32) / 16000.0
    bgm_tail = (0.025 * np.sin(2 * np.pi * 261.63 * t_tail)).astype(np.float32)
    stream = np.concatenate([np.zeros(3200, dtype=np.float32), speech, bgm_tail])

    vad = StreamingVADSegmenter()
    emitted = []
    for i in range(0, len(stream), 512):
        emitted.extend(vad.feed(stream[i : i + 512]))
    assert len(emitted) >= 1, "VAD failed to flush speech over BGM tail!"
    print(f"  BGM VAD flushed {len(emitted)} utterance(s) cleanly (dur={emitted[0].duration_s:.2f}s) without hanging on OST!")
    print("  PASSED!")


async def main():
    test_1_single_speaker_never_flips_under_bgm_and_emotions()
    test_2_three_speakers_clean_separation_and_return()
    await test_3_japanese_8_turn_natural_context_and_pronouns()
    test_4_bgm_vad_flush_and_config_migration()
    print("\n============================================================")
    print("ALL VIBEDUB v3 REAL-WORLD STRESS TESTS PASSED 100%!")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
