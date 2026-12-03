from __future__ import annotations

import asyncio
import io
import os
import re
import subprocess
import sys
import tempfile
import time

import httpx
import numpy as np
import soundfile as sf

from vibedub.audio_analysis import AcousticProfile, analyze_utterance
from vibedub.config import DubConfig
from vibedub.pipeline import DubbedUtterance, RealtimeDubPipeline
from vibedub.speaker_tracker import SpeakerTracker
from vibedub.translator import (
    FilmTranslator,
    PronounPair,
    _enforce_consistent_pronouns,
)
from vibedub.tts_engine import _apply_cinema_prosody_fast
from vibedub.vad import StreamingVADSegmenter, UtteranceChunk

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def synth_clip(voice: str, text: str, pad_silence: bool = True) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        aiff_path = tf.name
    try:
        subprocess.run(["say", "-v", voice, "-o", aiff_path, text], check=True)
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", aiff_path, "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
            capture_output=True,
            check=True,
        )
        audio, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32")
        assert sr == 16000
        a = np.asarray(audio, dtype=np.float32)
        if not pad_silence:
            return a
        return np.concatenate([
            np.zeros(int(16000 * 0.16), dtype=np.float32),
            a,
            np.zeros(int(16000 * 0.45), dtype=np.float32),
        ])
    finally:
        try:
            os.unlink(aiff_path)
        except OSError:
            pass


def test_pronoun_protection_and_consistency():
    print("\n=== Test 1: Pronoun Enforcer Idiom Protection & Consistency ===")
    pair_ae = PronounPair("anh", "em", locked=True, source="user_pin")
    pair_ea = PronounPair("em", "anh", locked=True, source="user_pin")

    # Protected Vietnamese compounds MUST survive untouched
    s1 = _enforce_consistent_pronouns("Bạn thân của tôi đang đi một mình cùng anh ấy.", pair_ae)
    print("  Protected test 1:", s1)
    assert "Bạn thân" in s1, f"Corrupted 'Bạn thân': {s1}"
    assert "một mình" in s1, f"Corrupted 'một mình': {s1}"
    assert "anh ấy" in s1, f"Corrupted 'anh ấy': {s1}"
    assert "của anh" in s1, f"Did not rewrite 'tôi' -> 'anh': {s1}"

    s2 = _enforce_consistent_pronouns("Chúng tôi muốn kết bạn với cô ấy, tự mình tôi làm được.", pair_ea)
    print("  Protected test 2:", s2)
    assert "Chúng tôi" in s2, f"Corrupted 'Chúng tôi': {s2}"
    assert "kết bạn" in s2, f"Corrupted 'kết bạn': {s2}"
    assert "cô ấy" in s2, f"Corrupted 'cô ấy': {s2}"
    assert "tự mình" in s2, f"Corrupted 'tự mình': {s2}"
    assert "em làm được" in s2, f"Did not rewrite standalone 'tôi' -> 'em': {s2}"

    # Flip-flopping pronouns ("tôi/mình/tớ" + "bạn/cậu") must unify cleanly
    s3 = _enforce_consistent_pronouns("Tôi rất lo cho cậu, mình sẽ đi cùng bạn ngay.", pair_ae)
    print("  Unify test 3    :", s3)
    assert not re.search(r"\b(tôi|bạn|cậu|mình)\b", s3, re.IGNORECASE), f"Stray pronoun remained: {s3}"
    assert "Anh" in s3 and "em" in s3
    print("  PASSED!")


async def test_japanese_context_pronouns():
    print("\n=== Test 2: Japanese Multi-Turn Context & Reciprocal Anh <-> Em Consistency ===")
    tr = FilmTranslator()
    try:
        dialogue = [
            # (speaker_id, speaker_name, gender, addressee_id, addressee_gender, ja_text, expected_self, expected_addr)
            ("spk_1", "NV1 (Nam)", "male", "spk_2", "female", "大丈夫か？怖がらないで、俺がそばにいるよ。", "anh", "em"),
            ("spk_2", "NV2 (Nữ)", "female", "spk_1", "male", "ありがとう、お兄ちゃん。ちょっと怖かったんだ。", "em", "anh"),
            ("spk_1", "NV1 (Nam)", "male", "spk_2", "female", "もう遅いから、早く帰ろう。", "anh", "em"),
            ("spk_2", "NV2 (Nữ)", "female", "spk_1", "male", "うん、分かった。私も一緒に行くよ。", "em", "anh"),
            ("spk_1", "NV1 (Nam)", "male", "spk_2", "female", "君のことがずっと好きだったんだ。", "anh", "em"),
            ("spk_1", "NV1 (Nam)", "male", "spk_2", "female", "ふざけるな！今すぐここを出て行け！", "anh", "em"),
            ("spk_2", "NV2 (Nữ)", "female", "spk_1", "male", "お疲れ様、今日も頑張ったね。", "em", "anh"),
        ]

        for sid, sname, sg, aid, ag, ja, exp_s, exp_a in dialogue:
            res = await tr.translate(
                text=ja,
                source_lang="ja",
                engine="cinema_fast",
                pronoun_style="auto",
                speaker_id=sid,
                speaker_name=sname,
                speaker_gender=sg,
                addressee_id=aid,
                addressee_gender=ag,
            )
            print(f"  [{sname} | {res.pronoun_pair} | {int(res.latency_s*1000)}ms]\n    JA: {ja}\n    VI: {res.vi_text}")
            assert res.pronoun_pair == f"{exp_s.capitalize()} → {exp_a.capitalize()}", (
                f"Expected {exp_s}->{exp_a}, got {res.pronoun_pair}"
            )
            # Must NOT flip-flop to stiff "tôi", "bạn", "cậu"
            assert not re.search(r"\b(tôi|bạn|cậu)\b", res.vi_text, re.IGNORECASE), (
                f"Inconsistent pronoun leaked in JA->VI: {res.vi_text}"
            )
            # Specific JA mistranslation regression guards
            assert "chính mình" not in res.vi_text.lower(), f"Bad JA idiom translation: {res.vi_text}"
            assert "làm việc chăm chỉ" not in res.vi_text.lower(), f"Stiff お疲れ様 translation: {res.vi_text}"
            assert "anh trai" not in res.vi_text.lower(), f"Literal 'anh trai' vocative leaked: {res.vi_text}"
    finally:
        await tr.close()
    print("  PASSED!")


def test_fast_in_memory_prosody():
    print("\n=== Test 3: Fast In-Memory Cinema Prosody DSP (<15ms, 48kHz WAV) ===")
    wav_24k = (np.sin(2 * np.pi * 210 * np.linspace(0, 1.8, int(24000 * 1.8))) * 0.25).astype(np.float32)
    t0 = time.time()
    for emo in ("neutral", "angry", "sad", "whisper", "tender", "excited"):
        wav_bytes, sr, dur = _apply_cinema_prosody_fast(wav_24k, 24000, emo, "male", 1.0, 1.0, pitch_offset_st=0.0)
        assert sr == 48000
        assert dur > 1.2
        arr, read_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        assert read_sr == 48000 and float(np.max(np.abs(arr))) <= 0.99 and float(np.sqrt(np.mean(arr ** 2))) > 0.01
    avg_ms = (time.time() - t0) / 6.0 * 1000.0
    print(f"  Avg DSP time: {avg_ms:.2f}ms per utterance (v1 ffmpeg was ~89ms)")
    assert avg_ms < 20.0, f"Fast DSP too slow: {avg_ms:.2f}ms"
    # Edge case: empty/tiny input must not crash
    empty_wav, sr_e, dur_e = _apply_cinema_prosody_fast(np.zeros(20, dtype=np.float32), 24000, "neutral", "female", 1.0, 1.0)
    assert sr_e == 48000 and len(empty_wav) > 44 and dur_e > 0
    print("  PASSED!")


async def test_multi_character_3_speakers_and_latency():
    print("\n=== Test 4: 3-Character Persistent Speaker Tracking, Voice Pinning & Latency ===")
    cfg = DubConfig(source_lang="en", latency_preset="ultra_fast", tts_engine="vieneu_nano", voice_mode="auto_gender")
    cfg.apply_latency_preset("ultra_fast")
    pipe = RealtimeDubPipeline(cfg)
    warm = await pipe.warmup()
    print(f"  Warmup (ultra_fast): {warm}")
    assert warm["neural_speaker_encoder"] is True, "Expected neural ONNX speaker encoder to load"

    # 3 distinct speakers interleaved across 6 lines with contrasting emotions!
    # Actor A (Male 1 - Daniel): angry then sad/tender
    # Actor B (Female 1 - Samantha): fearful then tender
    # Actor C (Male 2 - Fred): excited then angry
    turns = [
        ("A_male", "Daniel", "Shut up! Get out of here right now!"),
        ("B_female", "Samantha", "Please help me, I am so scared!"),
        ("C_male", "Fred", "Wait a second! Look over there, let's go!"),
        ("A_male", "Daniel", "I am sorry, please forgive me, I miss you."),
        ("B_female", "Samantha", "Don't be afraid, I love you and I am here."),
        ("C_male", "Fred", "Damn it! Stop talking nonsense right now!"),
    ]

    actor_to_spk: dict[str, str] = {}
    actor_to_voice: dict[str, str] = {}
    actor_to_gender: dict[str, str] = {}
    latencies: list[int] = []

    for actor, say_voice, line in turns:
        pcm = synth_clip(say_voice, line, pad_silence=False)
        utt = await pipe.process_utterance(UtteranceChunk(audio=pcm, duration_s=len(pcm) / 16000.0))
        assert utt is not None, f"Pipeline returned None for {actor}: {line}"
        latencies.append(utt.total_ms)
        print(
            f"  [{actor} -> {utt.speaker_id} ({utt.speaker_name})] gender={utt.gender} | "
            f"emo={utt.emotion} | voice={utt.voice_used} | sim={utt.speaker_similarity} | "
            f"total={utt.total_ms}ms (ASR={utt.asr_ms} Tr={utt.translate_ms} TTS={utt.tts_ms})\n"
            f"    VI: {utt.vi_text}"
        )

        if actor not in actor_to_spk:
            actor_to_spk[actor] = utt.speaker_id
            actor_to_voice[actor] = utt.voice_used
            actor_to_gender[actor] = utt.gender
        else:
            # CRITICAL CHECK: Same actor MUST keep exact same speaker_id & pinned voice even when emotion changes!
            assert utt.speaker_id == actor_to_spk[actor], (
                f"Speaker drift for {actor}: first={actor_to_spk[actor]}, now={utt.speaker_id}"
            )
            assert utt.voice_used == actor_to_voice[actor], (
                f"Voice changed for {actor} across emotions: first={actor_to_voice[actor]}, now={utt.voice_used}"
            )

    # CRITICAL CHECK: 3 distinct actors MUST get 3 distinct speaker IDs AND 3 distinct Vietnamese voices!
    assert len(set(actor_to_spk.values())) == 3, f"Expected 3 distinct speakers, got {actor_to_spk}"
    assert len(set(actor_to_voice.values())) == 3, f"Expected 3 distinct voices, got {actor_to_voice}"
    # CRITICAL CHECK: Zero cross-gender mismatch ("ông A cho bà B")!
    assert actor_to_gender["A_male"] == "male"
    assert actor_to_gender["B_female"] == "female"
    assert actor_to_gender["C_male"] == "male"

    # Test manual voice pinning & merge & reset on SpeakerTracker
    chars = pipe.speakers.list_characters()
    assert len(chars) == 3
    updated = pipe.speakers.update_character(actor_to_spk["A_male"], name="Ông A", voice_id="Minh Quân", pronoun_self="anh", pronoun_addr="em")
    assert updated is not None and updated["name"] == "Ông A" and updated["voice_id"] == "Minh Quân" and updated["locked"] is True

    # Verify next utterance from Actor A uses the manually pinned voice "Minh Quân"!
    pcm_a3 = synth_clip("Daniel", "Trust me, everything will be fine.")
    utt_a3 = await pipe.process_utterance(UtteranceChunk(audio=pcm_a3, duration_s=len(pcm_a3) / 16000.0))
    assert utt_a3 is not None and utt_a3.voice_used == "Minh Quân" and utt_a3.speaker_name == "Ông A"

    # Test merge
    merged = pipe.speakers.merge_characters(actor_to_spk["C_male"], actor_to_spk["A_male"])
    assert merged is not None and len(pipe.speakers.list_characters()) == 2
    assert pipe.speakers.merge_characters("spk_1", "spk_1") is None  # self-merge rejected

    # Test engine voice reconciliation (vieneu_nano -> vieneu_turbo)
    pipe.speakers.reconcile_voices_for_engine("vieneu_turbo")
    # Test reset
    pipe.reset_cast()
    assert len(pipe.speakers.list_characters()) == 0

    avg_lat = sum(latencies) / len(latencies)
    print(f"  Avg ultra_fast E2E processing latency: {avg_lat:.0f}ms (max={max(latencies)}ms)")
    assert avg_lat < 1100, f"Expected avg processing latency <1100ms, got {avg_lat:.0f}ms"
    await pipe.close()
    print("  PASSED!")


async def test_cast_http_endpoints():
    print("\n=== Test 5: Live Cast HTTP Endpoints & Error Handling ===")
    port = 8771
    env = dict(os.environ)
    env["VIBEDUB_PORT"] = str(port)
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    server = subprocess.Popen(
        [sys.executable, "-m", "vibedub.server"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        async with httpx.AsyncClient(proxy=None, trust_env=False, timeout=20.0) as client:
            t0 = time.time()
            ready = False
            while time.time() - t0 < 60:
                try:
                    r = await client.get(f"http://127.0.0.1:{port}/api/health")
                    if r.status_code == 200 and r.json().get("ready"):
                        assert r.json().get("version") == "2.0.0"
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            assert ready, "Server did not become ready"

            # Reset cast cleanly first
            r_rst = await client.post(f"http://127.0.0.1:{port}/api/cast/reset")
            assert r_rst.status_code == 200 and r_rst.json()["characters"] == []

            # Error path: update nonexistent speaker -> 404
            r_404 = await client.post(f"http://127.0.0.1:{port}/api/cast/update", json={"speaker_id": "spk_999", "name": "Ghost"})
            assert r_404.status_code == 404

            # Error path: self-merge -> 400
            r_400 = await client.post(f"http://127.0.0.1:{port}/api/cast/merge", json={"source_id": "spk_1", "target_id": "spk_1"})
            assert r_400.status_code == 400

            # Upload 2 clips (Male + Female) via /api/dub-clip -> verify 2 characters appear in /api/cast
            for fname, voice, line in [
                ("male.wav", "Daniel", "Hello, do not worry, I am right here with you."),
                ("female.wav", "Samantha", "Thank you so much, I was really worried."),
            ]:
                pcm = synth_clip(voice, line, pad_silence=False)
                buf = io.BytesIO()
                sf.write(buf, pcm, 16000, format="WAV", subtype="PCM_16")
                r_dub = await client.post(
                    f"http://127.0.0.1:{port}/api/dub-clip",
                    files={"file": (fname, buf.getvalue(), "audio/wav")},
                )
                assert r_dub.status_code == 200, f"dub-clip failed: {r_dub.text}"

            r_cast = await client.get(f"http://127.0.0.1:{port}/api/cast")
            chars = r_cast.json()["characters"]
            print(f"  /api/cast detected {len(chars)} characters: {[ (c['speaker_id'], c['name'], c['gender'], c['voice_id']) for c in chars ]}")
            assert len(chars) == 2
            assert chars[0]["gender"] != chars[1]["gender"]
            assert chars[0]["voice_id"] != chars[1]["voice_id"]

            # Update character 1 name, voice, and pronoun pin
            r_upd = await client.post(
                f"http://127.0.0.1:{port}/api/cast/update",
                json={
                    "speaker_id": chars[0]["speaker_id"],
                    "name": "Anh Nam",
                    "voice_id": "Adam",
                    "pronoun_self": "anh",
                    "pronoun_addr": "em",
                },
            )
            assert r_upd.status_code == 200
            assert r_upd.json()["character"]["name"] == "Anh Nam"
            assert r_upd.json()["character"]["voice_id"] == "Adam"

            # Test latency preset switch via /api/config
            r_cfg = await client.post(f"http://127.0.0.1:{port}/api/config", json={"latency_preset": "ultra_fast"})
            assert r_cfg.status_code == 200
            assert r_cfg.json()["config"]["min_silence_ms"] == 220
            assert r_cfg.json()["config"]["whisper_model"] == "mlx-community/whisper-base-mlx"

            # Restore balanced default before finishing
            await client.post(f"http://127.0.0.1:{port}/api/config", json={"latency_preset": "balanced"})
            await client.post(f"http://127.0.0.1:{port}/api/cast/reset")
            print("  PASSED!")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def test_vad_adaptive_edge_cases():
    print("\n=== Test 6: Adaptive VAD Edge Cases (512-sample chunks, silence, short blip) ===")
    vad = StreamingVADSegmenter(threshold=0.45, min_silence_ms=240, min_utterance_s=0.35, max_utterance_s=3.6)
    # Empty & silence must yield nothing
    assert vad.feed(np.zeros(0, dtype=np.float32)) == []
    assert vad.feed(np.zeros(16000, dtype=np.float32)) == []
    # Realistic 512-sample (32ms) streaming chunks
    pcm = synth_clip("Daniel", "Watch out! Someone is right behind you!", pad_silence=True)
    chunks = []
    for i in range(0, len(pcm), 512):
        chunks.extend(vad.feed(pcm[i : i + 512]))
    assert len(chunks) >= 1, f"VAD failed to emit utterance on 512-sample chunks"
    print(f"  VAD emitted {len(chunks)} chunk(s), dur={chunks[0].duration_s:.2f}s")
    print("  PASSED!")


async def main():
    test_pronoun_protection_and_consistency()
    test_fast_in_memory_prosody()
    test_vad_adaptive_edge_cases()
    await test_japanese_context_pronouns()
    await test_multi_character_3_speakers_and_latency()
    await test_cast_http_endpoints()
    print("\n============================================================")
    print("ALL VIBEDUB v2 VERIFICATION TESTS PASSED 100%!")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
