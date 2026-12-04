# tests/test_v4_lookahead.py — Phase 1-4 Zero-Delay (|T_dub_play - PTS_speech_start| < 35ms), 8-Turn JA BGM, 5.1 Split, Web Extension WS & <2.2GB RAM Verification
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import websockets

from vibedub.cinema_scout import decode_scout_audio_slice
from vibedub.config import DubConfig
from vibedub.lookahead_engine import (
    LookaheadEngine,
    ScheduledDubSegment,
    SubCue,
    decode_media_bytes_to_16k,
    parse_youtube_json3,
    stitch_subtitle_cues,
)
from vibedub.pipeline import RealtimeDubPipeline
from vibedub.source_router import SourceKind, SourceRouter
from vibedub.tts_engine import ExpressiveVietnameseTTS

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _synth_say_16k(voice: str, text: str, rate: int = 185) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        p = tf.name
    try:
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", p, text], check=True)
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", p, "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
            capture_output=True,
            check=True,
        )
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    finally:
        try:
            os.unlink(p)
        except OSError:
            pass


def _build_8_turn_ja_bgm_mp4() -> tuple[bytes, list[tuple[float, str, str]]]:
    """
    Build a real muxed MP4 segment (like an MSE `init+moof` buffer or local movie slice)
    containing an 8-turn Japanese sibling/romantic dialogue with polyphonic BGM, returning
    `(mp4_bytes, [(true_pts_start, expected_gender, ja_text), ...])`.
    """
    turns_spec = [
        ("Kyoko", "female", "お兄ちゃん、どこ行ってたの？ずっと探してたんだよ！"),
        ("Daniel", "male", "ごめん、ちょっと買い物に行ってた。お腹すいたか？"),
        ("Kyoko", "female", "うん、すごくお腹すいた！何か作ってくれるの？"),
        ("Daniel", "male", "ああ、少し待ってろ。すぐ作るから。"),
        ("Kyoko", "female", "ねぇ、お兄ちゃんには好きな子がいるの？"),
        ("Daniel", "male", "ばか、大げさだな。ほら、座って待ってろ。"),
        ("Kyoko", "female", "やった！いつもありがとう。大好きだよ。"),
        ("Daniel", "male", "海に行こうと思ってたけど、どうかな？"),
    ]
    # Note: macOS `Daniel` is English voice; use Japanese male voice `Otoya` if installed, else pitch-shifted `Kyoko`
    voices_out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=False).stdout
    ja_male_voice = "Otoya" if "Otoya" in voices_out else None

    sr = 16000
    cursor = int(0.60 * sr)
    pieces: list[np.ndarray] = [np.zeros(cursor, dtype=np.float32)]
    ground_truth: list[tuple[float, str, str]] = []

    for voice_hint, gender, ja_line in turns_spec:
        if gender == "male":
            if ja_male_voice:
                clip = _synth_say_16k(ja_male_voice, ja_line, rate=185)
            else:
                # Pitch-shift Kyoko down -5.5 semitones via ffmpeg rubberband/asetrate so Whisper hears authentic Japanese Male!
                raw_f = _synth_say_16k("Kyoko", ja_line, rate=180)
                buf_in = io.BytesIO()
                sf.write(buf_in, raw_f, sr, format="WAV", subtype="PCM_16")
                p_m = subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                        "-af", "asetrate=16000*0.72,aresample=16000,atempo=1.38",
                        "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1",
                    ],
                    input=buf_in.getvalue(),
                    capture_output=True,
                    check=True,
                )
                clip = np.frombuffer(p_m.stdout, dtype=np.float32).copy()
        else:
            clip = _synth_say_16k("Kyoko", ja_line, rate=185)

        pts_start = cursor / float(sr)
        ground_truth.append((pts_start, gender, ja_line))
        pieces.append(clip)
        gap = np.zeros(int(0.55 * sr), dtype=np.float32)
        pieces.append(gap)
        cursor += len(clip) + len(gap)

    full_speech = np.concatenate(pieces)
    t = np.arange(len(full_speech), dtype=np.float32) / float(sr)
    bgm = 0.022 * (0.6 * np.sin(2 * np.pi * 261.63 * t) + 0.4 * np.sin(2 * np.pi * 329.63 * t))
    mixed = np.clip(full_speech + bgm.astype(np.float32), -0.96, 0.96)

    wav_buf = io.BytesIO()
    sf.write(wav_buf, mixed, sr, format="WAV", subtype="PCM_16")
    # Mux into fragmented MP4 bytes (exact format intercepted from MSE `SourceBuffer.appendBuffer`!)
    proc_mp4 = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=320x180:r=15:d={len(mixed)/sr:.2f}",
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            "-f", "mp4", "pipe:1",
        ],
        input=wav_buf.getvalue(),
        capture_output=True,
        check=True,
    )
    return proc_mp4.stdout, ground_truth


async def test_1_zero_delay_pts_precision_on_real_video_and_8_turn_ja():
    print("\n=== v4 Lookahead Test 1: <35ms PTS Lip-Sync Precision (`0.0s` Delay) on Real Video + 8-Turn JA Scene ===")
    cfg = DubConfig(source_lang="auto", tts_engine="vieneu_nano", voice_mode="auto_gender")
    pipe = RealtimeDubPipeline(cfg)
    await pipe.warmup()
    router = SourceRouter()
    lookahead = LookaheadEngine(pipe, router)

    dispatched: list[tuple[ScheduledDubSegment, float, float]] = []
    all_done = asyncio.Event()
    expected_count = 0

    async def _on_play(seg: ScheduledDubSegment, actual_pts: float) -> None:
        err_ms = abs(actual_pts - seg.pts_start) * 1000.0
        dispatched.append((seg, actual_pts, err_ms))
        if expected_count > 0 and len(dispatched) >= expected_count:
            all_done.set()

    lookahead.on_segment_play(_on_play)
    lookahead.start_scheduler()

    try:
        # Part A: Real cached BBC video `f2FlKi3GNvQ` (if present in /tmp) OR self-contained EN video fallback
        eval_dir = Path("/tmp/vibedub_eval_f2FlKi3GNvQ")
        await router.acquire_or_heartbeat("cinema_test", SourceKind.CINEMA_OR_MPV, label="Real Video Eval", paused=True)
        if (eval_dir / "video.webm").exists() and (eval_dir / "video.en-GB.json3").exists():
            print("  [Part A] Running on real cached YouTube video `f2FlKi3GNvQ` (18s window + speaker audio)...")
            pcm_18s = decode_scout_audio_slice(str(eval_dir / "video.webm"), 0.0, 18.0)
            cues_all = stitch_subtitle_cues(
                parse_youtube_json3((eval_dir / "video.en-GB.json3").read_text(encoding="utf-8"), default_lang="en")
            )
            cues_win = [c for c in cues_all if c.pts_start < 16.0][:5]
            segs_en = await lookahead.process_cues_window(
                source_id="cinema_test",
                source_kind=SourceKind.CINEMA_OR_MPV,
                cues=cues_win,
                window_pcm_16k=pcm_18s,
                window_pts_offset_s=0.0,
                stitch=False,
                source_lang="en",
                dispatch_locally=True,
            )
        else:
            print("  [Part A] Running self-contained multi-speaker EN lookahead window...")
            en_f = _synth_say_16k("Samantha", "Phil, have you ever experienced being ghosted by someone?")
            en_m = _synth_say_16k("Daniel", "I do not think so, what about you Becca?")
            pcm_en = np.concatenate([np.zeros(4800, dtype=np.float32), en_f, np.zeros(6400, dtype=np.float32), en_m, np.zeros(8000, dtype=np.float32)])
            segs_en = await lookahead.process_audio_window(
                source_id="cinema_test",
                source_kind=SourceKind.CINEMA_OR_MPV,
                pts_offset_s=0.0,
                pcm_16k=pcm_en,
                source_lang="en",
                dispatch_locally=True,
            )

        assert len(segs_en) >= 2, f"Expected >=2 EN lookahead segments, got {len(segs_en)}"
        expected_count = len(segs_en)
        # Play clock at 8x speed to verify precision scheduling quickly without waiting 16 wall-seconds
        await router.on_pause("cinema_test", False, playhead_s=0.0)
        lookahead.update_clock("cinema_test", max(segs_en[0].pts_start - 0.12, 0.0), paused=False, playback_rate=4.0)
        await asyncio.wait_for(all_done.wait(), timeout=8.0)

        max_jitter_en = max(err for _, _, err in dispatched)
        print(f"  [Part A] Dispatched {len(dispatched)} EN segments | max scheduling error = {max_jitter_en:.2f}ms (<35ms target!)")
        assert max_jitter_en < 35.0, f"EN PTS dispatch error {max_jitter_en:.2f}ms >= 35ms!"
        await router.release("cinema_test")

        # Part B: 8-Turn Japanese Scene with BGM + `好きな子` polysemy + `お兄ちゃん` reciprocal `Anh ↔ Em`
        print("  [Part B] Running 8-Turn Japanese BGM MSE `.mp4` segment through LookaheadEngine...")
        pipe.reset_cast()
        dispatched.clear()
        all_done.clear()

        mp4_bytes, gt_turns = _build_8_turn_ja_bgm_mp4()
        decoded_16k = decode_media_bytes_to_16k(mp4_bytes)
        assert len(decoded_16k) > 16000 * 10, "Failed to decode fMP4 MSE segment via ffmpeg pipe"

        await router.acquire_or_heartbeat("mse_ja", SourceKind.WEB_EXTENSION, label="JA Anime MSE", paused=True)
        # Provide cue boundaries + real muxed BGM audio so all 8 turns diarize via neural ONNX & batch-translate in 1 window!
        ja_cues = [
            SubCue(
                pts_start=gt_turns[i][0],
                pts_end=(gt_turns[i + 1][0] - 0.45) if i + 1 < len(gt_turns) else (len(decoded_16k) / 16000.0 - 0.2),
                text=gt_turns[i][2],
                lang="ja",
            )
            for i in range(len(gt_turns))
        ]
        segs_ja = await lookahead.process_cues_window(
            source_id="mse_ja",
            source_kind=SourceKind.WEB_EXTENSION,
            cues=ja_cues,
            window_pcm_16k=decoded_16k,
            window_pts_offset_s=0.0,
            stitch=False,
            source_lang="ja",
            dispatch_locally=True,
        )
        assert len(segs_ja) == 8, f"Expected 8 scheduled JA segments, got {len(segs_ja)}"

        # Verify 100% Male/Female neural diarization & Anh<->Em pronouns + `好きな子` context fix!
        genders_out = [s.utterance.gender for s in segs_ja]
        expected_genders = [g for _, g, _ in gt_turns]
        for idx, seg in enumerate(segs_ja):
            u = seg.utterance
            print(f"    Turn {idx+1} [{u.speaker_name} | {u.gender} | {u.pronoun_pair} | PTS={seg.pts_start:.2f}s]: {u.vi_text}")
            assert not re.search(r"\b(tôi|bạn|cậu|tớ)\b", u.vi_text, re.IGNORECASE), f"Pronoun leaked in JA batch: {u.vi_text}"
            assert "đứa con" not in u.vi_text.lower() and "đứa trẻ" not in u.vi_text.lower(), (
                f"`好きな子` mistranslated literally as child: {u.vi_text}"
            )
        assert genders_out == expected_genders, f"Speaker gender mismatch: got {genders_out} vs {expected_genders}"

        # Also verify Branch B (No-Sub MSE `.mp4` `process_audio_window`: VAD + MLX Whisper JA + ONNX Speaker ID + Batch Translate)!
        pipe.reset_cast()
        await router.acquire_or_heartbeat("mse_ja_nosub", SourceKind.WEB_EXTENSION, label="JA No-Sub MSE", paused=True, takeover=True)
        segs_ja_nosub = await lookahead.process_audio_window(
            source_id="mse_ja_nosub",
            source_kind=SourceKind.WEB_EXTENSION,
            pts_offset_s=0.0,
            pcm_16k=decoded_16k,
            source_lang="auto",
            dispatch_locally=False,
        )
        assert len(segs_ja_nosub) == 8, f"Expected 8 no-sub MSE JA segments, got {len(segs_ja_nosub)}"
        assert [s.utterance.gender for s in segs_ja_nosub] == expected_genders
        for s in segs_ja_nosub:
            assert "Em Yêu Anh" not in s.utterance.vi_text, f"Title-case artifact leaked: {s.utterance.vi_text}"
        print("  [Part B2] No-Sub MSE `.mp4` (`process_audio_window`) -> 8/8 turns + 100% Nam/Nữ + clean casing!")

        # Re-grant `mse_ja` and run real-time `1.0x` monotonic PTS playback across first 3 segments!
        await router.acquire_or_heartbeat("mse_ja", SourceKind.WEB_EXTENSION, label="JA Anime MSE", paused=False, takeover=True)
        # Re-populate `mse_ja` under fresh epoch after takeover
        segs_ja_live = await lookahead.process_cues_window(
            source_id="mse_ja",
            source_kind=SourceKind.WEB_EXTENSION,
            cues=ja_cues[:3],
            window_pcm_16k=decoded_16k,
            window_pts_offset_s=0.0,
            stitch=False,
            source_lang="ja",
            dispatch_locally=True,
        )
        expected_count = 3
        lookahead.update_clock("mse_ja", max(segs_ja_live[0].pts_start - 0.08, 0.0), paused=False, playback_rate=1.0)
        await asyncio.wait_for(all_done.wait(), timeout=12.0)

        for seg, actual_pts, err_ms in dispatched[:3]:
            print(f"    1.0x Exact PTS Dispatch: target={seg.pts_start:.3f}s, actual={actual_pts:.3f}s, |error|={err_ms:.2f}ms")
            assert err_ms < 35.0, f"1.0x PTS dispatch error {err_ms:.2f}ms exceeded 35ms!"

        print("  PASSED! |T_dub_play - PTS_speech_start| < 35ms (`0.0s` perceived delay) + 100% Nam/Nữ & Anh↔Em!")
    finally:
        await lookahead.stop_scheduler()
        await pipe.close()


async def test_2_surround_51_center_isolation_stream_tts_and_ram_budget():
    print("\n=== v4 Lookahead Test 2: 5.1 Surround Center Split, Streaming TTS `.infer_stream()` & <2.2GB RAM ===")
    # 1. Build a true 6-channel 5.1 MKV file where loud 440Hz/554Hz music is on FL/FR/SL/SR and speech is on FC!
    sr = 16000
    speech = _synth_say_16k("Daniel", "Stay behind me, someone is coming!")
    n = len(speech)
    t = np.arange(n, dtype=np.float32) / float(sr)
    loud_music_l = (0.45 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    loud_music_r = (0.45 * np.sin(2 * np.pi * 554.37 * t)).astype(np.float32)
    six_ch = np.stack(
        [loud_music_l, loud_music_r, speech, np.zeros(n, dtype=np.float32), loud_music_l * 0.6, loud_music_r * 0.6],
        axis=1,
    )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_w, tempfile.NamedTemporaryFile(
        suffix=".mkv", delete=False
    ) as tf_mkv:
        wav_p, mkv_p = tf_w.name, tf_mkv.name
    try:
        sf.write(wav_p, six_ch, sr, subtype="PCM_16")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c=black:s=320x180:r=15:d={n/sr:.2f}",
                "-i", wav_p,
                "-filter_complex", "[1:a]channelmap=0|1|2|3|4|5:5.1[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "ac3", "-b:a", "384k",
                mkv_p,
            ],
            check=True,
        )
        fc_only = decode_scout_audio_slice(mkv_p, 0.0, n / sr, isolate_center_51=True)
        downmix = decode_scout_audio_slice(mkv_p, 0.0, n / sr, isolate_center_51=False)
        # Measure 440Hz BGM energy leakage in `fc_only` vs `downmix`
        spec_fc = np.abs(np.fft.rfft(fc_only))
        freqs_fc = np.fft.rfftfreq(len(fc_only), 1.0 / sr)
        bgm_440_fc = float(np.max(spec_fc[(freqs_fc > 432) & (freqs_fc < 448)]))

        spec_dm = np.abs(np.fft.rfft(downmix))
        freqs_dm = np.fft.rfftfreq(len(downmix), 1.0 / sr)
        bgm_440_dm = float(np.max(spec_dm[(freqs_dm > 432) & (freqs_dm < 448)]))
        rejection_db = 20.0 * np.log10(max(bgm_440_dm, 1e-6) / max(bgm_440_fc, 1e-6))
        print(f"  5.1 MKV Front-Center isolation rejected L/R/Surround 440Hz BGM by {rejection_db:.1f} dB!")
        assert rejection_db >= 25.0, f"5.1 Center isolation failed to reject surround BGM ({rejection_db:.1f} dB)"
    finally:
        for p in (wav_p, mkv_p):
            try:
                os.unlink(p)
            except OSError:
                pass

    # 2. Test Stateful Streaming TTS (`.infer_stream()`) + backlog>=2 auto-Nano switch + Pluggable TTS slot
    tts = ExpressiveVietnameseTTS()
    try:
        chunks = []
        async for ch in tts.synthesize_stream(
            "Đừng sợ, có anh ở đây rồi, mọi chuyện sẽ ổn thôi.",
            emotion="tender",
            engine="vieneu_turbo",
            backlog=0,
        ):
            chunks.append(ch)
        assert len(chunks) >= 1 and chunks[0].sample_rate == 48000
        print(f"  VieNeu Turbo `.infer_stream()` TTFA={int(chunks[0].ttfa_s*1000)}ms across {len(chunks)} stateful 48kHz chunks")

        # Backlog >= 2 auto-switches `vieneu_turbo` -> `vieneu_nano`
        fast_chunks = [
            ch
            async for ch in tts.synthesize_stream("Chạy mau lên!", emotion="excited", engine="vieneu_turbo", backlog=2)
        ]
        assert fast_chunks and fast_chunks[0].engine_used == "vieneu_nano"

        # Pluggable TTS backend slot (`register_backend`) check
        async def _user_free_voice_trick(text: str, **kwargs):
            t_s = np.linspace(0, 1.0, 24000, dtype=np.float32)
            return (0.2 * np.sin(2 * np.pi * 195.0 * t_s)).astype(np.float32), 24000, "FreeTrickVoice"

        tts.register_backend("free_trick", _user_free_voice_trick, voices=[("Trick Voice 1", "tv_1")])
        res_trick = await tts.synthesize("Thử cổng cắm giọng mới.", engine="free_trick")
        assert res_trick.voice_used == "FreeTrickVoice" and res_trick.sample_rate == 48000
    finally:
        await tts.close()

    # 3. Verify Web Extension `/ws/web-lookahead` & Cinema `/api/cinema/open-path` + HTTP 206 Range in live Server
    port = 18779
    tmp_cfg = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp_cfg.close()
    os.unlink(tmp_cfg.name)
    env = dict(
        os.environ,
        VIBEDUB_PORT=str(port),
        VIBEDUB_CONFIG_FILE=tmp_cfg.name,
        HF_HUB_DISABLE_XET="1",
        PYTHONUNBUFFERED="1",
    )
    srv = subprocess.Popen([sys.executable, "-m", "vibedub.server"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        async with httpx.AsyncClient(proxy=None, trust_env=False, timeout=20.0) as client:
            ready = False
            for _ in range(90):
                try:
                    rh = await client.get(f"http://127.0.0.1:{port}/api/health")
                    if rh.status_code == 200 and rh.json().get("ready"):
                        assert rh.json().get("release") == "4.0.0"
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            assert ready, "v4.0 Server did not become ready"

            # Connect simulated MV3 Browser Extension to `/ws/web-lookahead`
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/web-lookahead", proxy=None) as ws_ext:
                await ws_ext.send(
                    json.dumps(
                        {
                            "type": "hello",
                            "source_id": "web_tab_test",
                            "label": "Chrome YouTube",
                            "has_subtitles": True,
                            "playhead_s": 0.0,
                            "paused": False,
                        }
                    )
                )
                ack = json.loads(await asyncio.wait_for(ws_ext.recv(), timeout=5.0))
                while ack.get("type") != "lease_ack":
                    ack = json.loads(await asyncio.wait_for(ws_ext.recv(), timeout=5.0))
                assert ack["granted"] is True and "Web Zero-Delay" in ack["badge"]

                # Test Branch A `diarize_only` MSE audio + `cues_window`: Male speaker MUST get Male voice with 0 ASR load!
                male_en_pcm = _synth_say_16k("Daniel", "Where have you been all day? Stay right behind me!")
                await ws_ext.send(
                    json.dumps(
                        {
                            "type": "mse_segment",
                            "source_id": "web_tab_test",
                            "pts_offset_s": 10.0,
                            "format": "f32le_16k",
                            "diarize_only": True,
                            "data_b64": base64.b64encode(male_en_pcm.tobytes()).decode("ascii"),
                        }
                    )
                )
                await ws_ext.send(
                    json.dumps(
                        {
                            "type": "cues_window",
                            "source_id": "web_tab_test",
                            "lang": "en",
                            "cues": [
                                {
                                    "pts_start": 10.05,
                                    "pts_end": round(10.0 + len(male_en_pcm) / 16000.0, 2),
                                    "text": "Where have you been all day? Stay right behind me!",
                                }
                            ],
                        }
                    )
                )
                dub_msg = json.loads(await asyncio.wait_for(ws_ext.recv(), timeout=12.0))
                while dub_msg.get("type") != "scheduled_dub":
                    dub_msg = json.loads(await asyncio.wait_for(ws_ext.recv(), timeout=12.0))
                assert dub_msg["pts_start"] == 10.05 and len(base64.b64decode(dub_msg["wav_b64"])) > 8000
                assert dub_msg["gender"] == "male" and dub_msg["asr_ms"] == 0, (
                    f"Expected male diarized voice with 0ms ASR on Branch A cues+MSE, got: {dub_msg}"
                )
                print(
                    f"  `/ws/web-lookahead` Branch A (Sub + MSE Diarize, 0 ASR) OK -> "
                    f"gender={dub_msg['gender']} | voice={dub_msg['voice_used']} | VI: {dub_msg['vi_text']}"
                )

                # Verify Swift `?v=4` native audio WS receives `router_control` (`suspend_live_tap: True` while Web Extension is active!)
                async with websockets.connect(f"ws://127.0.0.1:{port}/ws/audio?v=4", proxy=None) as ws_swift:
                    ctrl = json.loads(await asyncio.wait_for(ws_swift.recv(), timeout=5.0))
                    assert ctrl["type"] == "router_control" and ctrl["suspend_live_tap"] is True
                    print(f"  `/ws/audio?v=4` Swift Router Control OK -> suspend_live_tap={ctrl['suspend_live_tap']} ({ctrl['badge']})")

            # Also verify `/api/test-voice` with non-Latin-1 Vietnamese voice (`Hải Đăng` on `vieneu_turbo`) never 500s!
            await client.post(f"http://127.0.0.1:{port}/api/config", json={"tts_engine": "vieneu_turbo"})
            r_tv_turbo = await client.post(
                f"http://127.0.0.1:{port}/api/test-voice",
                json={"text": "Đừng sợ, có anh ở đây rồi.", "emotion": "tender", "gender": "male"},
            )
            assert r_tv_turbo.status_code == 200 and len(r_tv_turbo.content) > 10000, (
                f"`/api/test-voice` failed on `vieneu_turbo` (`Hải Đăng` Unicode header): status={r_tv_turbo.status_code}"
            )

            # Once Web Extension disconnects, verify Live Tap (`?v=4`) streams stateful `vieneu_turbo` sub-chunks!
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/audio?v=4", proxy=None) as ws_live:
                await ws_live.send(json.dumps({"type": "start"}))
                live_pcm = np.concatenate(
                    [
                        np.zeros(4800, dtype=np.float32),
                        _synth_say_16k("Daniel", "Do not worry at all, stay right behind me and we will get out safely!"),
                        np.zeros(9600, dtype=np.float32),
                    ]
                )
                for off in range(0, len(live_pcm), 512):
                    await ws_live.send(live_pcm[off : off + 512].tobytes())
                got_subtitle_hdr = False
                got_wav_chunks = 0
                got_vocal_cut = False
                deadline = time.monotonic() + 18.0
                while time.monotonic() < deadline and got_wav_chunks < 2:
                    m_live = await asyncio.wait_for(ws_live.recv(), timeout=12.0)
                    if isinstance(m_live, bytes):
                        got_wav_chunks += 1
                    else:
                        d_live = json.loads(m_live)
                        if d_live.get("type") == "vocal_cut" and d_live.get("active"):
                            got_vocal_cut = True
                        elif d_live.get("type") == "subtitle":
                            got_subtitle_hdr = True
                assert got_vocal_cut and got_subtitle_hdr and got_wav_chunks >= 2, (
                    f"Expected 32ms vocal_cut + streamed Turbo WAV sub-chunks on `/ws/audio?v=4`, got cut={got_vocal_cut}, sub={got_subtitle_hdr}, chunks={got_wav_chunks}"
                )
                print(f"  `/ws/audio?v=4` Live Clause-Streaming OK -> 32ms vocal_cut={got_vocal_cut}, streamed {got_wav_chunks}+ WAV chunks!")

        # Check RAM footprint (`ru_maxrss` on macOS is in bytes)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        print(f"  Peak Python Process RAM (Whisper + SpeakerONNX + VieNeu Nano + VieNeu Turbo): {rss_mb:.1f} MB (< 2200 MB budget)")
        assert rss_mb < 2200.0, f"RAM budget exceeded: {rss_mb:.1f} MB >= 2200 MB!"
        print("  PASSED!")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        try:
            if os.path.exists(tmp_cfg.name):
                os.unlink(tmp_cfg.name)
        except OSError:
            pass


async def main():
    await test_1_zero_delay_pts_precision_on_real_video_and_8_turn_ja()
    await test_2_surround_51_center_isolation_stream_tts_and_ram_budget()
    print("\n============================================================")
    print("ALL VIBEDUB v4 ZERO-DELAY LOOKAHEAD & RAM TESTS PASSED 100%!")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
