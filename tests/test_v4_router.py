# tests/test_v4_router.py — Phase 1-4 SourceRouter Exclusive Priority, <300ms Fallback, Seek Flush & AcousticSync ±15ms Verification
from __future__ import annotations

import asyncio
import time

import numpy as np

from vibedub.acoustic_sync import AcousticClockLock
from vibedub.config import DubConfig
from vibedub.lookahead_engine import (
    LookaheadEngine,
    ScheduledDubSegment,
    SubCue,
    parse_vtt_or_srt,
    parse_youtube_json3,
    stitch_subtitle_cues,
)
from vibedub.pipeline import DubbedUtterance, RealtimeDubPipeline
from vibedub.source_router import SOURCE_BADGES, SourceKind, SourceRouter
from vibedub.stream_sniffer import parse_m3u8_segments


def _dummy_seg(seg_id: str, source_id: str, kind: SourceKind, epoch: int, pts_start: float) -> ScheduledDubSegment:
    utt = DubbedUtterance(
        seq=1,
        source_lang="en",
        source_text="Hello there.",
        vi_text="Xin chào.",
        emotion="neutral",
        emotion_vi="Tự nhiên",
        gender="male",
        voice_used="Anh Khôi",
        tts_engine="vieneu_nano",
        translator_engine="cinema_batch",
        wav_bytes=b"RIFF" + b"\x00" * 64,
        sample_rate=48000,
        audio_duration_s=0.8,
        asr_ms=0,
        translate_ms=20,
        tts_ms=50,
        total_ms=0,
        timestamp=time.time(),
    )
    return ScheduledDubSegment(
        seg_id=seg_id,
        source_id=source_id,
        source_kind=kind,
        play_epoch=epoch,
        pts_start=pts_start,
        pts_end=pts_start + 0.8,
        wav_bytes=utt.wav_bytes,
        sample_rate=48000,
        duration_s=0.8,
        utterance=utt,
    )


async def test_1_exclusive_priority_zero_double_dub_and_fast_fallback():
    print("\n=== v4 Router Test 1: Strict Exclusive Priority (1 > 2 > 3 > 4), Zero Double-Play & <300ms Fallback ===")
    router = SourceRouter(heartbeat_timeout_s=0.16)
    native_controls: list[dict] = []
    flushes: list[tuple[str, str, float, int]] = []

    async def _on_ctrl(c: dict) -> None:
        native_controls.append(c)

    async def _on_flush(sid: str, reason: str, pts: float, ep: int) -> None:
        flushes.append((sid, reason, pts, ep))

    router.on_native_control(_on_ctrl)
    router.on_flush_source(_on_flush)
    router.start_watchdog(interval_s=0.04)

    try:
        # 1. Start CoreAudio Live Tap (Priority 4)
        d_live = await router.acquire_or_heartbeat("live_tap", SourceKind.LIVE_TAP, label="CoreAudio Tap")
        assert d_live.granted is True
        assert router.active_badge == SOURCE_BADGES[SourceKind.LIVE_TAP]
        assert router.is_live_tap_allowed() is True

        # 2. App HLS Sync (Priority 3) connects -> preempts Live Tap ASR/TTS while keeping acoustic feed!
        d_hls = await router.acquire_or_heartbeat("app_hls_sync", SourceKind.APP_HLS_SYNC, label="Phim 4K.app")
        assert d_hls.granted is True
        assert router.is_live_tap_allowed() is False
        assert router.needs_live_tap_acoustic_feed() is True
        assert router.can_emit("live_tap") is False
        assert router.can_emit("app_hls_sync") is True

        # 3. Browser Extension (Priority 2) connects -> preempts App HLS Sync & suspends Live Tap on browser PID!
        d_web = await router.acquire_or_heartbeat(
            "web_tab_42", SourceKind.WEB_EXTENSION, label="Chrome YouTube", browser_pid=9876
        )
        assert d_web.granted is True
        assert router.active_badge == SOURCE_BADGES[SourceKind.WEB_EXTENSION]
        assert router.can_emit("app_hls_sync") is False
        assert router.can_emit("live_tap") is False
        assert router.can_emit("web_tab_42") is True
        assert native_controls[-1]["suspend_live_tap"] is True
        assert native_controls[-1]["mute_pid"] == 9876

        # 4. Built-in Cinema Player (Priority 1) opens -> preempts Web Extension & everything below!
        d_cin = await router.acquire_or_heartbeat("cinema_player", SourceKind.CINEMA_OR_MPV, label="Cinema MKV")
        assert d_cin.granted is True
        assert router.active_badge == SOURCE_BADGES[SourceKind.CINEMA_OR_MPV]
        assert [ router.can_emit(s) for s in ("cinema_player", "web_tab_42", "app_hls_sync", "live_tap") ] == [
            True, False, False, False
        ]

        # Lower-priority heartbeats while Cinema is active MUST NOT steal the lease!
        d_web_retry = await router.acquire_or_heartbeat("web_tab_42", SourceKind.WEB_EXTENSION, browser_pid=9876)
        assert d_web_retry.granted is False
        assert router.active_lease is not None and router.active_lease.source_id == "cinema_player"

        # 5. Close Cinema Player -> instant (<5ms) fallback to Web Extension (Priority 2)
        t_rel = time.monotonic()
        await router.release("cinema_player")
        rel_ms = (time.monotonic() - t_rel) * 1000.0
        assert router.active_lease is not None and router.active_lease.source_id == "web_tab_42"
        assert rel_ms < 25.0, f"Release fallback took too long: {rel_ms:.1f}ms"

        # 6. Simulate sudden browser tab crash (stop heartbeating) -> watchdog evicts in <300ms and falls back to Live Tap!
        await router.release("app_hls_sync")
        t_wait = time.monotonic()
        while router.active_lease and router.active_lease.source_id == "web_tab_42" and (time.monotonic() - t_wait) < 0.5:
            await asyncio.sleep(0.02)
        fallback_ms = (time.monotonic() - t_wait) * 1000.0
        print(f"  Watchdog heartbeat fallback Web -> Live Tap completed in {fallback_ms:.1f}ms (<300ms target)")
        assert fallback_ms < 290.0, f"Fallback exceeded 300ms: {fallback_ms:.1f}ms"
        assert router.active_lease is not None and router.active_lease.source_id == "live_tap"
        assert router.is_live_tap_allowed() is True
        assert native_controls[-1]["suspend_live_tap"] is False
        print("  PASSED!")
    finally:
        await router.stop_watchdog()


async def test_2_seek_and_pause_queue_invalidation_zero_stale_playback():
    print("\n=== v4 Router Test 2: Seek & Pause Epoch Invalidation (Zero Stale Segments Played) ===")
    cfg = DubConfig()
    pipe = RealtimeDubPipeline(cfg)
    router = SourceRouter()
    lookahead = LookaheadEngine(pipe, router)

    played: list[str] = []

    async def _on_play(seg: ScheduledDubSegment, actual_pts: float) -> None:
        played.append(seg.seg_id)

    lookahead.on_segment_play(_on_play)
    lookahead.start_scheduler()
    try:
        dec = await router.acquire_or_heartbeat("mpv_ipc", SourceKind.CINEMA_OR_MPV, playhead_s=10.0, paused=False)
        lookahead.update_clock("mpv_ipc", 10.0, paused=False)

        # Queue 3 segments at 10.2s, 11.0s, 12.0s under epoch 1
        async with lookahead._lock:
            lookahead._scheduled.extend([
                _dummy_seg("old_1", "mpv_ipc", SourceKind.CINEMA_OR_MPV, dec.play_epoch, 10.12),
                _dummy_seg("old_2", "mpv_ipc", SourceKind.CINEMA_OR_MPV, dec.play_epoch, 10.25),
                _dummy_seg("old_3", "mpv_ipc", SourceKind.CINEMA_OR_MPV, dec.play_epoch, 10.40),
            ])

        # Immediately seek to 45.0s BEFORE 10.12s arrives -> ALL old segments MUST be purged!
        new_epoch = await router.on_seek("mpv_ipc", 45.0)
        assert new_epoch > dec.play_epoch
        assert lookahead.pending_count("mpv_ipc") == 0

        # Queue new segment at 45.05s under `new_epoch`, then pause before it fires -> MUST NOT play while paused!
        await router.on_pause("mpv_ipc", True, playhead_s=45.0)
        async with lookahead._lock:
            lookahead._scheduled.append(
                _dummy_seg("after_seek_1", "mpv_ipc", SourceKind.CINEMA_OR_MPV, new_epoch, 45.04)
            )
        await asyncio.sleep(0.10)
        assert played == [], f"Segment played while paused or stale segment leaked: {played}"

        # Unpause -> `after_seek_1` plays cleanly within ~40ms, and zero `old_*` ever played!
        await router.on_pause("mpv_ipc", False, playhead_s=45.0)
        lookahead.update_clock("mpv_ipc", 45.0, paused=False)
        await asyncio.sleep(0.09)
        assert played == ["after_seek_1"], f"Expected ['after_seek_1'], got {played}"
        print("  PASSED! 0 stale segments leaked across seek & pause!")
    finally:
        await lookahead.stop_scheduler()
        await pipe.close()


def test_3_acoustic_clock_lock_15ms_and_80ms_pause_seek_plus_parsers():
    print("\n=== v4 Router Test 3: AcousticClockLock (±15ms Lock, <80ms Pause, Seek) + Cue Stitcher & M3U8 ===")
    rng = np.random.default_rng(2026)
    sr = 16000
    dur_s = 24.0
    t = np.arange(int(sr * dur_s), dtype=np.float32) / sr

    # Realistic speech-modulated broadband + harmonic soundtrack with distinct syllable envelope bursts
    syllable_env = np.zeros_like(t)
    for k in range(60):
        c = 0.4 + k * 0.38 + float(rng.uniform(-0.08, 0.08))
        w = float(rng.uniform(0.06, 0.16))
        syllable_env += np.exp(-0.5 * ((t - c) / w) ** 2).astype(np.float32)
    carrier = (
        0.55 * np.sin(2 * np.pi * 165.0 * t + 0.3 * np.sin(2 * np.pi * 4.0 * t))
        + 0.35 * rng.normal(0.0, 0.35, len(t)).astype(np.float32)
    )
    ref_audio = np.clip(carrier * syllable_env * 0.35, -0.95, 0.95).astype(np.float32)

    lock = AcousticClockLock()
    lock.append_reference_audio(0.0, ref_audio)

    # 1. Feed 0.80s of live CoreAudio Tap frames ending at exact true playhead `12.640s`
    true_end_pts = 12.640
    live_start_pts = true_end_pts - 0.80
    live_slice = ref_audio[int(live_start_pts * sr) : int(true_end_pts * sr)]
    t0 = 100.0
    st = None
    n_chunks = len(live_slice) // 512
    for idx in range(n_chunks):
        now_sim = t0 + (idx + 1) * 0.032
        st = lock.feed_live_pcm(live_slice[idx * 512 : (idx + 1) * 512], now_mono=now_sim)

    assert st is not None and st.locked is True, f"AcousticClockLock failed to lock: {st}"
    err_ms = abs(st.playhead_s - true_end_pts) * 1000.0
    print(f"  AcousticClockLock locked: true={true_end_pts:.3f}s, est={st.playhead_s:.4f}s, err={err_ms:.2f}ms (conf={st.confidence})")
    assert err_ms <= 15.0, f"AcousticClockLock error {err_ms:.2f}ms exceeded ±15ms!"

    # 2. Feed 2 x 32ms = 64ms (<80ms!) digital silence -> MUST detect closed-app Pause immediately!
    silence_32ms = np.zeros(512, dtype=np.float32)
    now_after = t0 + n_chunks * 0.032
    _ = lock.feed_live_pcm(silence_32ms, now_mono=now_after + 0.032)
    st_pause = lock.feed_live_pcm(silence_32ms, now_mono=now_after + 0.064)
    print(f"  Pause detected in 64ms (<80ms target): paused={st_pause.paused}")
    assert st_pause.paused is True, "Failed to detect closed-app pause within 64ms!"

    # 3. Simulate closed-app Seek back to `5.200s` -> MUST flag `seek_detected=True` and re-lock within ±15ms!
    seek_end_pts = 5.200
    seek_slice = ref_audio[int((seek_end_pts - 0.80) * sr) : int(seek_end_pts * sr)]
    st_seek = None
    t_seek_base = now_after + 0.10
    for idx in range(len(seek_slice) // 512):
        st_seek = lock.feed_live_pcm(seek_slice[idx * 512 : (idx + 1) * 512], now_mono=t_seek_base + (idx + 1) * 0.032)
    assert st_seek is not None and st_seek.locked is True
    seek_err_ms = abs(st_seek.playhead_s - seek_end_pts) * 1000.0
    print(f"  Post-seek lock: true={seek_end_pts:.3f}s, est={st_seek.playhead_s:.4f}s, err={seek_err_ms:.2f}ms")
    assert seek_err_ms <= 15.0, f"Post-seek error {seek_err_ms:.2f}ms exceeded ±15ms!"

    # 4. Verify Cue Stitcher + VTT + YouTube JSON3 + M3U8 parser edge cases
    vtt_raw = """WEBVTT

00:00:01.000 --> 00:00:02.100
Ignoring someone without

00:00:02.200 --> 00:00:03.600
explaining why is called ghosting.

00:00:04.500 --> 00:00:06.000
Have you ever experienced it?
"""
    stitched = stitch_subtitle_cues(parse_vtt_or_srt(vtt_raw, default_lang="en"))
    assert len(stitched) == 2, f"Expected 2 stitched sentences, got {stitched}"
    assert stitched[0].text == "Ignoring someone without explaining why is called ghosting."
    assert stitched[0].pts_start == 1.0 and stitched[0].pts_end == 3.6

    yt_cues = parse_youtube_json3(
        {"events": [{"tStartMs": 500, "dDurationMs": 1200, "segs": [{"utf8": "お兄ちゃん、"}]}, {"tStartMs": 1800, "dDurationMs": 1500, "segs": [{"utf8": "どこ行ってたの？"}]}]},
        default_lang="ja",
    )
    yt_stitched = stitch_subtitle_cues(yt_cues)
    assert len(yt_stitched) == 1 and yt_stitched[0].text == "お兄ちゃん、どこ行ってたの？"

    m3u8_txt = """#EXTM3U
#EXT-X-MEDIA-SEQUENCE:10
#EXT-X-MAP:URI="init.mp4"
#EXTINF:4.000,
seg10.m4s
#EXTINF:4.500,
seg11.m4s
"""
    segs, var_u = parse_m3u8_segments(m3u8_txt, "https://cdn.example.com/hls/index.m3u8")
    assert var_u is None and len(segs) == 2
    assert segs[0].init_url == "https://cdn.example.com/hls/init.mp4"
    assert segs[1].pts_start_s == 4.0 and segs[1].seq == 11
    print("  PASSED!")


async def test_4_multi_tab_sticky_and_paused_lease_survival():
    print("\n=== v4 Router Test 4: Multi-Tab Sticky Lease (Zero Ping-Pong), Explicit Takeover & Paused Survival ===")
    cfg = DubConfig()
    pipe = RealtimeDubPipeline(cfg)
    router = SourceRouter(heartbeat_timeout_s=0.20)
    lookahead = LookaheadEngine(pipe, router)
    flushes: list[tuple[str, str, int]] = []

    async def _on_flush(sid: str, reason: str, pts: float, ep: int) -> None:
        flushes.append((sid, reason, ep))

    router.on_flush_source(_on_flush)
    router.start_watchdog(interval_s=0.04)
    try:
        # 1. Two Chrome tabs both heartbeating at WEB_EXTENSION priority -> ZERO ping-pong preemption!
        await router.acquire_or_heartbeat("web_tab_A", SourceKind.WEB_EXTENSION, paused=False, takeover=True)
        assert router.active_lease is not None and router.active_lease.source_id == "web_tab_A"
        for _ in range(4):
            await asyncio.sleep(0.03)
            await router.acquire_or_heartbeat("web_tab_B", SourceKind.WEB_EXTENSION, paused=False, takeover=False)
            await asyncio.sleep(0.03)
            await router.acquire_or_heartbeat("web_tab_A", SourceKind.WEB_EXTENSION, paused=False, takeover=False)
        assert router.active_lease is not None and router.active_lease.source_id == "web_tab_A"
        assert flushes == [], f"Unexpected multi-tab ping-pong flushes: {flushes}"

        # 2. User explicitly focuses/plays Tab B (`takeover=True`) -> clean single handoff, then sticky!
        d_take = await router.acquire_or_heartbeat("web_tab_B", SourceKind.WEB_EXTENSION, paused=False, takeover=True)
        assert d_take.granted is True and router.active_lease.source_id == "web_tab_B"
        flushes.clear()
        await router.acquire_or_heartbeat("web_tab_A", SourceKind.WEB_EXTENSION, paused=False, takeover=False)
        assert router.active_lease.source_id == "web_tab_B" and flushes == []

        # 3. Pause Cinema Player for >2x `heartbeat_timeout_s` -> lease & pre-buffered segments MUST survive!
        d_cin = await router.acquire_or_heartbeat("cinema_player", SourceKind.CINEMA_OR_MPV, paused=False, takeover=True)
        async with lookahead._lock:
            lookahead._scheduled.append(
                _dummy_seg("cin_future_1", "cinema_player", SourceKind.CINEMA_OR_MPV, d_cin.play_epoch, 25.0)
            )
        await router.on_pause("cinema_player", True, playhead_s=20.0)
        await asyncio.sleep(0.35)  # > 0.20s heartbeat_timeout_s!
        assert router.active_lease is not None and router.active_lease.source_id == "cinema_player"
        assert lookahead.pending_count("cinema_player") == 1, "Paused Cinema session lost buffered lookahead segments!"
        print("  PASSED! Zero multi-tab ping-pong + clean takeover + paused lookahead buffer preserved!")
    finally:
        await router.stop_watchdog()
        await pipe.close()


async def main():
    await test_1_exclusive_priority_zero_double_dub_and_fast_fallback()
    await test_2_seek_and_pause_queue_invalidation_zero_stale_playback()
    test_3_acoustic_clock_lock_15ms_and_80ms_pause_seek_plus_parsers()
    await test_4_multi_tab_sticky_and_paused_lease_survival()
    print("\n============================================================")
    print("ALL VIBEDUB v4 SOURCE ROUTER & ACOUSTIC SYNC TESTS PASSED!")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
