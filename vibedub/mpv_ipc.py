# vibedub/mpv_ipc.py — IINA / MPV Unix Socket JSON-IPC & Lua Lookahead Bridge (+12s Zero-Delay)
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Optional

from .cinema_scout import _extract_embedded_subtitles, _probe_media, decode_scout_audio_slice
from .lookahead_engine import LookaheadEngine, SubCue
from .source_router import SourceKind, SourceRouter


class MPVIPCBridge:
    """
    v4.0 IINA / MPV Zero-Delay Bridge (`SourceKind.CINEMA_OR_MPV`, Priority 1):
    - Connects to MPV/IINA's Unix JSON-IPC socket (`/tmp/vibedub-mpv.sock`) OR accepts
      direct state events from `integrations/vibedub_mpv.lua`.
    - Pre-reads local movie audio `+12..15s` ahead of `time-pos` directly from disk from `0.00s`.
    - Dispatches scheduled 48kHz dubbed segments via `LookaheadEngine`'s monotonic scheduler
      with `<20ms` lip-sync accuracy, pausing & seeking instantaneously with MPV/IINA!
    """

    SOURCE_ID = "mpv_ipc"
    DEFAULT_SOCK = "/tmp/vibedub-mpv.sock"
    LOOKAHEAD_S = 14.0
    STEP_S = 6.5

    def __init__(self, lookahead: LookaheadEngine, router: SourceRouter) -> None:
        self.lookahead = lookahead
        self.router = router
        self.socket_path: str = self.DEFAULT_SOCK
        self.media_path: str = ""
        self.duration_s: float = 0.0
        self.has_center_51: bool = False
        self.cues: list[SubCue] = []
        self.playhead_s: float = 0.0
        self.paused: bool = True
        self.speed: float = 1.0
        self._scout_cursor_s: float = 0.0
        self._ipc_task: Optional[asyncio.Task] = None
        self._scout_task: Optional[asyncio.Task] = None
        self._vocal_restore_task: Optional[asyncio.Task] = None
        self._vocal_cut_active: bool = False
        self._writer: Optional[asyncio.StreamWriter] = None
        self._wakeup = asyncio.Event()

    async def attach_socket(self, socket_path: str = DEFAULT_SOCK) -> bool:
        self.socket_path = socket_path or self.DEFAULT_SOCK
        if not os.path.exists(self.socket_path):
            return False
        if self._ipc_task and not self._ipc_task.done():
            self._ipc_task.cancel()
            try:
                await self._ipc_task
            except asyncio.CancelledError:
                pass
        self._ipc_task = asyncio.create_task(self._socket_loop(self.socket_path))
        return True

    async def stop(self) -> None:
        if self._vocal_restore_task and not self._vocal_restore_task.done():
            self._vocal_restore_task.cancel()
        self._vocal_restore_task = None
        await self.set_vocal_cut(False)
        for t in (self._ipc_task, self._scout_task):
            if t and not t.done():
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        self._ipc_task = None
        self._scout_task = None
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None
        self.media_path = ""
        await self.router.release(self.SOURCE_ID)

    async def send_mpv_command(self, command: list) -> None:
        if self._writer is None:
            return
        try:
            line = json.dumps({"command": command}, ensure_ascii=False) + "\n"
            self._writer.write(line.encode("utf-8"))
            await self._writer.drain()
        except Exception:
            pass

    async def set_vocal_cut(self, active: bool) -> None:
        """Dynamic speech-gated MPV vocal filter (F16): active ONLY during dubbed dialogue, 0% muffling during music/silence!"""
        want = bool(active)
        if want == self._vocal_cut_active:
            return
        self._vocal_cut_active = want
        if self._writer is None:
            return
        if want:
            await self.send_mpv_command(["af", "remove", "@vibedub"])
            await self.send_mpv_command(
                ["af", "add", "@vibedub:lavfi=[stereotools=mlev=0.22:slev=1.0]"]
            )
        else:
            await self.send_mpv_command(["af", "remove", "@vibedub"])

    async def pulse_vocal_cut(self, duration_s: float) -> None:
        """Activate dynamic vocal cut for `[0 .. duration_s + 0.08s]`, then restore full original stereo audio."""
        if self._vocal_restore_task and not self._vocal_restore_task.done():
            self._vocal_restore_task.cancel()
        await self.set_vocal_cut(True)
        hold_s = max(float(duration_s) + 0.08, 0.25)

        async def _restore() -> None:
            try:
                await asyncio.sleep(hold_s)
                await self.set_vocal_cut(False)
            except asyncio.CancelledError:
                pass

        self._vocal_restore_task = asyncio.create_task(_restore())

    async def handle_state_update(
        self,
        path: Optional[str] = None,
        time_pos: Optional[float] = None,
        paused: Optional[bool] = None,
        speed: Optional[float] = None,
        event: str = "tick",
    ) -> dict:
        if event in ("shutdown", "end-file"):
            await self.stop()
            return {"ok": True, "active": False}

        path_changed = False
        if path and path != self.media_path:
            self.media_path = path
            path_changed = True
            probe = await asyncio.to_thread(_probe_media, path)
            fmt = probe.get("format") or {}
            self.duration_s = float(fmt.get("duration") or 0.0)
            self.has_center_51 = any(
                st.get("codec_type") == "audio" and int(st.get("channels") or 2) >= 6
                for st in (probe.get("streams") or [])
            )
            self.cues = []
            for st in (probe.get("streams") or []):
                if st.get("codec_type") == "subtitle":
                    cname = (st.get("codec_name") or "").lower()
                    if cname in ("subrip", "srt", "ass", "ssa", "webvtt", "mov_text"):
                        slang = ((st.get("tags") or {}).get("language") or "").lower()
                        if not slang.startswith("vi"):
                            lang_hint = "ja" if slang.startswith(("ja", "jpn")) else ("zh" if slang.startswith(("zh", "chi")) else ("ru" if slang.startswith("ru") else ("en" if slang.startswith("en") else "auto")))
                            self.cues = await asyncio.to_thread(_extract_embedded_subtitles, path, int(st.get("index", 0)), lang_hint)
                            break
            self._scout_cursor_s = max(float(time_pos or 0.0), 0.0)

        if speed is not None and speed > 0:
            self.speed = float(speed)
        if paused is not None:
            self.paused = bool(paused)

        seeked = event == "seek"
        if time_pos is not None:
            new_t = max(float(time_pos), 0.0)
            if abs(new_t - self.playhead_s) > 1.5 and not path_changed:
                seeked = True
            self.playhead_s = new_t

        if not self.media_path:
            return {"ok": False, "error": "Chưa có đường dẫn video MPV/IINA"}

        if seeked or path_changed:
            self._scout_cursor_s = self.playhead_s
            if self._vocal_restore_task and not self._vocal_restore_task.done():
                self._vocal_restore_task.cancel()
            await self.set_vocal_cut(False)
            await self.router.on_seek(self.SOURCE_ID, self.playhead_s)
        if self.paused:
            await self.set_vocal_cut(False)

        await self.router.acquire_or_heartbeat(
            source_id=self.SOURCE_ID,
            kind=SourceKind.CINEMA_OR_MPV,
            label=f"IINA/MPV: {Path(self.media_path).name[:32]}",
            media_ref=self.media_path,
            has_subtitles=len(self.cues) > 0,
            playhead_s=self.playhead_s,
            playback_rate=self.speed,
            paused=self.paused,
            takeover=path_changed or (event == "file-loaded"),
        )
        self.lookahead.update_clock(
            self.SOURCE_ID,
            self.playhead_s,
            paused=self.paused,
            playback_rate=self.speed,
        )

        if self._scout_task is None or self._scout_task.done():
            self._scout_task = asyncio.create_task(self._scout_loop())
        self._wakeup.set()
        return {
            "ok": True,
            "active": True,
            "badge": self.router.active_badge,
            "buffered_ahead_s": round(max(self._scout_cursor_s - self.playhead_s, 0.0), 2),
        }

    async def _socket_loop(self, sock_path: str) -> None:
        try:
            reader, writer = await asyncio.open_unix_connection(sock_path)
            self._writer = writer
            for idx, prop in enumerate(("path", "time-pos", "pause", "speed"), start=1):
                await self.send_mpv_command(["observe_property", idx, prop])

            # Ensure clean stereo audio on connect — dynamic speech-gated `@vibedub` activates ONLY during speech!
            await self.send_mpv_command(["af", "remove", "@vibedub"])
            self._vocal_cut_active = False

            while True:
                raw_line = await reader.readline()
                if not raw_line:
                    break
                msg = json.loads(raw_line.decode("utf-8", errors="ignore"))
                ev = msg.get("event")
                if ev == "property-change":
                    prop_name = msg.get("name")
                    val = msg.get("data")
                    if prop_name == "path" and isinstance(val, str):
                        await self.handle_state_update(path=val, event="file-loaded")
                    elif prop_name == "time-pos" and isinstance(val, (int, float)):
                        await self.handle_state_update(time_pos=float(val))
                    elif prop_name == "pause" and isinstance(val, bool):
                        await self.handle_state_update(paused=val)
                    elif prop_name == "speed" and isinstance(val, (int, float)):
                        await self.handle_state_update(speed=float(val))
                elif ev in ("seek", "playback-restart"):
                    await self.handle_state_update(event="seek")
                elif ev in ("end-file", "shutdown"):
                    await self.handle_state_update(event="shutdown")
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[VibeDub MPV-IPC] Disconnected ({sock_path}): {exc}", flush=True)
        finally:
            self._writer = None
            await self.router.release(self.SOURCE_ID)

    async def _scout_loop(self) -> None:
        while self.media_path:
            try:
                dur_lim = self.duration_s if self.duration_s > 0 else 1e9
                if self._scout_cursor_s >= dur_lim - 0.15 or (self._scout_cursor_s - self.playhead_s) >= self.LOOKAHEAD_S:
                    self._wakeup.clear()
                    try:
                        await asyncio.wait_for(self._wakeup.wait(), timeout=0.30)
                    except asyncio.TimeoutError:
                        pass
                    continue

                win_start = self._scout_cursor_s
                win_dur = min(self.STEP_S, max(dur_lim - win_start, 0.5))
                cur_path = self.media_path
                pcm_16k = await asyncio.to_thread(
                    decode_scout_audio_slice,
                    cur_path,
                    win_start,
                    win_dur + 0.30,
                    self.has_center_51,
                )
                if cur_path != self.media_path or abs(self._scout_cursor_s - win_start) > 0.5:
                    continue
                self._scout_cursor_s = win_start + win_dur
                if self.cues:
                    win_cues = [
                        c for c in self.cues if c.pts_end > win_start and c.pts_start < (win_start + win_dur + 0.30)
                    ]
                    if win_cues:
                        await self.lookahead.submit_cues_window(
                            source_id=self.SOURCE_ID,
                            source_kind=SourceKind.CINEMA_OR_MPV,
                            cues=win_cues,
                            window_pcm_16k=pcm_16k,
                            window_pts_offset_s=win_start,
                            stitch=False,
                            dispatch_locally=True,
                        )
                elif len(pcm_16k) >= 1600:
                    await self.lookahead.submit_audio_window(
                        source_id=self.SOURCE_ID,
                        source_kind=SourceKind.CINEMA_OR_MPV,
                        pts_offset_s=win_start,
                        pcm_16k=pcm_16k,
                        dispatch_locally=True,  # Dispatched at exact PTS via VibeDub native 48kHz CoreAudio!
                    )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub MPVScout] Error: {exc}", flush=True)
                await asyncio.sleep(0.3)
