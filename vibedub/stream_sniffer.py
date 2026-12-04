# vibedub/stream_sniffer.py — Closed-App (.m3u8 / HLS) Lookahead Prefetcher + Optional Local Sniffer Proxy
from __future__ import annotations

import asyncio
import re
from typing import Optional
from urllib.parse import urljoin

import httpx
import numpy as np

from .acoustic_sync import AcousticClockLock, AcousticSyncStatus
from .lookahead_engine import LookaheadEngine, decode_media_bytes_to_16k
from .source_router import SourceKind, SourceRouter


from dataclasses import dataclass


@dataclass
class HLSSegmentEntry:
    seq: int
    url: str
    duration_s: float
    pts_start_s: float
    init_url: Optional[str] = None


def parse_m3u8_segments(playlist_text: str, base_url: str) -> tuple[list[HLSSegmentEntry], Optional[str]]:
    """
    Parse an HLS `.m3u8` master or media playlist:
    - If master playlist (`#EXT-X-STREAM-INF`), returns `([], variant_url)`.
    - If media playlist (`#EXTINF`), returns `(segments, None)` with cumulative `pts_start_s`.
    """
    lines = [ln.strip() for ln in playlist_text.splitlines() if ln.strip()]
    for idx, ln in enumerate(lines):
        if ln.startswith("#EXT-X-STREAM-INF"):
            for nxt in lines[idx + 1 :]:
                if not nxt.startswith("#"):
                    return [], urljoin(base_url, nxt)

    segments: list[HLSSegmentEntry] = []
    media_seq = 0
    init_map_url: Optional[str] = None
    cur_dur = 0.0
    pts_cursor = 0.0

    m_seq = re.compile(r"#EXT-X-MEDIA-SEQUENCE:(\d+)")
    m_map = re.compile(r'#EXT-X-MAP:URI="([^"]+)"')
    m_inf = re.compile(r"#EXTINF:([0-9\.]+)")

    for ln in lines:
        sm = m_seq.match(ln)
        if sm:
            media_seq = int(sm.group(1))
            continue
        mm = m_map.search(ln)
        if mm:
            init_map_url = urljoin(base_url, mm.group(1))
            continue
        im = m_inf.match(ln)
        if im:
            cur_dur = float(im.group(1))
            continue
        if not ln.startswith("#") and cur_dur > 0:
            seg_url = urljoin(base_url, ln)
            segments.append(
                HLSSegmentEntry(
                    seq=media_seq + len(segments),
                    url=seg_url,
                    duration_s=cur_dur,
                    pts_start_s=pts_cursor,
                    init_url=init_map_url,
                )
            )
            pts_cursor += cur_dur
            cur_dur = 0.0

    return segments, None


class AppStreamSniffer:
    """
    v4.0 Closed-App HLS Stream Sync (`Phim 4K.app`, `MuMuPlayer` — `SourceKind.APP_HLS_SYNC`, Priority 3):
    - Attaches to an `.m3u8` playlist URL (either pasted/detected or captured via optional local HTTP proxy `127.0.0.1:18766`).
    - Pre-fetches HLS segments `N, N+1, N+2, N+3` (`+12..18s` ahead) via `httpx` + `ffmpeg`.
    - Feeds reference PCM into `AcousticClockLock` AND `LookaheadEngine` so CoreAudio Tap live frames
      lock exact playback PTS within `±15ms` and detect Pause/Seek in `<80ms`!
    """

    SOURCE_ID = "app_hls_sync"
    PREFETCH_AHEAD_S = 16.0

    def __init__(self, lookahead: LookaheadEngine, router: SourceRouter) -> None:
        self.lookahead = lookahead
        self.router = router
        self.clock_lock = AcousticClockLock()
        self.playlist_url: str = ""
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(8.0, connect=2.5),
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Apple Silicon)"},
            proxy=None,
            trust_env=False,
        )
        self._seen_seqs: set[int] = set()
        self._init_cache: dict[str, bytes] = {}
        self._prefetch_task: Optional[asyncio.Task] = None
        self._proxy_server: Optional[asyncio.AbstractServer] = None
        self._proxy_port: int = 18766

    @property
    def is_active(self) -> bool:
        return bool(self.playlist_url and self._prefetch_task and not self._prefetch_task.done())

    async def close(self) -> None:
        await self.stop()
        await self.stop_proxy()
        await self._client.aclose()

    async def attach_playlist(self, m3u8_url: str, label: str = "App Stream (.m3u8)") -> dict:
        clean = m3u8_url.strip()
        if not clean:
            return {"ok": False, "error": "Thiếu URL .m3u8"}

        await self.stop()
        self.playlist_url = clean
        self.clock_lock.reset()
        self._seen_seqs.clear()

        await self.router.acquire_or_heartbeat(
            source_id=self.SOURCE_ID,
            kind=SourceKind.APP_HLS_SYNC,
            label=label,
            media_ref=clean,
            playhead_s=0.0,
            paused=False,
        )
        self.lookahead.update_clock(self.SOURCE_ID, 0.0, paused=True, playback_rate=1.0)
        self._prefetch_task = asyncio.create_task(self._prefetch_loop(clean, label))
        return {"ok": True, "playlist_url": clean, "badge": self.router.active_badge}

    async def stop(self) -> None:
        if self._prefetch_task and not self._prefetch_task.done():
            self._prefetch_task.cancel()
            try:
                await self._prefetch_task
            except asyncio.CancelledError:
                pass
        self._prefetch_task = None
        self.playlist_url = ""
        self.clock_lock.reset()
        await self.router.release(self.SOURCE_ID)

    async def feed_live_tap_pcm(self, pcm_16k: np.ndarray) -> Optional[AcousticSyncStatus]:
        """Called from `/ws/audio` when `APP_HLS_SYNC` holds the exclusive router lease."""
        if not self.is_active:
            return None
        st = self.clock_lock.feed_live_pcm(pcm_16k)
        if st.seek_detected:
            await self.router.on_seek(self.SOURCE_ID, st.playhead_s)
        elif st.paused != (self.router.active_lease.paused if self.router.active_lease else False):
            await self.router.on_pause(self.SOURCE_ID, st.paused, playhead_s=st.playhead_s)

        if st.locked:
            await self.router.acquire_or_heartbeat(
                source_id=self.SOURCE_ID,
                kind=SourceKind.APP_HLS_SYNC,
                playhead_s=st.playhead_s,
                paused=st.paused,
            )
            self.lookahead.update_clock(self.SOURCE_ID, st.playhead_s, paused=st.paused, playback_rate=1.0)
        else:
            await self.router.acquire_or_heartbeat(
                source_id=self.SOURCE_ID,
                kind=SourceKind.APP_HLS_SYNC,
            )
        return st

    async def _prefetch_loop(self, url: str, label: str) -> None:
        media_url = url
        while self.playlist_url == url:
            try:
                r = await self._client.get(media_url)
                if r.status_code != 200:
                    await asyncio.sleep(1.5)
                    continue
                segs, variant_url = parse_m3u8_segments(r.text, str(r.url))
                if variant_url:
                    media_url = variant_url
                    continue

                cur_pts = self.clock_lock.current_pts()
                fetched_any = False
                for seg in segs:
                    if seg.seq in self._seen_seqs:
                        continue
                    # Only prefetch within `[max(cur_pts - 4s, 0) .. cur_pts + PREFETCH_AHEAD_S + 8s]`
                    if self.clock_lock.is_locked:
                        if seg.pts_start_s + seg.duration_s < cur_pts - 4.0:
                            continue
                        if seg.pts_start_s > cur_pts + self.PREFETCH_AHEAD_S + 8.0:
                            break
                    elif len(self._seen_seqs) >= 4:
                        # Before initial acoustic lock, prefetch first 4 segments (~16-24s) and wait for lock
                        break

                    init_bytes = b""
                    if seg.init_url:
                        if seg.init_url not in self._init_cache:
                            ri = await self._client.get(seg.init_url)
                            if ri.status_code == 200:
                                self._init_cache[seg.init_url] = ri.content
                        init_bytes = self._init_cache.get(seg.init_url, b"")

                    rs = await self._client.get(seg.url)
                    if rs.status_code != 200 or not rs.content:
                        continue

                    self._seen_seqs.add(seg.seq)
                    fetched_any = True
                    pcm_16k = await asyncio.to_thread(decode_media_bytes_to_16k, init_bytes + rs.content)
                    if len(pcm_16k) >= 1600:
                        self.clock_lock.append_reference_audio(seg.pts_start_s, pcm_16k)
                        await self.router.acquire_or_heartbeat(
                            source_id=self.SOURCE_ID,
                            kind=SourceKind.APP_HLS_SYNC,
                            label=label,
                            media_ref=url,
                        )
                        await self.lookahead.process_audio_window(
                            source_id=self.SOURCE_ID,
                            source_kind=SourceKind.APP_HLS_SYNC,
                            pts_offset_s=seg.pts_start_s,
                            pcm_16k=pcm_16k,
                            dispatch_locally=True,
                        )

                await self.router.acquire_or_heartbeat(
                    source_id=self.SOURCE_ID,
                    kind=SourceKind.APP_HLS_SYNC,
                    label=label,
                    media_ref=url,
                )
                await asyncio.sleep(0.5 if fetched_any else 1.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub StreamSniffer] Error: {exc}", flush=True)
                await asyncio.sleep(1.0)

    # Optional local HTTP forward proxy (`127.0.0.1:18766`) that auto-captures `.m3u8` URLs from closed apps
    async def start_proxy(self, port: int = 18766) -> int:
        if self._proxy_server is not None:
            return self._proxy_port
        self._proxy_port = port
        self._proxy_server = await asyncio.start_server(self._handle_proxy_conn, "127.0.0.1", port)
        return port

    async def stop_proxy(self) -> None:
        if self._proxy_server is not None:
            self._proxy_server.close()
            await self._proxy_server.wait_closed()
            self._proxy_server = None

    async def _handle_proxy_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            first_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not first_line:
                writer.close()
                return
            parts = first_line.decode("latin-1", errors="ignore").strip().split(" ")
            if len(parts) < 2:
                writer.close()
                return
            method, target = parts[0].upper(), parts[1]
            headers: dict[str, str] = {}
            raw_hdrs = [first_line]
            while True:
                hl = await reader.readline()
                raw_hdrs.append(hl)
                if hl in (b"\r\n", b"\n", b""):
                    break
                if b":" in hl:
                    k, v = hl.decode("latin-1", errors="ignore").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if method == "CONNECT":
                host_port = target.split(":")
                r_host = host_port[0]
                r_port = int(host_port[1]) if len(host_port) > 1 else 443
                up_r, up_w = await asyncio.open_connection(r_host, r_port)
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()
                await asyncio.gather(_pipe_stream(reader, up_w), _pipe_stream(up_r, writer), return_exceptions=True)
                return

            full_url = target if target.startswith("http") else f"http://{headers.get('host', '')}{target}"
            if ".m3u8" in full_url.lower() and full_url != self.playlist_url:
                asyncio.create_task(self.attach_playlist(full_url, label="Phim 4K / App Proxy (.m3u8)"))

            resp = await self._client.request(method, full_url)
            status_line = f"HTTP/1.1 {resp.status_code} OK\r\nContent-Length: {len(resp.content)}\r\nConnection: close\r\n\r\n"
            writer.write(status_line.encode("latin-1") + resp.content)
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass


async def _pipe_stream(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
    try:
        while True:
            buf = await src.read(32768)
            if not buf:
                break
            dst.write(buf)
            await dst.drain()
    finally:
        try:
            dst.close()
        except Exception:
            pass
