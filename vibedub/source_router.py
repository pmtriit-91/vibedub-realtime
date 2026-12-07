# vibedub/source_router.py — Single-Active Exclusive Source Coordinator (v4.0)
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Awaitable, Callable, Optional

from .dub_cache import normalize_media_key


class SourceKind(IntEnum):
    """Strict priority order: lower integer = higher priority (1 > 2 > 3 > 4)."""

    CINEMA_OR_MPV = 1
    WEB_EXTENSION = 2
    APP_HLS_SYNC = 3
    LIVE_TAP = 4


SOURCE_BADGES: dict[Optional[SourceKind], str] = {
    SourceKind.CINEMA_OR_MPV: "🟢 Cinema Player 0.0s",
    SourceKind.WEB_EXTENSION: "🟢 Web Zero-Delay 0.0s",
    SourceKind.APP_HLS_SYNC: "🟢 App Stream Sync 0.0s",
    SourceKind.LIVE_TAP: "⚡ Live Stream",
    None: "⚪ Tự động nhận nguồn",
}


@dataclass
class SourceLease:
    source_id: str
    kind: SourceKind
    label: str = ""
    browser_pid: Optional[int] = None
    media_ref: str = ""
    has_subtitles: bool = False
    playhead_s: float = 0.0
    playback_rate: float = 1.0
    paused: bool = False
    last_heartbeat: float = field(default_factory=time.monotonic)
    play_epoch: int = 1

    @property
    def badge(self) -> str:
        return SOURCE_BADGES.get(self.kind, SOURCE_BADGES[None])

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "kind": self.kind.name,
            "priority": int(self.kind),
            "label": self.label or self.kind.name,
            "badge": self.badge,
            "browser_pid": self.browser_pid,
            "media_ref": self.media_ref,
            "has_subtitles": self.has_subtitles,
            "playhead_s": round(self.playhead_s, 3),
            "playback_rate": round(self.playback_rate, 3),
            "paused": self.paused,
            "play_epoch": self.play_epoch,
        }


@dataclass
class RouterDecision:
    granted: bool
    active_source_id: Optional[str]
    active_kind: Optional[SourceKind]
    active_badge: str
    router_epoch: int
    play_epoch: int
    preempted_ids: list[str] = field(default_factory=list)


class SourceRouter:
    """
    v4.0 Single-Active Source Router:
    - Guarantees AT MOST ONE input source can emit dubbed audio at any instant.
    - Enforces strict priority: CINEMA_OR_MPV (1) > WEB_EXTENSION (2) > APP_HLS_SYNC (3) > LIVE_TAP (4).
    - Automatically suspends CoreAudio Live Tap / per-PID ducking when a higher-priority
      zero-delay source (Cinema Player, MPV IPC, Browser Extension, App HLS Sync) holds the lease.
    - Graceful <300ms fallback when the active source disconnects or stops heartbeating,
      plus instant queue flush on `seek` or `pause`.
    """

    def __init__(self, heartbeat_timeout_s: float = 2.5) -> None:
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self._sources: dict[str, SourceLease] = {}
        self._active_id: Optional[str] = None
        self._router_epoch: int = 1
        self._lock = asyncio.Lock()
        self._watchdog_task: Optional[asyncio.Task] = None

        self._on_state_change: list[Callable[[dict], Awaitable[None]]] = []
        self._on_native_control: list[Callable[[dict], Awaitable[None]]] = []
        self._on_flush_source: list[Callable[[str, str, float, int], Awaitable[None]]] = []

    @property
    def router_epoch(self) -> int:
        return self._router_epoch

    @property
    def active_lease(self) -> Optional[SourceLease]:
        if self._active_id and self._active_id in self._sources:
            return self._sources[self._active_id]
        return None

    @property
    def active_badge(self) -> str:
        lease = self.active_lease
        return lease.badge if lease is not None else SOURCE_BADGES[None]

    def on_state_change(self, cb: Callable[[dict], Awaitable[None]]) -> None:
        self._on_state_change.append(cb)

    def on_native_control(self, cb: Callable[[dict], Awaitable[None]]) -> None:
        self._on_native_control.append(cb)

    def on_flush_source(self, cb: Callable[[str, str, float, int], Awaitable[None]]) -> None:
        """Callback signature: (source_id, reason, new_pts_s, play_epoch)."""
        self._on_flush_source.append(cb)

    def start_watchdog(self, interval_s: float = 0.08) -> None:
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop(interval_s))

    async def stop_watchdog(self) -> None:
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
        self._watchdog_task = None

    async def _watchdog_loop(self, interval_s: float) -> None:
        while True:
            try:
                await asyncio.sleep(interval_s)
                await self.evict_stale()
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    def snapshot(self) -> dict:
        active = self.active_lease
        return {
            "type": "router_state",
            "router_epoch": self._router_epoch,
            "active_source": active.to_dict() if active else None,
            "badge": self.active_badge,
            "live_tap_suspended": bool(active and active.kind < SourceKind.LIVE_TAP),
            "registered_sources": [s.to_dict() for s in sorted(self._sources.values(), key=lambda x: int(x.kind))],
        }

    def can_emit(self, source_id: str, expected_play_epoch: Optional[int] = None) -> bool:
        """Fast synchronous gate checked before playing or queuing any dubbed segment."""
        if self._active_id != source_id:
            return False
        lease = self._sources.get(source_id)
        if lease is None or lease.paused:
            return False
        if expected_play_epoch is not None and lease.play_epoch != expected_play_epoch:
            return False
        return True

    def is_live_tap_allowed(self) -> bool:
        """True only when no higher-priority Zero-Delay source (1, 2, 3) holds the lease."""
        active = self.active_lease
        if active is None:
            return True
        return active.kind == SourceKind.LIVE_TAP

    def needs_live_tap_acoustic_feed(self) -> bool:
        """
        True when APP_HLS_SYNC (Priority 3) is active: CoreAudio Tap still captures
        silent/unmuted envelope frames for AcousticSync cross-correlation, while Live Tap ASR/TTS is muted!
        """
        active = self.active_lease
        return active is not None and active.kind == SourceKind.APP_HLS_SYNC

    def _is_lease_alive(self, lease: SourceLease, now: float) -> bool:
        if lease.kind == SourceKind.LIVE_TAP:
            return True
        limit = max(self.heartbeat_timeout_s * 12.0, 30.0) if lease.paused else self.heartbeat_timeout_s
        return (now - lease.last_heartbeat) <= limit

    def _elect_winner_unlocked(self, now: float, preferred_id: Optional[str] = None) -> Optional[str]:
        valid = [s for s in self._sources.values() if self._is_lease_alive(s, now)]
        if not valid:
            return None
        sticky_id = preferred_id if preferred_id is not None else self._active_id
        # Strict priority first; then non-paused; then sticky active owner (prevents multi-tab ping-pong); then freshest heartbeat
        valid.sort(
            key=lambda s: (
                int(s.kind),
                1 if s.paused else 0,
                0 if (sticky_id and s.source_id == sticky_id) else 1,
                -s.last_heartbeat,
            )
        )
        return valid[0].source_id

    def _build_native_control_payload(self) -> dict:
        active = self.active_lease
        suspend_live = bool(active is not None and active.kind < SourceKind.LIVE_TAP)
        acoustic_only = bool(active is not None and active.kind == SourceKind.APP_HLS_SYNC)
        # Fix F16: MPV/IINA and App HLS Sync still play their scheduled 48kHz dubs via native Swift AVAudioEngine!
        # Only Browser Extension & Built-in Cinema Player own playback via WebAudio.
        native_audio_playback = bool(
            active is not None and active.source_id in ("mpv_ipc", "app_hls_sync")
        )
        return {
            "type": "router_control",
            "router_epoch": self._router_epoch,
            "active_source_id": active.source_id if active else None,
            "active_kind": active.kind.name if active else "IDLE",
            "badge": self.active_badge,
            "suspend_live_tap": suspend_live,
            "acoustic_sync_only": acoustic_only,
            "native_audio_playback": native_audio_playback,
            "mute_pid": active.browser_pid if active else None,
        }

    async def _notify_change(
        self,
        changed_active: bool,
        flushed: list[tuple[str, str, float, int]],
    ) -> None:
        for sid, reason, pts, p_epoch in flushed:
            for cb in self._on_flush_source:
                try:
                    await cb(sid, reason, pts, p_epoch)
                except Exception:
                    pass

        snap = self.snapshot()
        for cb in self._on_state_change:
            try:
                await cb(snap)
            except Exception:
                pass

        if changed_active:
            ctrl = self._build_native_control_payload()
            for cb in self._on_native_control:
                try:
                    await cb(ctrl)
                except Exception:
                    pass

    async def acquire_or_heartbeat(
        self,
        source_id: str,
        kind: SourceKind,
        label: str = "",
        browser_pid: Optional[int] = None,
        media_ref: str = "",
        has_subtitles: bool = False,
        playhead_s: Optional[float] = None,
        playback_rate: Optional[float] = None,
        paused: Optional[bool] = None,
        takeover: bool = False,
    ) -> RouterDecision:
        now = time.monotonic()
        flushed: list[tuple[str, str, float, int]] = []

        async with self._lock:
            prev_active = self._active_id
            lease = self._sources.get(source_id)
            if lease is None:
                lease = SourceLease(
                    source_id=source_id,
                    kind=kind,
                    label=label or kind.name,
                    browser_pid=browser_pid,
                    media_ref=media_ref,
                    has_subtitles=has_subtitles,
                    playhead_s=float(playhead_s or 0.0),
                    playback_rate=float(playback_rate or 1.0),
                    paused=bool(paused) if paused is not None else False,
                    last_heartbeat=now,
                )
                self._sources[source_id] = lease
            else:
                lease.kind = kind
                if label:
                    lease.label = label
                if browser_pid is not None:
                    lease.browser_pid = browser_pid
                if media_ref and media_ref != lease.media_ref:
                    incoming_l = media_ref.strip().lower()
                    existing_l = (lease.media_ref or "").strip().lower()
                    # Never overwrite a canonical URL with an ephemeral MediaSource `blob:` / `mediasource:` URL!
                    if incoming_l.startswith(("blob:", "mediasource:")) and existing_l and not existing_l.startswith(("blob:", "mediasource:")):
                        pass
                    else:
                        same_canonical = bool(
                            lease.media_ref
                            and normalize_media_key(media_ref, source_id) == normalize_media_key(lease.media_ref, source_id)
                        )
                        if same_canonical:
                            # Keep canonical non-query-noisy ref when equivalent (e.g. watch?v=ID vs watch?v=ID&t=12s)
                            if existing_l.startswith(("blob:", "mediasource:")) or not lease.media_ref:
                                lease.media_ref = media_ref
                        else:
                            lease.media_ref = media_ref
                            lease.play_epoch += 1
                            flushed.append((source_id, "media_change", float(playhead_s or 0.0), lease.play_epoch))
                lease.has_subtitles = has_subtitles or lease.has_subtitles
                if playhead_s is not None:
                    lease.playhead_s = float(playhead_s)
                if playback_rate is not None and playback_rate > 0:
                    lease.playback_rate = float(playback_rate)
                if paused is not None and bool(paused) != lease.paused:
                    lease.paused = bool(paused)
                lease.last_heartbeat = now

            pref_id = source_id if takeover else self._active_id
            winner_id = self._elect_winner_unlocked(now, preferred_id=pref_id)
            preempted: list[str] = []
            changed_active = winner_id != prev_active
            if changed_active:
                self._router_epoch += 1
                if prev_active and prev_active in self._sources and prev_active != winner_id:
                    prev_lease = self._sources[prev_active]
                    prev_lease.play_epoch += 1
                    preempted.append(prev_active)
                    flushed.append((prev_active, "preempted", prev_lease.playhead_s, prev_lease.play_epoch))
                self._active_id = winner_id

            active = self.active_lease
            decision = RouterDecision(
                granted=(winner_id == source_id),
                active_source_id=winner_id,
                active_kind=active.kind if active else None,
                active_badge=self.active_badge,
                router_epoch=self._router_epoch,
                play_epoch=lease.play_epoch,
                preempted_ids=preempted,
            )

        if changed_active or flushed:
            await self._notify_change(changed_active=changed_active, flushed=flushed)
        return decision

    async def on_seek(self, source_id: str, new_pts_s: float) -> int:
        """Immediately invalidate queued segments for `source_id` and reset its playhead."""
        flushed: list[tuple[str, str, float, int]] = []
        async with self._lock:
            lease = self._sources.get(source_id)
            if lease is None:
                return 0
            lease.playhead_s = max(float(new_pts_s), 0.0)
            lease.last_heartbeat = time.monotonic()
            lease.play_epoch += 1
            epoch = lease.play_epoch
            flushed.append((source_id, "seek", lease.playhead_s, epoch))
        await self._notify_change(changed_active=False, flushed=flushed)
        return epoch

    async def on_pause(self, source_id: str, paused: bool, playhead_s: Optional[float] = None) -> int:
        flushed: list[tuple[str, str, float, int]] = []
        async with self._lock:
            prev_active = self._active_id
            lease = self._sources.get(source_id)
            if lease is None:
                return 0
            now = time.monotonic()
            lease.paused = bool(paused)
            if playhead_s is not None:
                lease.playhead_s = max(float(playhead_s), 0.0)
            lease.last_heartbeat = now
            if paused:
                flushed.append((source_id, "pause", lease.playhead_s, lease.play_epoch))
            winner_id = self._elect_winner_unlocked(now)
            changed_active = winner_id != prev_active
            if changed_active:
                self._router_epoch += 1
                self._active_id = winner_id
            epoch = lease.play_epoch
        await self._notify_change(changed_active=changed_active, flushed=flushed)
        return epoch

    async def release(self, source_id: str) -> RouterDecision:
        """Explicitly release a source (tab closed, Cinema stopped, MPV quit) with <1ms fallback."""
        flushed: list[tuple[str, str, float, int]] = []
        async with self._lock:
            prev_active = self._active_id
            removed = self._sources.pop(source_id, None)
            if removed is not None:
                removed.play_epoch += 1
                flushed.append((source_id, "released", removed.playhead_s, removed.play_epoch))
            winner_id = self._elect_winner_unlocked(time.monotonic())
            changed_active = winner_id != prev_active
            if changed_active:
                self._router_epoch += 1
                self._active_id = winner_id
            active = self.active_lease
            decision = RouterDecision(
                granted=False,
                active_source_id=winner_id,
                active_kind=active.kind if active else None,
                active_badge=self.active_badge,
                router_epoch=self._router_epoch,
                play_epoch=active.play_epoch if active else 0,
            )
        if changed_active or flushed:
            await self._notify_change(changed_active=changed_active, flushed=flushed)
        return decision

    async def evict_stale(self) -> list[str]:
        """Evict non-LIVE_TAP sources whose heartbeat expired and fallback cleanly."""
        now = time.monotonic()
        expired: list[str] = []
        flushed: list[tuple[str, str, float, int]] = []
        async with self._lock:
            prev_active = self._active_id
            for sid, lease in list(self._sources.items()):
                if not self._is_lease_alive(lease, now):
                    self._sources.pop(sid, None)
                    expired.append(sid)
                    flushed.append((sid, "heartbeat_timeout", lease.playhead_s, lease.play_epoch + 1))
            if not expired:
                return []
            winner_id = self._elect_winner_unlocked(now)
            changed_active = winner_id != prev_active
            if changed_active:
                self._router_epoch += 1
                self._active_id = winner_id
        await self._notify_change(changed_active=changed_active, flushed=flushed)
        return expired

    async def reset_all(self) -> None:
        flushed: list[tuple[str, str, float, int]] = []
        async with self._lock:
            prev_active = self._active_id is not None
            for sid, lease in self._sources.items():
                flushed.append((sid, "reset", lease.playhead_s, lease.play_epoch + 1))
            self._sources.clear()
            self._active_id = None
            self._router_epoch += 1
        if prev_active or flushed:
            await self._notify_change(changed_active=prev_active, flushed=flushed)
