// web/cinema.js — Built-in VibeDub Zero-Delay Cinema Player (+15s Scout, 5.1 Center Split & WebAudio Mid-Side Vocal Cut)

(() => {
  const $ = (id) => document.getElementById(id);

  let audioCtx = null;
  let midCut1 = null;
  let midCut2 = null;
  let midGain = null;
  let dubGain = null;
  let videoHooked = false;

  let currentSession = null;
  const scheduledSegments = new Map();
  const playedIds = new Set();
  const activeNodes = new Set();

  const isNative = () => !!(window.webkit?.messageHandlers?.vibedub);

  function ensureCinemaWebAudio(video) {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC({ sampleRate: 48000 });
      dubGain = audioCtx.createGain();
      dubGain.gain.value = 1.0;
      dubGain.connect(audioCtx.destination);
    }
    if (videoHooked || !video) return;

    try {
      const src = audioCtx.createMediaElementSource(video);
      const splitter = audioCtx.createChannelSplitter(2);
      const merger = audioCtx.createChannelMerger(2);

      const gL2M = audioCtx.createGain(); gL2M.gain.value = 0.5;
      const gR2M = audioCtx.createGain(); gR2M.gain.value = 0.5;
      const gL2S = audioCtx.createGain(); gL2S.gain.value = 0.5;
      const gR2S = audioCtx.createGain(); gR2S.gain.value = -0.5;

      const midNode = audioCtx.createGain();
      const sideNode = audioCtx.createGain();
      const sideInv = audioCtx.createGain(); sideInv.gain.value = -1.0;

      midCut1 = audioCtx.createBiquadFilter();
      midCut1.type = "peaking";
      midCut1.frequency.value = 580;
      midCut1.Q.value = 0.75;
      midCut1.gain.value = 0;

      midCut2 = audioCtx.createBiquadFilter();
      midCut2.type = "peaking";
      midCut2.frequency.value = 2150;
      midCut2.Q.value = 0.85;
      midCut2.gain.value = 0;

      midGain = audioCtx.createGain();
      midGain.gain.value = 1.0;

      src.connect(splitter);
      splitter.connect(gL2M, 0);
      splitter.connect(gR2M, 1);
      gL2M.connect(midNode);
      gR2M.connect(midNode);

      splitter.connect(gL2S, 0);
      splitter.connect(gR2S, 1);
      gL2S.connect(sideNode);
      gR2S.connect(sideNode);

      midNode.connect(midCut1);
      midCut1.connect(midCut2);
      midCut2.connect(midGain);

      midGain.connect(merger, 0, 0);
      sideNode.connect(merger, 0, 0);

      midGain.connect(merger, 0, 1);
      sideNode.connect(sideInv);
      sideInv.connect(merger, 0, 1);

      merger.connect(audioCtx.destination);
      videoHooked = true;
    } catch (err) {
      console.warn("Cinema WebAudio fallback:", err);
      videoHooked = true;
    }
  }

  function setMidSideCut(active) {
    // If movie already had 5.1 Center channel recessed in fMP4 stream, keep stereo untouched!
    if (currentSession?.has_surround_center) return;
    if (!audioCtx || !midCut1 || !midCut2 || !midGain) return;
    const now = audioCtx.currentTime;
    midCut1.gain.setTargetAtTime(active ? -14.0 : 0.0, now, 0.018);
    midCut2.gain.setTargetAtTime(active ? -14.0 : 0.0, now, 0.018);
    midGain.gain.setTargetAtTime(active ? 0.40 : 1.0, now, 0.020);
  }

  function flushDubNodes() {
    for (const n of activeNodes) {
      try {
        n.stop(0);
        n.disconnect();
      } catch (_) {}
    }
    activeNodes.clear();
    setMidSideCut(false);
    const subOverlay = $("cinemaSubOverlay");
    if (subOverlay) subOverlay.hidden = true;
  }

  function b64ToArrayBuffer(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8.buffer;
  }

  async function ingestScheduledDub(seg) {
    if (!currentSession) return;
    const video = $("cinemaVideo");
    ensureCinemaWebAudio(video);
    if (!audioCtx || !seg.wav_b64) return;
    try {
      const audioBuf = await audioCtx.decodeAudioData(b64ToArrayBuffer(seg.wav_b64));
      scheduledSegments.set(seg.seg_id, { ...seg, audioBuf });
      updateBufferBadge();
      pumpCinemaSchedule();
    } catch (e) {
      console.error("decodeAudioData error", e);
    }
  }

  function updateBufferBadge() {
    const video = $("cinemaVideo");
    const badge = $("cinemaAheadStat");
    if (!video || !badge) return;
    const cur = video.currentTime || 0;
    let maxEnd = cur;
    for (const s of scheduledSegments.values()) {
      if (s.pts_end > maxEnd) maxEnd = s.pts_end;
    }
    const ahead = Math.max(0, maxEnd - cur);
    badge.textContent = `Đệm đọc trước: +${ahead.toFixed(1)}s`;
  }

  function pumpCinemaSchedule() {
    const video = $("cinemaVideo");
    if (!video || video.paused || !audioCtx || !currentSession) return;
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }

    const curT = video.currentTime;
    const rate = video.playbackRate || 1.0;
    updateBufferBadge();

    for (const [id, seg] of scheduledSegments.entries()) {
      if (playedIds.has(id)) continue;
      const dt = seg.pts_start - curT;
      if (dt < -0.55) {
        playedIds.add(id);
        scheduledSegments.delete(id);
        continue;
      }
      if (dt <= 2.4) {
        playedIds.add(id);
        const wallDelay = Math.max(dt / rate, 0);
        const startAt = audioCtx.currentTime + wallDelay;

        const src = audioCtx.createBufferSource();
        src.buffer = seg.audioBuf;
        src.playbackRate.value = rate;
        src.connect(dubGain);
        activeNodes.add(src);
        src.start(startAt);

        setTimeout(() => {
          if (!video || video.paused || !currentSession) return;
          setMidSideCut(true);
          const ov = $("cinemaSubOverlay");
          if (ov) {
            ov.hidden = false;
            $("cinemaSubSpeaker").textContent = seg.speaker_name || "";
            $("cinemaSubSpeaker").style.background = seg.speaker_color || "#38bdf8";
            $("cinemaSubVi").textContent = seg.vi_text || "";
            $("cinemaSubOrig").textContent = seg.source_text || "";
          }
        }, Math.round(wallDelay * 1000));

        src.onended = () => {
          activeNodes.delete(src);
          scheduledSegments.delete(id);
          if (activeNodes.size === 0) {
            setMidSideCut(false);
            const ov = $("cinemaSubOverlay");
            if (ov) ov.hidden = true;
          }
        };
      }
    }
  }

  async function syncServerClock(seeked = false) {
    const video = $("cinemaVideo");
    if (!video || !currentSession) return;
    try {
      const resp = await fetch("/api/cinema/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          playhead_s: video.currentTime || 0,
          paused: video.paused,
          playback_rate: video.playbackRate || 1.0,
          seeked,
        }),
      });
      const data = await resp.json();
      if (data.ok && typeof data.buffered_ahead_s === "number") {
        $("cinemaAheadStat").textContent = `Đệm đọc trước: +${data.buffered_ahead_s.toFixed(1)}s`;
      }
    } catch (_) {}
  }

  function applyLoadedMedia(media) {
    currentSession = media;
    scheduledSegments.clear();
    playedIds.clear();
    flushDubNodes();

    const emptyBox = $("cinemaEmptyState");
    const stageWrap = $("cinemaPlayerWrap");
    const video = $("cinemaVideo");
    if (emptyBox) emptyBox.hidden = true;
    if (stageWrap) stageWrap.hidden = false;

    $("cinemaTitle").textContent = media.title || "Cinema Zero-Delay";
    $("cinemaModePill").textContent = media.has_surround_center
      ? "🔊 5.1 Tách Kênh Center (Giữ 100% Nhạc Vòm)"
      : "🎧 Lọc Mid-Side Vocal Cut (0.0s Delay)";

    ensureCinemaWebAudio(video);
    video.src = media.stream_url;
    video.load();
    video.play().catch(() => {});
  }

  async function openLocalPath(pathStr) {
    $("cinemaStatusMsg").textContent = "⏳ Đang quét luồng âm thanh trước +15s...";
    const resp = await fetch("/api/cinema/open-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: pathStr }),
    });
    const data = await resp.json();
    if (data.ok && data.media) {
      $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
      applyLoadedMedia(data.media);
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không mở được file phim.";
    }
  }

  async function uploadCinemaFile(file) {
    $("cinemaStatusMsg").textContent = `⏳ Đang nạp "${file.name}" & đọc trước +15s...`;
    const form = new FormData();
    form.append("file", file);
    const resp = await fetch("/api/cinema/upload", { method: "POST", body: form });
    const data = await resp.json();
    if (data.ok && data.media) {
      $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
      applyLoadedMedia(data.media);
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không nạp được file video.";
    }
  }

  async function openCinemaUrl(urlStr) {
    if (!urlStr) return;
    $("cinemaStatusMsg").textContent = "⏳ Đang giải mã link video & đọc trước +15s...";
    const resp = await fetch("/api/cinema/open-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: urlStr }),
    });
    const data = await resp.json();
    if (data.ok && data.media) {
      $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
      applyLoadedMedia(data.media);
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không mở được link video.";
    }
  }

  async function attachAppStreamUrl(urlStr) {
    if (!urlStr) return;
    $("cinemaStatusMsg").textContent = "⏳ Đang kết nối đồng bộ sóng âm .m3u8 (±15ms) cho App rời...";
    const resp = await fetch("/api/app-stream/attach", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: urlStr, label: "Phim 4K / App HLS (.m3u8)" }),
    });
    const data = await resp.json();
    if (data.ok) {
      $("cinemaStatusMsg").textContent = "🟢 Đang khóa sóng âm ±15ms với App xem phim rời (hãy bật Bắt đầu lồng tiếng để nghe)!";
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không gắn được luồng .m3u8.";
    }
  }

  function initCinemaUI() {
    const dropZone = $("cinemaDropZone");
    const fileInput = $("cinemaFileInput");
    const btnPickFile = $("btnCinemaPickFile");
    const btnOpenUrl = $("btnCinemaOpenUrl");
    const btnSyncApp = $("btnCinemaSyncApp");
    const btnClose = $("btnCinemaClose");
    const urlInput = $("cinemaUrlInput");
    const video = $("cinemaVideo");

    if (!dropZone || !video) return;

    btnPickFile?.addEventListener("click", () => {
      if (isNative()) {
        window.webkit.messageHandlers.vibedub.postMessage({ cmd: "pick_cinema_file" });
      } else {
        fileInput?.click();
      }
    });

    fileInput?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) uploadCinemaFile(f);
      e.target.value = "";
    });

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      const f = e.dataTransfer?.files?.[0];
      if (f) uploadCinemaFile(f);
    });

    btnOpenUrl?.addEventListener("click", () => openCinemaUrl(urlInput.value.trim()));
    urlInput?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") openCinemaUrl(urlInput.value.trim());
    });

    btnSyncApp?.addEventListener("click", () => attachAppStreamUrl(urlInput.value.trim()));

    btnClose?.addEventListener("click", async () => {
      video.pause();
      video.removeAttribute("src");
      video.load();
      currentSession = null;
      scheduledSegments.clear();
      playedIds.clear();
      flushDubNodes();
      $("cinemaPlayerWrap").hidden = true;
      $("cinemaEmptyState").hidden = false;
      $("cinemaStatusMsg").textContent = "";
      await fetch("/api/cinema/stop", { method: "POST" });
    });

    video.addEventListener("play", () => {
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
      syncServerClock(false);
      pumpCinemaSchedule();
    });
    video.addEventListener("pause", () => {
      flushDubNodes();
      syncServerClock(false);
    });
    video.addEventListener("seeking", () => {
      scheduledSegments.clear();
      playedIds.clear();
      flushDubNodes();
      syncServerClock(true);
    });
    video.addEventListener("timeupdate", () => pumpCinemaSchedule());

    setInterval(() => {
      if (currentSession && !video.paused) {
        syncServerClock(false);
      }
    }, 1200);
  }

  // Expose hooks to `web/app.js` WebSocket & native file picker bridge
  window.__vibedubCinema = {
    onScheduledDub: ingestScheduledDub,
    onFlush: (msg) => {
      if (msg.source_id === "cinema_player") {
        scheduledSegments.clear();
        playedIds.clear();
        flushDubNodes();
      }
    },
    openLocalPath,
    setDubVolume: (v) => {
      if (dubGain) dubGain.gain.value = Number(v || 1.0);
    },
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initCinemaUI, { once: true });
  } else {
    initCinemaUI();
  }
})();
