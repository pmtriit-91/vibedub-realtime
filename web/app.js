(() => {
  const $ = (id) => document.getElementById(id);

  const PRONOUN_OPTIONS = [
    { val: "", label: "Xưng hô: Tự động" },
    { val: "anh|em", label: "Anh → Em" },
    { val: "em|anh", label: "Em → Anh" },
    { val: "chị|em", label: "Chị → Em" },
    { val: "em|chị", label: "Em → Chị" },
    { val: "mình|cậu", label: "Mình → Cậu" },
    { val: "tao|mày", label: "Tao → Mày" },
    { val: "con|bố", label: "Con → Bố" },
    { val: "bố|con", label: "Bố → Con" },
    { val: "con|mẹ", label: "Con → Mẹ" },
    { val: "mẹ|con", label: "Mẹ → Con" },
    { val: "ta|ngươi", label: "Ta → Ngươi" },
    { val: "tôi|bạn", label: "Tôi → Bạn" },
  ];

  let state = {
    ready: false,
    active: false,
    nativeConnected: false,
    config: {},
    voices: [],
    apps: [],
    cast: [],
    relationships: [],
  };

  let wsUI = null;
  let browserAudioQueue = [];
  let browserPlaying = false;
  let currentBrowserAudio = null;
  let castRenderPending = false;

  const isNativeApp = () => !!(window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.vibedub);

  function postNative(cmd, payload = {}) {
    if (isNativeApp()) {
      window.webkit.messageHandlers.vibedub.postMessage({ cmd, ...payload });
    }
  }

  window.__vibedubNativeEvent = function (evt) {
    if (!evt || !evt.type) return;
    if (evt.type === "apps") {
      state.apps = evt.apps || [];
      renderSourceOptions();
    } else if (evt.type === "capture_state") {
      state.active = !!evt.active;
      renderStartButton();
      if (evt.message) $("statusMessage").textContent = evt.message;
    } else if (evt.type === "permission_error") {
      $("statusMessage").textContent = evt.message || "Cần cấp quyền ghi âm thanh hệ thống trong Cài đặt macOS.";
      $("nativeHint").textContent = "Mở Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Ghi âm thanh hệ thống → Bật VibeDub.";
      $("nativeHint").className = "hint warn";
      state.active = false;
      renderStartButton();
    } else if (evt.type === "hud_state") {
      state.config.show_hud = !!evt.visible;
      renderHudButton();
    } else if (evt.type === "cinema_file_picked" && evt.path) {
      window.__vibedubCinema?.openLocalPath(evt.path);
    }
  };

  function renderRouterBadge(badgeText) {
    const el = $("routerModeBadge");
    if (!el || !badgeText) return;
    el.textContent = badgeText;
    el.classList.toggle("zero-delay", badgeText.includes("0.0s"));
    el.classList.toggle("live-stream", badgeText.includes("Live"));
  }

  async function api(path, method = "GET", body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(path, opts);
    return res.json();
  }

  async function patchConfig(patch) {
    state.config = { ...state.config, ...patch };
    try {
      const resp = await api("/api/config", "POST", patch);
      if (resp && resp.config) {
        syncUIWithConfig(resp.config);
      }
      if (resp && resp.voices) {
        renderVoiceOptions(resp.voices);
      }
    } catch (e) {
      console.error("patchConfig error", e);
    }
    postNative("config", { config: state.config });
  }

  function renderSourceOptions() {
    const sel = $("selectSource");
    const currentVal = sel.value || "system";
    sel.innerHTML = "";

    const sysOpt = document.createElement("option");
    sysOpt.value = "system";
    sysOpt.textContent = "🔊 Tất cả âm thanh máy (Web, Chrome, Safari, VLC, IINA...)";
    sel.appendChild(sysOpt);

    if (state.apps.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "Chọn riêng 1 ứng dụng đang mở";
      for (const app of state.apps) {
        const opt = document.createElement("option");
        opt.value = `pid:${app.pid}`;
        const liveDot = app.isAudioActive ? "🟢 " : "⚪ ";
        opt.textContent = `${liveDot}${app.name}${app.isAudioActive ? " (đang phát)" : ""}`;
        grp.appendChild(opt);
      }
      sel.appendChild(grp);
    }

    if ([...sel.options].some((o) => o.value === currentVal)) {
      sel.value = currentVal;
    }
  }

  function renderVoiceOptions(voices) {
    if (!voices || voices.length === 0) return;
    state.voices = voices;
    const sel = $("selectVoiceMode");
    const old = sel.querySelector("optgroup[data-vieneu]");
    if (old) old.remove();

    const grp = document.createElement("optgroup");
    grp.label = `Khóa cứng 1 trong ${voices.length} giọng VieNeu Local`;
    grp.setAttribute("data-vieneu", "1");
    for (const v of voices) {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = v.label;
      grp.appendChild(opt);
    }
    sel.appendChild(grp);
    if (state.config.voice_mode) {
      sel.value = state.config.voice_mode;
    }
    renderCastPanel();
  }

  function renderCastPanel(force = false) {
    const strip = $("castStrip");
    const countEl = $("castCount");
    const chars = state.cast || [];
    countEl.textContent = `${chars.length} nhân vật`;

    // Never destroy an actively focused rename input OR open <select> dropdown inside the Cast strip!
    const activeEl = document.activeElement;
    if (!force && activeEl && strip.contains(activeEl) && (activeEl.tagName === "INPUT" || activeEl.tagName === "SELECT")) {
      castRenderPending = true;
      return;
    }
    castRenderPending = false;

    strip.innerHTML = "";
    if (chars.length === 0) {
      const empty = document.createElement("div");
      empty.className = "cast-empty";
      empty.textContent = "Khi phim phát lời thoại, từng nhân vật (NV1, NV2, NV3...) sẽ tự động xuất hiện ở đây với giọng Việt ghim cố định.";
      strip.appendChild(empty);
      return;
    }

    for (const ch of chars) {
      const card = document.createElement("div");
      card.className = "cast-card";
      card.style.setProperty("--spk-color", ch.color || "#38bdf8");

      // Top row: color dot + editable name + gender toggle + utterance count
      const top = document.createElement("div");
      top.className = "cast-card-top";

      const dot = document.createElement("span");
      dot.className = "cast-dot";
      dot.style.background = ch.color || "#38bdf8";

      const nameInput = document.createElement("input");
      nameInput.type = "text";
      nameInput.className = "cast-name-input";
      nameInput.value = ch.name || ch.speaker_id;
      nameInput.title = "Bấm để đổi tên nhân vật";
      nameInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          nameInput.blur();
        }
      });
      nameInput.addEventListener("change", () => {
        const nextName = nameInput.value.trim();
        if (nextName) {
          api("/api/cast/update", "POST", { speaker_id: ch.speaker_id, name: nextName });
        }
      });

      const genderBtn = document.createElement("button");
      genderBtn.className = "cast-gender-btn";
      genderBtn.textContent = ch.gender === "male" ? "♂ Nam" : "♀ Nữ";
      genderBtn.title = "Bấm để đổi giới tính nhân vật (tự đổi sang giọng Nam/Nữ phù hợp)";
      genderBtn.addEventListener("click", () => {
        const nextGender = ch.gender === "male" ? "female" : "male";
        api("/api/cast/update", "POST", { speaker_id: ch.speaker_id, gender: nextGender });
      });

      const cnt = document.createElement("span");
      cnt.className = "cast-meta-count";
      cnt.textContent = `${ch.utterance_count || 1} câu`;

      top.append(dot, nameInput, genderBtn, cnt);
      card.appendChild(top);

      // Row 2: Pinned Voice selector + preview button
      const rowVoice = document.createElement("div");
      rowVoice.className = "cast-row";

      const voiceSel = document.createElement("select");
      voiceSel.className = "cast-select";
      voiceSel.title = "Ghim giọng Việt cố định cho nhân vật này";

      const voiceList = state.voices.length > 0
        ? state.voices
        : [{ id: ch.voice_id, label: ch.voice_id }];

      let foundVoice = false;
      for (const v of voiceList) {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.label || v.id;
        if (v.id === ch.voice_id) foundVoice = true;
        voiceSel.appendChild(opt);
      }
      if (ch.voice_id && !foundVoice) {
        const opt = document.createElement("option");
        opt.value = ch.voice_id;
        opt.textContent = ch.voice_id;
        voiceSel.prepend(opt);
      }
      voiceSel.value = ch.voice_id || "";
      voiceSel.addEventListener("change", () => {
        const nextVoice = voiceSel.value;
        voiceSel.blur();
        api("/api/cast/update", "POST", { speaker_id: ch.speaker_id, voice_id: nextVoice });
      });

      const previewBtn = document.createElement("button");
      previewBtn.className = "cast-icon-btn";
      previewBtn.textContent = "♪";
      previewBtn.title = "Nghe thử giọng của nhân vật này";
      previewBtn.addEventListener("click", async () => {
        if (!state.ready) return;
        previewBtn.disabled = true;
        try {
          const sampleText = ch.gender === "male"
            ? "Đừng lo, có anh ở đây rồi, mọi chuyện sẽ ổn thôi."
            : "Cảm ơn anh nhiều lắm, em đã chờ anh suốt từ nãy đến giờ.";
          const resp = await fetch("/api/test-voice", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              text: sampleText,
              emotion: "tender",
              gender: ch.gender,
              voice_id: ch.voice_id,
              voice_mode: "auto_gender",
            }),
          });
          if (resp.ok) {
            const blob = await resp.blob();
            const url = URL.createObjectURL(blob);
            const audio = new Audio(url);
            audio.onended = () => URL.revokeObjectURL(url);
            await audio.play();
          }
        } finally {
          previewBtn.disabled = false;
        }
      });

      rowVoice.append(voiceSel, previewBtn);
      card.appendChild(rowVoice);

      // Row 3: Pronoun pin selector + optional Merge selector (when >=2 characters exist)
      const rowPro = document.createElement("div");
      rowPro.className = "cast-row";

      const proSel = document.createElement("select");
      proSel.className = "cast-select";
      proSel.title = "Khóa xưng hô cố định cho nhân vật này";
      const curProVal = (ch.pronoun_self && ch.pronoun_addr) ? `${ch.pronoun_self}|${ch.pronoun_addr}` : "";
      for (const p of PRONOUN_OPTIONS) {
        const opt = document.createElement("option");
        opt.value = p.val;
        opt.textContent = p.label;
        proSel.appendChild(opt);
      }
      proSel.value = PRONOUN_OPTIONS.some((p) => p.val === curProVal) ? curProVal : "";
      proSel.addEventListener("change", () => {
        const v = proSel.value;
        proSel.blur();
        const [pSelf, pAddr] = v ? v.split("|") : ["", ""];
        api("/api/cast/update", "POST", {
          speaker_id: ch.speaker_id,
          pronoun_self: pSelf || "",
          pronoun_addr: pAddr || "",
        });
      });

      rowPro.appendChild(proSel);

      if (chars.length >= 2) {
        const mergeSel = document.createElement("select");
        mergeSel.className = "cast-icon-btn";
        mergeSel.style.maxWidth = "72px";
        mergeSel.title = "Gộp nhân vật này vào nhân vật khác nếu AI tách nhầm cùng 1 người";
        const ph = document.createElement("option");
        ph.value = "";
        ph.textContent = "Gộp...";
        mergeSel.appendChild(ph);
        for (const other of chars) {
          if (other.speaker_id === ch.speaker_id) continue;
          const opt = document.createElement("option");
          opt.value = other.speaker_id;
          opt.textContent = `→ ${other.name}`;
          mergeSel.appendChild(opt);
        }
        mergeSel.addEventListener("change", () => {
          const targetId = mergeSel.value;
          if (targetId) {
            mergeSel.blur();
            api("/api/cast/merge", "POST", {
              source_id: ch.speaker_id,
              target_id: targetId,
            });
          }
        });
        rowPro.appendChild(mergeSel);
      }

      card.appendChild(rowPro);
      strip.appendChild(card);
    }
  }

  function renderStartButton() {
    const btn = $("btnStartStop");
    const dot = $("dotLive");
    btn.disabled = !state.ready;

    if (!state.ready) {
      btn.classList.remove("running");
      $("btnStartIcon").textContent = "⏳";
      $("btnStartLabel").textContent = "Đang nạp AI...";
      dot.className = "dot-live";
    } else if (state.active) {
      btn.classList.add("running");
      $("btnStartIcon").textContent = "■";
      $("btnStartLabel").textContent = "Dừng lồng tiếng";
      dot.className = "dot-live active";
    } else {
      btn.classList.remove("running");
      $("btnStartIcon").textContent = "▶";
      $("btnStartLabel").textContent = "Bắt đầu lồng tiếng";
      dot.className = "dot-live ready";
    }
  }

  function renderHudButton() {
    const btn = $("btnToggleHud");
    const on = state.config.show_hud !== false;
    btn.textContent = on ? "Phụ đề nổi: BẬT" : "Phụ đề nổi: TẮT";
    btn.classList.toggle("off", !on);
  }

  function syncUIWithConfig(cfg) {
    if (!cfg) return;
    state.config = cfg;

    document.querySelectorAll("#langPills .pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.lang === (cfg.source_lang || "auto"));
    });
    document.querySelectorAll("#latencyPills .pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === (cfg.latency_preset || "balanced"));
    });

    if (cfg.voice_mode) $("selectVoiceMode").value = cfg.voice_mode;
    if (cfg.tts_engine) $("selectTTSEngine").value = cfg.tts_engine;
    if (cfg.whisper_model) $("selectWhisperModel").value = cfg.whisper_model;
    if (cfg.translator_engine) {
      $("selectTranslator").value = cfg.translator_engine;
      $("ollamaModelWrap").style.display = cfg.translator_engine === "ollama" ? "block" : "none";
    }
    if (cfg.pronoun_style) $("selectPronounStyle").value = cfg.pronoun_style;

    $("chkSpeakerTracking").checked = cfg.speaker_tracking !== false;

    const vadMs = cfg.min_silence_ms ?? 300;
    $("rangeVadSilence").value = vadMs;
    $("valVadSilence").textContent = `${vadMs}ms`;

    if ($("rangeMaxSpeakers")) {
      const ms = cfg.max_speakers ?? 6;
      $("rangeMaxSpeakers").value = ms;
      $("valMaxSpeakers").textContent = ms === 1 ? "1 (Khóa cứng)" : `${ms} người`;
    }

    $("rangeEmotion").value = cfg.emotion_intensity ?? 1.0;
    $("valEmotion").textContent = `${Math.round((cfg.emotion_intensity ?? 1.0) * 100)}%`;

    $("rangeDubVol").value = cfg.dub_volume ?? 1.0;
    $("valDubVol").textContent = `${Math.round((cfg.dub_volume ?? 1.0) * 100)}%`;

    $("rangeSpeed").value = cfg.speech_speed_base ?? 1.00;
    $("valSpeed").textContent = `${Number(cfg.speech_speed_base ?? 1.00).toFixed(2)}x`;

    $("chkDucking").checked = cfg.auto_ducking !== false;
    $("rangeDuckLevel").value = cfg.duck_level ?? 0.25;
    $("valDuckPct").textContent = `${Math.round((cfg.duck_level ?? 0.25) * 100)}%`;
    $("duckSliderWrap").style.display = $("chkDucking").checked ? "block" : "none";

    $("chkHudLock").checked = cfg.hud_click_through !== false;
    renderHudButton();
  }

  function renderSubtitleEvent(evt, prependToList = true) {
    const langName = { en: "ANH", zh: "TRUNG", ja: "NHẬT", ru: "NGA", vi: "VIỆT" }[evt.source_lang] || (evt.source_lang || "").toUpperCase();
    const genderIcon = evt.gender === "male" ? "♂" : evt.gender === "female" ? "♀" : "•";

    const spkEl = $("stageSpeaker");
    if (evt.speaker_name) {
      spkEl.style.display = "inline-block";
      spkEl.textContent = evt.speaker_name;
      spkEl.style.background = evt.speaker_color || "#38bdf8";
    } else {
      spkEl.style.display = "none";
    }

    $("stageLang").textContent = `${langName} ${genderIcon}`;
    const emoEl = $("stageEmotion");
    emoEl.textContent = evt.emotion_vi || evt.emotion || "Tự nhiên";
    emoEl.className = `emo-tag ${evt.emotion || "neutral"}`;

    const proEl = $("stagePronoun");
    if (evt.pronoun_pair) {
      proEl.style.display = "inline-block";
      proEl.textContent = evt.pronoun_pair;
    } else {
      proEl.style.display = "none";
    }

    $("stageVoice").textContent = evt.voice_used || "";
    $("stageVi").textContent = evt.vi_text || "";
    $("stageOrig").textContent = evt.source_text || "";
    if (evt.total_ms === 0 || evt.mode_tag) {
      $("statLatency").textContent = `Độ trễ cảm nhận: 0.0s (${evt.mode_tag || "Lookahead"} · Nghe ${evt.asr_ms} · Dịch ${evt.translate_ms} · Giọng ${evt.tts_ms}ms)`;
    } else {
      $("statLatency").textContent = `Tổng ${evt.total_ms}ms (Nghe ${evt.asr_ms} · Dịch ${evt.translate_ms} · Giọng ${evt.tts_ms})`;
    }

    if (prependToList) {
      const list = $("transcriptList");
      const card = document.createElement("div");
      card.className = "line-card";
      if (evt.speaker_color) {
        card.style.borderLeft = `3px solid ${evt.speaker_color}`;
      }

      const top = document.createElement("div");
      top.className = "line-top";

      const badges = document.createElement("div");
      badges.className = "line-badges";

      if (evt.speaker_name) {
        const spkBadge = document.createElement("span");
        spkBadge.className = "spk-tag";
        spkBadge.style.background = evt.speaker_color || "#38bdf8";
        spkBadge.textContent = evt.speaker_name;
        badges.appendChild(spkBadge);
      }

      const langBadge = document.createElement("span");
      langBadge.className = "lang-tag";
      langBadge.textContent = `${langName} ${genderIcon}`;
      badges.appendChild(langBadge);

      const emoBadge = document.createElement("span");
      emoBadge.className = `emo-tag ${evt.emotion || "neutral"}`;
      emoBadge.textContent = evt.emotion_vi || "Tự nhiên";
      badges.appendChild(emoBadge);

      if (evt.pronoun_pair) {
        const proBadge = document.createElement("span");
        proBadge.className = "pronoun-tag";
        proBadge.textContent = evt.pronoun_pair;
        badges.appendChild(proBadge);
      }

      const voiceBadge = document.createElement("span");
      voiceBadge.className = "voice-tag";
      voiceBadge.textContent = evt.voice_used || "";
      badges.appendChild(voiceBadge);

      const metrics = document.createElement("span");
      metrics.className = "line-metrics";
      metrics.textContent = `${evt.total_ms}ms`;

      top.append(badges, metrics);

      const viDiv = document.createElement("div");
      viDiv.className = "line-vi";
      viDiv.textContent = evt.vi_text || "";

      const srcDiv = document.createElement("div");
      srcDiv.className = "line-src";
      srcDiv.textContent = evt.source_text || "";

      card.append(top, viDiv, srcDiv);
      list.prepend(card);
      while (list.children.length > 60) {
        list.removeChild(list.lastChild);
      }
    }

    if (evt.wav_b64 && !state.nativeConnected) {
      while (browserAudioQueue.length >= 3) {
        browserAudioQueue.shift();
      }
      browserAudioQueue.push(evt.wav_b64);
      pumpBrowserAudio();
    }
  }

  function flushBrowserAudio() {
    browserAudioQueue.length = 0;
    if (currentBrowserAudio) {
      try {
        currentBrowserAudio.pause();
        currentBrowserAudio.src = "";
      } catch (_) {}
      currentBrowserAudio = null;
    }
    browserPlaying = false;
  }

  function pumpBrowserAudio() {
    if (browserPlaying || browserAudioQueue.length === 0) return;
    browserPlaying = true;
    const b64 = browserAudioQueue.shift();
    const audio = new Audio(`data:audio/wav;base64,${b64}`);
    audio.volume = Math.min(Math.max(Number(state.config.dub_volume ?? 1.0), 0.05), 1.0);
    currentBrowserAudio = audio;
    audio.onended = () => {
      if (currentBrowserAudio === audio) currentBrowserAudio = null;
      browserPlaying = false;
      pumpBrowserAudio();
    };
    audio.onerror = () => {
      if (currentBrowserAudio === audio) currentBrowserAudio = null;
      browserPlaying = false;
      pumpBrowserAudio();
    };
    audio.play().catch(() => {
      if (currentBrowserAudio === audio) currentBrowserAudio = null;
      browserPlaying = false;
      pumpBrowserAudio();
    });
  }

  function unpackBinaryUIFrame(arrayBuf) {
    const view = new DataView(arrayBuf);
    if (view.byteLength < 4) return null;
    const hdrLen = view.getUint32(0, false);
    if (hdrLen <= 0 || 4 + hdrLen > view.byteLength) return null;
    const hdrBytes = new Uint8Array(arrayBuf, 4, hdrLen);
    const meta = JSON.parse(new TextDecoder("utf-8").decode(hdrBytes));
    meta.audioArrayBuffer = arrayBuf.slice(4 + hdrLen);
    return meta;
  }

  function connectUIWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    wsUI = new WebSocket(`${proto}://${location.host}/ws/ui?binary=1`);
    wsUI.binaryType = "arraybuffer";
    wsUI.onmessage = (e) => {
      let msg = null;
      if (e.data instanceof ArrayBuffer) {
        try {
          msg = unpackBinaryUIFrame(e.data);
        } catch (_) {
          return;
        }
      } else {
        msg = JSON.parse(e.data);
      }
      if (!msg) return;
      if (msg.type === "init") {
        state.ready = !!msg.ready;
        state.active = !!msg.dubbing_active;
        state.nativeConnected = !!msg.native_audio_connected;
        state.cast = msg.cast || [];
        state.relationships = msg.relationships || [];
        $("statusMessage").textContent = msg.stage || (state.ready ? "Sẵn sàng lồng tiếng Zero-Delay v5.0 (48kHz Studio)!" : "Đang nạp AI...");
        if (msg.active_badge) renderRouterBadge(msg.active_badge);
        syncUIWithConfig(msg.config);
        renderVoiceOptions(msg.voices);
        renderCastPanel();
        renderStartButton();
        updateNativeHint();
        if (msg.history && msg.history.length > 0) {
          $("transcriptList").innerHTML = "";
          for (const item of msg.history) {
            renderSubtitleEvent(item, true);
          }
        }
      } else if (msg.type === "loading") {
        state.ready = !!msg.ready;
        $("statusMessage").textContent = msg.message || "";
        if (msg.voices) renderVoiceOptions(msg.voices);
        if (msg.router?.badge) renderRouterBadge(msg.router.badge);
        renderStartButton();
      } else if (msg.type === "router_state") {
        if (msg.badge) renderRouterBadge(msg.badge);
      } else if (msg.type === "scheduled_dub") {
        window.__vibedubCinema?.onScheduledDub(msg);
      } else if (msg.type === "flush_audio") {
        flushBrowserAudio();
        window.__vibedubCinema?.onFlush(msg);
      } else if (msg.type === "config") {
        syncUIWithConfig(msg.config);
        if (msg.voices) renderVoiceOptions(msg.voices);
      } else if (msg.type === "cast") {
        state.cast = msg.characters || [];
        state.relationships = msg.relationships || [];
        renderCastPanel();
      } else if (msg.type === "subtitle") {
        renderSubtitleEvent(msg, true);
      } else if (msg.type === "session") {
        state.active = !!msg.active;
        if (msg.badge) renderRouterBadge(msg.badge);
        renderStartButton();
        $("statusMessage").textContent = state.active
          ? "Đang nghe, tách nhân vật & lồng tiếng realtime..."
          : "Đã dừng. Bấm Bắt đầu bất kỳ lúc nào.";
      } else if (msg.type === "native_audio") {
        state.nativeConnected = !!msg.connected;
        updateNativeHint();
      } else if (msg.type === "meter") {
        $("meterFill").style.width = `${Math.round((msg.rms || 0) * 100)}%`;
        const vad = $("vadPill");
        const speaking = (msg.vad || 0) >= 0.45;
        vad.textContent = speaking ? "ĐANG NÓI" : "IM LẶNG";
        vad.classList.toggle("speaking", speaking);
      } else if (msg.type === "history_cleared") {
        $("transcriptList").innerHTML = "";
      } else if (msg.type === "error") {
        $("statusMessage").textContent = msg.message || "Có lỗi xảy ra.";
      }
    };
    wsUI.onclose = () => {
      setTimeout(connectUIWebSocket, 1500);
    };
  }

  function updateNativeHint() {
    const h = $("nativeHint");
    if (isNativeApp()) {
      h.textContent = state.nativeConnected
        ? "✓ Đã kết nối CoreAudio Process Tap 32ms (lọc echo 100%, không cần driver ảo)."
        : "✓ Chạy trong VibeDub.app native — sẵn sàng bắt âm thanh mọi app.";
      h.className = "hint ok";
    } else {
      h.textContent = "Mở bằng VibeDub.app để tự động bắt âm thanh hệ thống & hiện phụ đề nổi trên fullscreen.";
      h.className = "hint warn";
    }
  }

  async function refreshStatus() {
    try {
      const s = await api("/api/status");
      const vs = s.voicestudio || {};
      const vsHint = $("voicestudioHint");
      if (vs.connected) {
        vsHint.textContent = `✓ Đã phát hiện VoiceStudio đang chạy tại ${vs.url}`;
        vsHint.className = "hint ok";
      } else {
        vsHint.textContent = "Chưa mở VoiceStudio (:3900). Mặc định dùng VieNeu-TTS v3 Realtime có sẵn.";
        vsHint.className = "hint";
      }

      const oSel = $("selectOllamaModel");
      const models = s.ollama_models || [];
      oSel.innerHTML = "";
      if (models.length === 0) {
        const opt = document.createElement("option");
        opt.value = "qwen2.5:1.5b";
        opt.textContent = "(Chưa chạy Ollama)";
        oSel.appendChild(opt);
      } else {
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          oSel.appendChild(opt);
        }
        if (s.config && models.includes(s.config.ollama_model)) {
          oSel.value = s.config.ollama_model;
        }
      }
    } catch (e) {
      console.error(e);
    }
  }

  // Event Bindings
  $("btnStartStop").addEventListener("click", async () => {
    if (!state.ready) return;
    if (state.active) {
      postNative("stop_capture");
      await api("/api/session/stop", "POST");
    } else {
      const srcVal = $("selectSource").value;
      const isApp = srcVal.startsWith("pid:");
      const pid = isApp ? parseInt(srcVal.slice(4), 10) : null;
      await patchConfig({
        capture_mode: isApp ? "app" : "system",
        target_app_pid: pid,
      });
      if (isNativeApp()) {
        postNative("start_capture", {
          mode: isApp ? "app" : "system",
          pid: pid || 0,
          autoDucking: !!state.config.auto_ducking,
          duckLevel: Number(state.config.duck_level ?? 0.25),
          dubVolume: Number(state.config.dub_volume ?? 1.0),
        });
      } else {
        await api("/api/session/start", "POST");
      }
    }
  });

  $("btnRefreshApps").addEventListener("click", () => {
    postNative("list_apps");
    refreshStatus();
  });

  $("btnToggleHud").addEventListener("click", async () => {
    const next = !(state.config.show_hud !== false);
    await patchConfig({ show_hud: next });
    postNative("set_hud", { visible: next, clickThrough: state.config.hud_click_through !== false });
    renderHudButton();
  });

  $("chkHudLock").addEventListener("change", async (e) => {
    const locked = e.target.checked;
    await patchConfig({ hud_click_through: locked });
    postNative("set_hud", { visible: state.config.show_hud !== false, clickThrough: locked });
  });

  $("langPills").addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    patchConfig({ source_lang: btn.dataset.lang });
    document.querySelectorAll("#langPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
  });

  $("latencyPills").addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    patchConfig({ latency_preset: btn.dataset.preset });
    document.querySelectorAll("#latencyPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
  });

  $("selectSource").addEventListener("change", (e) => {
    const val = e.target.value;
    const isApp = val.startsWith("pid:");
    const pid = isApp ? parseInt(val.slice(4), 10) : null;
    patchConfig({ capture_mode: isApp ? "app" : "system", target_app_pid: pid });
    if (state.active && isNativeApp()) {
      postNative("start_capture", {
        mode: isApp ? "app" : "system",
        pid: pid || 0,
        autoDucking: !!state.config.auto_ducking,
        duckLevel: Number(state.config.duck_level ?? 0.25),
        dubVolume: Number(state.config.dub_volume ?? 1.0),
      });
    }
  });

  $("selectVoiceMode").addEventListener("change", (e) => patchConfig({ voice_mode: e.target.value }));
  $("chkSpeakerTracking").addEventListener("change", (e) => patchConfig({ speaker_tracking: e.target.checked }));
  $("selectTTSEngine").addEventListener("change", (e) => {
    const eng = e.target.value;
    const patch = { tts_engine: eng };
    if (eng === "vieneu_turbo_d3") {
      patch.tts_blaze_d3_opt_in = true;
    }
    patchConfig(patch);
  });
  $("selectWhisperModel").addEventListener("change", (e) => patchConfig({ whisper_model: e.target.value }));
  $("selectPronounStyle").addEventListener("change", (e) => patchConfig({ pronoun_style: e.target.value }));
  $("selectOllamaModel").addEventListener("change", (e) => patchConfig({ ollama_model: e.target.value }));

  $("selectTranslator").addEventListener("change", (e) => {
    const v = e.target.value;
    $("ollamaModelWrap").style.display = v === "ollama" ? "block" : "none";
    patchConfig({ translator_engine: v });
  });

  if ($("rangeMaxSpeakers")) {
    $("rangeMaxSpeakers").addEventListener("input", (e) => {
      const v = parseInt(e.target.value, 10);
      $("valMaxSpeakers").textContent = v === 1 ? "1 (Khóa cứng)" : `${v} người`;
    });
    $("rangeMaxSpeakers").addEventListener("change", (e) => {
      patchConfig({ max_speakers: parseInt(e.target.value, 10) });
    });
  }

  $("rangeVadSilence").addEventListener("input", (e) => {
    $("valVadSilence").textContent = `${e.target.value}ms`;
  });
  $("rangeVadSilence").addEventListener("change", (e) => {
    patchConfig({ min_silence_ms: parseInt(e.target.value, 10) });
  });

  $("rangeEmotion").addEventListener("input", (e) => {
    $("valEmotion").textContent = `${Math.round(parseFloat(e.target.value) * 100)}%`;
  });
  $("rangeEmotion").addEventListener("change", (e) => patchConfig({ emotion_intensity: parseFloat(e.target.value) }));

  $("rangeDubVol").addEventListener("input", (e) => {
    $("valDubVol").textContent = `${Math.round(parseFloat(e.target.value) * 100)}%`;
  });
  $("rangeDubVol").addEventListener("change", (e) => {
    const v = parseFloat(e.target.value);
    patchConfig({ dub_volume: v });
    window.__vibedubCinema?.setDubVolume(v);
    postNative("set_audio_mix", { dubVolume: v, autoDucking: !!state.config.auto_ducking, duckLevel: Number(state.config.duck_level ?? 0.25) });
  });

  $("rangeSpeed").addEventListener("input", (e) => {
    $("valSpeed").textContent = `${parseFloat(e.target.value).toFixed(2)}x`;
  });
  $("rangeSpeed").addEventListener("change", (e) => patchConfig({ speech_speed_base: parseFloat(e.target.value) }));

  $("chkDucking").addEventListener("change", (e) => {
    const on = e.target.checked;
    $("duckSliderWrap").style.display = on ? "block" : "none";
    patchConfig({ auto_ducking: on });
    postNative("set_audio_mix", { dubVolume: Number(state.config.dub_volume ?? 1.0), autoDucking: on, duckLevel: Number(state.config.duck_level ?? 0.25) });
  });

  $("rangeDuckLevel").addEventListener("input", (e) => {
    $("valDuckPct").textContent = `${Math.round(parseFloat(e.target.value) * 100)}%`;
  });
  $("rangeDuckLevel").addEventListener("change", (e) => {
    const lvl = parseFloat(e.target.value);
    patchConfig({ duck_level: lvl });
    postNative("set_audio_mix", { dubVolume: Number(state.config.dub_volume ?? 1.0), autoDucking: !!state.config.auto_ducking, duckLevel: lvl });
  });

  $("btnClearHistory").addEventListener("click", () => api("/api/history/clear", "POST"));

  $("btnResetCast").addEventListener("click", async () => {
    await api("/api/cast/reset", "POST");
    await api("/api/history/clear", "POST");
    $("statusMessage").textContent = "Đã làm mới danh sách nhân vật & vai vế cho phim mới.";
  });

  const testSamples = [
    { emotion: "angry", gender: "female", text: "Đừng hòng bước ra khỏi đây! Sau tất cả những gì em đã làm cho anh!" },
    { emotion: "tender", gender: "male", text: "Đừng sợ, có anh ở đây rồi, không ai có thể làm hại em được đâu." },
    { emotion: "whisper", gender: "female", text: "Suỵt... im lặng nào, có ai đó đang ở ngay ngoài cửa đấy..." },
    { emotion: "happy", gender: "male", text: "Tuyệt vời quá! Cuối cùng chúng ta cũng làm được rồi!" },
  ];
  let testIdx = 0;

  $("btnTestVoice").addEventListener("click", async () => {
    if (!state.ready) return;
    const btn = $("btnTestVoice");
    btn.disabled = true;
    btn.textContent = "Đang tạo giọng...";
    const sample = testSamples[testIdx % testSamples.length];
    testIdx++;
    try {
      const resp = await fetch("/api/test-voice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sample),
      });
      if (resp.ok) {
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audio.onended = () => URL.revokeObjectURL(url);
        await audio.play();
      }
    } finally {
      btn.disabled = false;
      btn.textContent = "♪ Nghe thử";
    }
  });

  $("inputClipFile").addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file || !state.ready) return;
    $("statusMessage").textContent = `Đang dịch & lồng tiếng thử file "${file.name}"...`;
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch("/api/dub-clip", { method: "POST", body: form });
      const data = await resp.json();
      if (data.ok && data.result) {
        $("statusMessage").textContent = `Xong! Tổng thời gian xử lý: ${data.result.total_ms}ms (${data.result.speaker_name || "NV1"} · ${data.result.voice_used})`;
      } else {
        $("statusMessage").textContent = data.error || "Không xử lý được file.";
      }
    } catch (err) {
      $("statusMessage").textContent = `Lỗi thử file: ${err}`;
    }
    e.target.value = "";
  });

  // Flush deferred Cast panel re-renders once user finishes interacting with inputs/selects
  $("castStrip").addEventListener("focusout", () => {
    setTimeout(() => {
      if (castRenderPending) {
        renderCastPanel(false);
      }
    }, 30);
  });

  // Accessible Workspace Tablist Controller (selection follows focus + ArrowLeft/ArrowRight)
  const tabButtons = [
    { btn: $("tabBtnMonitor"), panel: $("panelMonitor") },
    { btn: $("tabBtnCinema"), panel: $("panelCinema") },
  ].filter((t) => t.btn && t.panel);

  function activateTab(targetBtn, moveFocus = false) {
    for (const { btn, panel } of tabButtons) {
      const selected = btn === targetBtn;
      btn.setAttribute("aria-selected", selected ? "true" : "false");
      btn.tabIndex = selected ? 0 : -1;
      panel.hidden = !selected;
    }
    if (moveFocus) targetBtn.focus();
  }

  tabButtons.forEach(({ btn }, idx) => {
    btn.tabIndex = idx === 0 ? 0 : -1;
    btn.addEventListener("click", () => activateTab(btn, false));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : tabButtons.length - 1)) % tabButtons.length;
        activateTab(tabButtons[nextIdx].btn, true);
      }
    });
  });

  if (location.hash === "#cinema" && $("tabBtnCinema")) {
    activateTab($("tabBtnCinema"), false);
  }

  // Boot
  connectUIWebSocket();
  refreshStatus();
  setTimeout(() => postNative("list_apps"), 400);
})();
