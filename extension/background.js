// extension/background.js — VibeDub v5.0 Manifest V3 Service Worker Bridge (Binary FLAC WS Support)
// Privileged chrome-extension:// origin connects to ws://127.0.0.1:18765/ws/web-lookahead
// immune to page CSP and HTTPS Mixed-Content blocks. State persisted in chrome.storage.

const WS_URL = "ws://127.0.0.1:18765/ws/web-lookahead";
const HEALTH_URL = "http://127.0.0.1:18765/api/health";
const ALARM_NAME = "vibedub-keepalive";

function uint8ToBase64(u8) {
  let binary = "";
  const step = 0x8000;
  for (let i = 0; i < u8.length; i += step) {
    binary += String.fromCharCode.apply(null, u8.subarray(i, i + step));
  }
  return btoa(binary);
}

function unpackBinaryWsFrame(arrayBuf) {
  const view = new DataView(arrayBuf);
  if (view.byteLength < 4) return null;
  const hdrLen = view.getUint32(0, false);
  if (hdrLen <= 0 || 4 + hdrLen > view.byteLength) return null;
  const hdrBytes = new Uint8Array(arrayBuf, 4, hdrLen);
  const meta = JSON.parse(new TextDecoder("utf-8").decode(hdrBytes));
  const audioBytes = new Uint8Array(arrayBuf, 4 + hdrLen);
  if (audioBytes.byteLength > 0) {
    meta.audio_b64 = uint8ToBase64(audioBytes);
  }
  return meta;
}

// Active port bridges exist only while content script ports are open (auto-reconnected by content script if SW wakes)
const activeBridges = new Map();

async function getSettings() {
  const defaults = {
    enabled: true,
    sourceLang: "auto",
    vocalCut: true,
    showWebSub: true,
    subMode: "bilingual",
    dubVolume: 1.0,
  };
  const stored = await chrome.storage.local.get(defaults);
  return { ...defaults, ...stored };
}

async function updateBadge(enabled, connected) {
  try {
    if (!enabled) {
      await chrome.action.setBadgeText({ text: "OFF" });
      await chrome.action.setBadgeBackgroundColor({ color: "#475467" });
      return;
    }
    await chrome.action.setBadgeText({ text: connected ? "0.0s" : "..." });
    await chrome.action.setBadgeBackgroundColor({
      color: connected ? "#10B981" : "#F59E0B",
    });
  } catch (_) {
    // Ignore transient badge errors during browser startup
  }
}

chrome.runtime.onInstalled.addListener(async () => {
  const settings = await getSettings();
  await chrome.storage.local.set(settings);
  await chrome.alarms.create(ALARM_NAME, { periodInMinutes: 0.5 });
  await updateBadge(settings.enabled, false);
});

chrome.alarms.onAlarm.addListener(async (alarm) => {
  if (alarm.name !== ALARM_NAME) return;
  const settings = await getSettings();
  if (!settings.enabled) {
    await updateBadge(false, false);
    return;
  }
  try {
    const resp = await fetch(HEALTH_URL, { cache: "no-store" });
    const ok = resp.ok;
    await chrome.storage.session.set({ backendOnline: ok });
    await updateBadge(true, ok);
  } catch (_) {
    await chrome.storage.session.set({ backendOnline: false });
    await updateBadge(true, false);
  }
});

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "vibedub-sync") return;
  const tabId = port.sender?.tab?.id ?? Math.floor(Math.random() * 1000000);
  const frameId = port.sender?.frameId ?? 0;
  const sourceId = `web_tab_${tabId}_f${frameId}`;
  const tabTitle = port.sender?.tab?.title || "Web Video";

  let ws = null;
  let closed = false;
  let outboundQueue = [];

  const ensureSocket = async () => {
    const settings = await getSettings();
    if (!settings.enabled || closed) return;
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    try {
      ws = new WebSocket(WS_URL);
      ws.binaryType = "arraybuffer";
    } catch (err) {
      return;
    }

    ws.onopen = async () => {
      await chrome.storage.session.set({ backendOnline: true, activeSourceId: sourceId });
      await updateBadge(true, true);
      while (outboundQueue.length > 0 && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(outboundQueue.shift());
      }
    };

    ws.onmessage = (evt) => {
      if (closed) return;
      try {
        if (evt.data instanceof ArrayBuffer) {
          const payload = unpackBinaryWsFrame(evt.data);
          if (payload) {
            port.postMessage({ type: "backend_event", payload });
          }
          return;
        }
        const payload = JSON.parse(evt.data);
        port.postMessage({ type: "backend_event", payload });
      } catch (_) {}
    };

    ws.onclose = async () => {
      ws = null;
      if (!closed) {
        try {
          port.postMessage({ type: "backend_disconnected" });
        } catch (_) {}
      }
    };

    ws.onerror = () => {};
  };

  activeBridges.set(sourceId, { port, closeSocket: () => ws && ws.close() });

  port.onMessage.addListener(async (msg) => {
    const settings = await getSettings();
    if (msg?.type === "get_settings") {
      port.postMessage({ type: "settings", settings, sourceId });
      return;
    }
    if (msg?.type === "content_set_settings" && msg.patch) {
      const next = { ...settings, ...msg.patch };
      if (typeof msg.patch.subMode === "string") {
        next.showWebSub = msg.patch.subMode !== "off";
      } else if (typeof msg.patch.showWebSub === "boolean") {
        next.subMode = msg.patch.showWebSub ? (next.subMode === "off" ? "bilingual" : next.subMode) : "off";
      }
      await chrome.storage.local.set(next);
      const { backendOnline = false } = await chrome.storage.session.get("backendOnline");
      await updateBadge(next.enabled, !!backendOnline);
      for (const { port: p, closeSocket } of activeBridges.values()) {
        try {
          p.postMessage({ type: "settings", settings: next });
          if (!next.enabled) closeSocket();
        } catch (_) {}
      }
      return;
    }
    if (!settings.enabled) return;

    await ensureSocket();
    const enriched = {
      ...msg,
      source_id: sourceId,
      label: `Web: ${(msg.pageTitle || tabTitle).slice(0, 34)}`,
      source_lang: msg.source_lang && msg.source_lang !== "auto" ? msg.source_lang : settings.sourceLang,
    };
    const serialized = JSON.stringify(enriched);
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(serialized);
    } else {
      if (outboundQueue.length >= 16) outboundQueue.shift();
      outboundQueue.push(serialized);
    }
  });

  port.onDisconnect.addListener(() => {
    closed = true;
    activeBridges.delete(sourceId);
    if (ws) {
      try {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "stop", source_id: sourceId }));
        }
        ws.close();
      } catch (_) {}
      ws = null;
    }
  });
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    if (message?.type === "popup_get_state") {
      const settings = await getSettings();
      let health = null;
      try {
        const r = await fetch(HEALTH_URL, { cache: "no-store" });
        if (r.ok) health = await r.json();
      } catch (_) {}
      await updateBadge(settings.enabled, !!health);
      sendResponse({ ok: true, settings, health });
      return;
    }

    if (message?.type === "popup_set_settings") {
      const cur = await getSettings();
      const patch = { ...(message.patch || {}) };
      if (typeof patch.showWebSub === "boolean" && !patch.subMode) {
        patch.subMode = patch.showWebSub ? (cur.subMode === "off" ? "bilingual" : cur.subMode) : "off";
      }
      const next = { ...cur, ...patch };
      await chrome.storage.local.set(next);
      const { backendOnline = false } = await chrome.storage.session.get("backendOnline");
      await updateBadge(next.enabled, !!backendOnline);

      if (message.patch?.sourceLang) {
        try {
          await fetch("http://127.0.0.1:18765/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_lang: next.sourceLang }),
          });
        } catch (_) {}
      }

      for (const { port, closeSocket } of activeBridges.values()) {
        try {
          port.postMessage({ type: "settings", settings: next });
          if (!next.enabled) closeSocket();
        } catch (_) {}
      }
      sendResponse({ ok: true, settings: next });
      return;
    }

    sendResponse({ ok: false });
  })();
  return true;
});
