from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import time

import httpx
import numpy as np
import soundfile as sf
import websockets

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def make_test_clip_pcm() -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        aiff_path = tf.name
    try:
        subprocess.run(["say", "-v", "Daniel", "-o", aiff_path, "Watch out! Someone is right behind you!"], check=True)
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", aiff_path, "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
            capture_output=True,
            check=True,
        )
        audio, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32")
        return np.concatenate([
            np.zeros(4000, dtype=np.float32),
            np.asarray(audio, dtype=np.float32),
            np.zeros(11000, dtype=np.float32),
        ])
    finally:
        try:
            os.unlink(aiff_path)
        except OSError:
            pass


async def run_server_test():
    port = 8769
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
        async with httpx.AsyncClient(proxy=None, trust_env=False, timeout=15.0) as client:
            # 1. Wait for ready
            t0 = time.time()
            ready = False
            while time.time() - t0 < 60:
                try:
                    r = await client.get(f"http://127.0.0.1:{port}/api/health")
                    if r.status_code == 200 and r.json().get("ready"):
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            assert ready, "Server did not become ready in time"
            print(f"[Server] Ready in {time.time()-t0:.1f}s")

            # 2. Check index HTML & /api/status
            r_html = await client.get(f"http://127.0.0.1:{port}/")
            assert r_html.status_code == 200 and "VibeDub" in r_html.text
            r_st = await client.get(f"http://127.0.0.1:{port}/api/status")
            st = r_st.json()
            assert st["ready"] is True and len(st["voices"]) >= 10
            print(f"[Server] /api/status OK ({len(st['voices'])} VieNeu voices)")

            # 3. Test /api/test-voice endpoint
            r_tv = await client.post(
                f"http://127.0.0.1:{port}/api/test-voice",
                json={"text": "Cẩn thận! Có người ở ngay sau lưng anh kìa!", "emotion": "fearful", "gender": "male"},
            )
            assert r_tv.status_code == 200 and len(r_tv.content) > 10000
            wav_arr, wav_sr = sf.read(io.BytesIO(r_tv.content), dtype="float32")
            assert wav_sr == 48000 and len(wav_arr) > 20000
            print(f"[Server] /api/test-voice OK: {wav_sr}Hz, {len(wav_arr)/wav_sr:.2f}s, voice={r_tv.headers.get('X-Voice-Used')}")

            # 4. Test binary WebSocket /ws/audio streaming (exact protocol used by VibeDub.app Swift CoreAudio Tap!)
            pcm = make_test_clip_pcm()
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/audio", proxy=None) as ws:
                await ws.send(json.dumps({"type": "start"}))
                for start in range(0, len(pcm), 2048):
                    chunk = pcm[start : start + 2048]
                    await ws.send(chunk.tobytes())
                    await asyncio.sleep(0.01)

                meta_raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                wav_raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                meta = json.loads(meta_raw)
                assert meta["type"] == "subtitle"
                assert meta["source_lang"] == "en"
                assert isinstance(wav_raw, (bytes, bytearray)) and len(wav_raw) > 10000
                audio_out, sr_out = sf.read(io.BytesIO(wav_raw), dtype="float32")
                assert sr_out == 48000 and float(np.sqrt(np.mean(audio_out ** 2))) > 0.01
                print(
                    f"[Server] /ws/audio OK: lang={meta['source_lang']} | gender={meta['gender']} | "
                    f"emo={meta['emotion_vi']} | voice={meta['voice_used']} | total={meta['total_ms']}ms\n"
                    f"         SRC: {meta['source_text']}\n"
                    f"         VI : {meta['vi_text']}"
                )
                await ws.send(json.dumps({"type": "stop"}))

        print("\nSERVER HTTP + WEBSOCKET BINARY STREAMING TEST PASSED 100%!")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    asyncio.run(run_server_test())
