from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort


@dataclass
class UtteranceChunk:
    audio: np.ndarray        # 16kHz float32 mono
    duration_s: float
    is_forced_split: bool = False


def _find_silero_onnx_path() -> str:
    import importlib.util

    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("silero_vad package not found")
    pkg_dir = list(spec.submodule_search_locations)[0]
    onnx_path = os.path.join(pkg_dir, "data", "silero_vad.onnx")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"Missing Silero ONNX model at {onnx_path}")
    return onnx_path


class StreamingVADSegmenter:
    """
    v3 BGM-Resilient Clause-Safe Speech Segmenter (Silero VAD v5 ONNX):
    - Tighter hysteresis (0.82x instead of 0.65x) + relative speech-peak energy drop detector
      so background music/OST never holds VAD open for 4+ seconds after an actor finishes speaking!
    - Clause-safe 300ms pause default prevents chopping Japanese/Chinese SOV sentences mid-clause,
      while tightening to 192ms once speech exceeds 2.3s so long lines flush promptly.
    """

    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 512      # 32ms at 16kHz
    CONTEXT_SAMPLES = 64

    def __init__(
        self,
        threshold: float = 0.48,
        min_silence_ms: int = 300,
        min_utterance_s: float = 0.42,
        max_utterance_s: float = 3.8,
        pre_roll_frames: int = 4,  # 128ms pre-roll
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._sess = ort.InferenceSession(
            _find_silero_onnx_path(),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._sr_arr = np.array(self.SAMPLE_RATE, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)

        self.threshold = threshold
        self.min_silence_ms = min_silence_ms
        self.min_utterance_s = min_utterance_s
        self.max_utterance_s = max_utterance_s
        self.pre_roll_frames = pre_roll_frames

        self._residual = np.zeros(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
        self._speech_frames: list[np.ndarray] = []
        self._frame_rms: list[float] = []
        self._in_speech = False
        self._silence_frames = 0
        self._peak_speech_rms = 0.02
        self._last_prob = 0.0

    def _reset_onnx_state(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)

    def _infer_frame(self, frame_512: np.ndarray) -> float:
        x = np.concatenate([self._context, frame_512.reshape(1, self.FRAME_SAMPLES)], axis=1)
        out, self._state = self._sess.run(
            None, {"input": x, "state": self._state, "sr": self._sr_arr}
        )
        self._context = x[:, -self.CONTEXT_SAMPLES :]
        return float(out[0][0])

    def update_params(
        self,
        threshold: float | None = None,
        min_silence_ms: int | None = None,
        min_utterance_s: float | None = None,
        max_utterance_s: float | None = None,
    ) -> None:
        if threshold is not None:
            self.threshold = float(threshold)
        if min_silence_ms is not None:
            self.min_silence_ms = int(min_silence_ms)
        if min_utterance_s is not None:
            self.min_utterance_s = float(min_utterance_s)
        if max_utterance_s is not None:
            self.max_utterance_s = float(max_utterance_s)

    @property
    def last_speech_prob(self) -> float:
        return self._last_prob

    def reset(self) -> None:
        self._reset_onnx_state()
        self._residual = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        self._speech_frames.clear()
        self._frame_rms.clear()
        self._in_speech = False
        self._silence_frames = 0
        self._peak_speech_rms = 0.02
        self._last_prob = 0.0

    def feed(self, pcm_f32: np.ndarray) -> list[UtteranceChunk]:
        if pcm_f32.size == 0:
            return []
        if pcm_f32.ndim > 1:
            pcm_f32 = np.mean(pcm_f32, axis=-1)
        data = np.concatenate([self._residual, pcm_f32.astype(np.float32, copy=False)])
        n_frames = len(data) // self.FRAME_SAMPLES
        self._residual = data[n_frames * self.FRAME_SAMPLES :]

        utterances: list[UtteranceChunk] = []
        base_silence_limit = max(int(round(self.min_silence_ms / 32.0)), 5)
        max_frames = max(int(round(self.max_utterance_s / 0.032)), 30)
        min_frames = max(int(round(self.min_utterance_s / 0.032)), 7)

        for i in range(n_frames):
            frame = data[i * self.FRAME_SAMPLES : (i + 1) * self.FRAME_SAMPLES]
            rms = float(np.sqrt(np.mean(frame * frame)) + 1e-9)

            if rms < 1.5e-4:
                prob = 0.0
            else:
                prob = self._infer_frame(frame)
            self._last_prob = prob

            # BGM-safe speech detection:
            # If RMS drops >10 dB (<0.30x) below the current utterance's voice peak, require full threshold
            # so quiet background music/vocals never keep `_in_speech` stuck open!
            energy_dropped = self._in_speech and (rms < self._peak_speech_rms * 0.28)
            hold_thresh = self.threshold if energy_dropped else (self.threshold * 0.82)
            is_speech = (prob >= self.threshold) if not self._in_speech else (prob >= hold_thresh)

            if not self._in_speech:
                self._pre_roll.append(frame)
                if is_speech and rms >= 0.004:
                    self._in_speech = True
                    self._silence_frames = 0
                    self._peak_speech_rms = max(rms, 0.015)
                    self._speech_frames = list(self._pre_roll)
                    self._frame_rms = [
                        float(np.sqrt(np.mean(f * f)) + 1e-9) for f in self._speech_frames
                    ]
                    self._pre_roll.clear()
            else:
                self._speech_frames.append(frame)
                self._frame_rms.append(rms)

                if is_speech:
                    self._silence_frames = 0
                    if rms > self._peak_speech_rms:
                        self._peak_speech_rms = 0.7 * self._peak_speech_rms + 0.3 * rms
                else:
                    self._silence_frames += 1

                # Once active speech exceeds 2.3s (~72 frames), tighten pause threshold to ~192ms (6 frames)
                active_len = len(self._speech_frames) - self._silence_frames
                silence_limit = (
                    max(min(base_silence_limit - 3, 6), 5)
                    if active_len >= 72
                    else base_silence_limit
                )

                if self._silence_frames >= silence_limit:
                    trim = max(self._silence_frames - 2, 0)
                    keep = len(self._speech_frames) - trim
                    if keep >= min_frames:
                        chunk_audio = np.concatenate(self._speech_frames[:keep])
                        utterances.append(
                            UtteranceChunk(
                                audio=chunk_audio,
                                duration_s=len(chunk_audio) / float(self.SAMPLE_RATE),
                                is_forced_split=False,
                            )
                        )
                    self._speech_frames.clear()
                    self._frame_rms.clear()
                    self._in_speech = False
                    self._silence_frames = 0
                    self._peak_speech_rms = 0.02
                    self._reset_onnx_state()

                elif len(self._speech_frames) >= max_frames:
                    search_window = min(30, max(len(self._speech_frames) // 3, 8))
                    tail_rms = self._frame_rms[-search_window:]
                    split_offset = int(np.argmin(tail_rms))
                    split_idx = len(self._speech_frames) - search_window + split_offset
                    if split_idx < min_frames:
                        split_idx = len(self._speech_frames)

                    chunk_audio = np.concatenate(self._speech_frames[:split_idx])
                    utterances.append(
                        UtteranceChunk(
                            audio=chunk_audio,
                            duration_s=len(chunk_audio) / float(self.SAMPLE_RATE),
                            is_forced_split=True,
                        )
                    )
                    self._speech_frames = self._speech_frames[split_idx:]
                    self._frame_rms = self._frame_rms[split_idx:]
                    self._silence_frames = 0
                    self._peak_speech_rms = max(float(np.max(self._frame_rms)) if self._frame_rms else 0.02, 0.015)

        return utterances

    def flush(self) -> UtteranceChunk | None:
        min_frames = max(int(round(self.min_utterance_s / 0.032)), 7)
        if self._in_speech and len(self._speech_frames) >= min_frames:
            chunk_audio = np.concatenate(self._speech_frames)
            self._speech_frames.clear()
            self._frame_rms.clear()
            self._in_speech = False
            self._silence_frames = 0
            return UtteranceChunk(
                audio=chunk_audio,
                duration_s=len(chunk_audio) / float(self.SAMPLE_RATE),
                is_forced_split=False,
            )
        self._speech_frames.clear()
        self._frame_rms.clear()
        self._in_speech = False
        return None
