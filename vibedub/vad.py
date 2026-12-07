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
    start_sample: int = 0
    end_sample: int = 0
    speech_onset_sample: int = 0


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
    - Tighter hysteresis (0.82x) + relative speech-peak energy drop detector
      so background music/OST never holds VAD open after an actor finishes speaking.
    - Progressive clause-safe pause tightening:
        < 2.2s : full min_silence_ms (~300ms) to protect SOV / mid-clause pauses
        2.2-3.4s: ~192ms (6 frames) to flush on comma pauses
        >= 3.4s : ~128ms (4 frames) to flush cleanly on natural breath pauses before max_utterance_s
    - Word-safe 4-frame smoothed (VAD prob + RMS) boundary finder on forced splits so words like
      'without', 'exposed', or 'experienced' are NEVER sliced mid-consonant!
    """

    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 512      # 32ms at 16kHz
    CONTEXT_SAMPLES = 64

    def __init__(
        self,
        threshold: float = 0.48,
        min_silence_ms: int = 300,
        min_utterance_s: float = 0.42,
        max_utterance_s: float = 4.9,
        pre_roll_frames: int = 5,  # 160ms pre-roll protects soft initial consonants
        vod_mode: bool = False,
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

        self.vod_mode = bool(vod_mode)
        self.threshold = threshold
        self.min_silence_ms = min_silence_ms
        self.min_utterance_s = min_utterance_s
        self.max_utterance_s = max_utterance_s
        self.pre_roll_frames = pre_roll_frames

        self._residual = np.zeros(0, dtype=np.float32)
        self._pre_roll: deque[tuple[np.ndarray, float, float, int]] = deque(maxlen=pre_roll_frames)
        self._speech_frames: list[np.ndarray] = []
        self._frame_rms: list[float] = []
        self._frame_probs: list[float] = []
        self._frame_starts: list[int] = []
        self._speech_onset_sample: int = 0
        self._samples_cursor: int = 0
        self._in_speech = False
        self._silence_frames = 0
        self._peak_speech_rms = 0.02
        self._last_prob = 0.0
        self._speech_started_in_last_feed = False

    @classmethod
    def for_vod(
        cls,
        threshold: float = 0.46,
        min_silence_ms: int = 480,
        min_utterance_s: float = 0.45,
        max_utterance_s: float = 14.0,
    ) -> "StreamingVADSegmenter":
        """Dedicated VOD Silero VAD profile (`F09`): full 480ms sentence pause tolerance, up to 14s utterances."""
        return cls(
            threshold=threshold,
            min_silence_ms=min_silence_ms,
            min_utterance_s=min_utterance_s,
            max_utterance_s=max_utterance_s,
            pre_roll_frames=6,
            vod_mode=True,
        )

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

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def speech_started_in_last_feed(self) -> bool:
        return self._speech_started_in_last_feed

    def reset(self) -> None:
        self._reset_onnx_state()
        self._residual = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        self._speech_frames.clear()
        self._frame_rms.clear()
        self._frame_probs.clear()
        self._frame_starts.clear()
        self._speech_onset_sample = 0
        self._samples_cursor = 0
        self._in_speech = False
        self._silence_frames = 0
        self._peak_speech_rms = 0.02
        self._last_prob = 0.0
        self._speech_started_in_last_feed = False

    def _find_word_safe_split_index(self, min_frames: int) -> tuple[int, float]:
        n = len(self._speech_frames)
        # Search [~1.05s .. end-0.90s] so neither half becomes a <0.8s 1-2 word orphan ("To say.", "It has even begun.")
        lo = max(min_frames, 33)
        hi = n - 28
        if lo >= hi:
            lo = max(min_frames, min(24, n // 3))
            hi = max(lo + 1, n - max(min_frames, 16))
        if lo >= hi:
            mid = max(min_frames, n // 2)
            return mid, 1.0

        probs = np.asarray(self._frame_probs[lo:hi], dtype=np.float32)
        rms = np.asarray(self._frame_rms[lo:hi], dtype=np.float32)
        norm_rms = np.clip(rms / max(self._peak_speech_rms, 0.015), 0.0, 1.0)
        activity = 0.72 * probs + 0.28 * norm_rms

        # 3-frame max dilation + 5-frame smooth prevents 32-64ms intra-word unvoiced consonants
        # (/st/ in "ghost", /k/ in "psychology", /v/ in "Thriving") from looking like breath pauses!
        if len(activity) >= 5:
            dilated = np.maximum.reduce([activity[:-2], activity[1:-1], activity[2:]])
            dilated = np.pad(dilated, (1, 1), mode="edge")
            kernel = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float32)
            smooth_act = 0.65 * np.convolve(activity, kernel, mode="same") + 0.35 * dilated
        elif len(activity) >= 3:
            kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
            smooth_act = np.convolve(activity, kernel, mode="same")
        else:
            smooth_act = activity

        rel_pos = np.linspace(0.0, 1.0, len(smooth_act), dtype=np.float32)
        center_bias = 0.03 * np.abs(rel_pos - 0.55)
        best_rel = int(np.argmin(smooth_act + center_bias))
        return lo + best_rel, float(smooth_act[best_rel])

    def feed(self, pcm_f32: np.ndarray) -> list[UtteranceChunk]:
        if pcm_f32.size == 0:
            return []
        if pcm_f32.ndim > 1:
            pcm_f32 = np.mean(pcm_f32, axis=-1)
        data = np.concatenate([self._residual, pcm_f32.astype(np.float32, copy=False)])
        n_frames = len(data) // self.FRAME_SAMPLES
        self._residual = data[n_frames * self.FRAME_SAMPLES :]

        utterances: list[UtteranceChunk] = []
        self._speech_started_in_last_feed = False
        base_silence_limit = max(int(round(self.min_silence_ms / 32.0)), 5)
        max_frames = max(int(round(self.max_utterance_s / 0.032)), 30)
        hard_max_frames = max_frames + 50  # +1.60s grace window avoids mid-word cuts when a clause pause is imminent
        min_frames = max(int(round(self.min_utterance_s / 0.032)), 7)

        for i in range(n_frames):
            frame_start = self._samples_cursor
            self._samples_cursor += self.FRAME_SAMPLES
            frame = data[i * self.FRAME_SAMPLES : (i + 1) * self.FRAME_SAMPLES]
            rms = float(np.sqrt(np.mean(frame * frame)) + 1e-9)

            if rms < 1.5e-4:
                prob = 0.0
            else:
                prob = self._infer_frame(frame)
            self._last_prob = prob

            # BGM-safe speech detection:
            # If RMS drops >10 dB (<0.28x) below the current utterance's voice peak, require full threshold
            # so quiet background music/vocals never keep `_in_speech` stuck open!
            energy_dropped = self._in_speech and (rms < self._peak_speech_rms * 0.28)
            hold_thresh = self.threshold if energy_dropped else (self.threshold * 0.82)
            is_speech = (prob >= self.threshold) if not self._in_speech else (prob >= hold_thresh)

            if not self._in_speech:
                self._pre_roll.append((frame, rms, prob, frame_start))
                if is_speech and rms >= 0.004:
                    self._in_speech = True
                    self._speech_started_in_last_feed = True
                    self._silence_frames = 0
                    self._peak_speech_rms = max(rms, 0.015)
                    self._speech_frames = [t[0] for t in self._pre_roll]
                    self._frame_rms = [t[1] for t in self._pre_roll]
                    self._frame_probs = [t[2] for t in self._pre_roll]
                    self._frame_starts = [t[3] for t in self._pre_roll]
                    self._speech_onset_sample = frame_start
                    self._pre_roll.clear()
            else:
                self._speech_frames.append(frame)
                self._frame_rms.append(rms)
                self._frame_probs.append(prob)
                self._frame_starts.append(frame_start)

                if is_speech:
                    self._silence_frames = 0
                    if rms > self._peak_speech_rms:
                        self._peak_speech_rms = 0.7 * self._peak_speech_rms + 0.3 * rms
                else:
                    self._silence_frames += 1

                # Progressive pause tightening:
                # - In VOD mode (`F09`): honor full `min_silence_ms` (480ms) up to ~9.5s so natural film
                #   breaths never slice complete sentences in half!
                # - In Live mode: tighten at 2.18s / 3.07s to keep low-latency clauses flowing.
                active_len = len(self._speech_frames) - self._silence_frames
                if self.vod_mode:
                    if len(self._speech_frames) >= max_frames:
                        silence_limit = max(min(base_silence_limit // 2, 7), 4)
                    elif active_len >= 300:  # >= 9.6s continuous monologue -> allow ~288ms clause breath
                        silence_limit = max(min(base_silence_limit - 5, 9), 7)
                    else:
                        silence_limit = base_silence_limit
                else:
                    if len(self._speech_frames) >= max_frames:
                        silence_limit = 3
                    elif active_len >= 96 and rms < self._peak_speech_rms * 0.24:  # >= 3.07s: 96ms quiet breath pause
                        silence_limit = 3
                    elif active_len >= 96:
                        silence_limit = 4
                    elif active_len >= 68:  # >= 2.18s: ~160-192ms comma pause
                        silence_limit = max(min(base_silence_limit - 3, 6), 5)
                    else:
                        silence_limit = base_silence_limit

                if self._silence_frames >= silence_limit:
                    trim = max(self._silence_frames - 2, 0)
                    keep = len(self._speech_frames) - trim
                    if keep >= min_frames:
                        chunk_audio = np.concatenate(self._speech_frames[:keep])
                        st_samp = self._frame_starts[0] if self._frame_starts else 0
                        end_samp = (self._frame_starts[keep - 1] + self.FRAME_SAMPLES) if self._frame_starts else len(chunk_audio)
                        utterances.append(
                            UtteranceChunk(
                                audio=chunk_audio,
                                duration_s=len(chunk_audio) / float(self.SAMPLE_RATE),
                                is_forced_split=False,
                                start_sample=st_samp,
                                end_sample=end_samp,
                                speech_onset_sample=max(self._speech_onset_sample, st_samp),
                            )
                        )
                    self._speech_frames.clear()
                    self._frame_rms.clear()
                    self._frame_probs.clear()
                    self._frame_starts.clear()
                    self._in_speech = False
                    self._silence_frames = 0
                    self._peak_speech_rms = 0.02
                    self._reset_onnx_state()

                elif len(self._speech_frames) >= max_frames:
                    split_idx, valley_act = self._find_word_safe_split_index(min_frames)
                    # Only split at soft max_frames if a genuine clause valley (<0.36) exists;
                    # otherwise let the grace window catch the upcoming breath up to hard_max_frames!
                    if valley_act <= 0.36 or len(self._speech_frames) >= hard_max_frames:
                        chunk_audio = np.concatenate(self._speech_frames[:split_idx])
                        st_samp = self._frame_starts[0] if self._frame_starts else 0
                        end_samp = (self._frame_starts[split_idx - 1] + self.FRAME_SAMPLES) if self._frame_starts else len(chunk_audio)
                        utterances.append(
                            UtteranceChunk(
                                audio=chunk_audio,
                                duration_s=len(chunk_audio) / float(self.SAMPLE_RATE),
                                is_forced_split=True,
                                start_sample=st_samp,
                                end_sample=end_samp,
                                speech_onset_sample=max(self._speech_onset_sample, st_samp),
                            )
                        )
                        # Retain 2 frames (64ms) pre-roll at the quiet valley so initial consonants stay intact
                        rem_start = max(split_idx - 2, 0)
                        next_onset_idx = min(split_idx, len(self._frame_starts) - 1)
                        self._speech_onset_sample = self._frame_starts[next_onset_idx] if self._frame_starts else end_samp
                        self._speech_frames = self._speech_frames[rem_start:]
                        self._frame_rms = self._frame_rms[rem_start:]
                        self._frame_probs = self._frame_probs[rem_start:]
                        self._frame_starts = self._frame_starts[rem_start:]
                        self._silence_frames = 0
                        self._peak_speech_rms = max(
                            float(np.max(self._frame_rms)) if self._frame_rms else 0.02,
                            0.015,
                        )

        return utterances

    def extract_carry_tail(self) -> tuple[np.ndarray, int]:
        """
        Extract unfinished in-speech audio tail + its start sample WITHOUT forcing a mid-sentence split!
        Used by contiguous VOD chunk scanners (`F09`) so speech spanning a chunk boundary joins cleanly.
        """
        if not self._in_speech or not self._speech_frames:
            return np.zeros(0, dtype=np.float32), self._samples_cursor
        start_samp = self._frame_starts[0] if self._frame_starts else 0
        parts = list(self._speech_frames)
        if self._residual.size > 0:
            parts.append(self._residual)
        carry = np.concatenate(parts).astype(np.float32, copy=False)
        self.reset()
        return carry, start_samp

    def flush(self) -> UtteranceChunk | None:
        min_frames = max(int(round(self.min_utterance_s / 0.032)), 7)
        if self._in_speech and len(self._speech_frames) >= min_frames:
            chunk_audio = np.concatenate(self._speech_frames)
            st_samp = self._frame_starts[0] if self._frame_starts else 0
            end_samp = (self._frame_starts[-1] + self.FRAME_SAMPLES) if self._frame_starts else len(chunk_audio)
            onset_samp = max(self._speech_onset_sample, st_samp)
            self._speech_frames.clear()
            self._frame_rms.clear()
            self._frame_probs.clear()
            self._frame_starts.clear()
            self._in_speech = False
            self._silence_frames = 0
            return UtteranceChunk(
                audio=chunk_audio,
                duration_s=len(chunk_audio) / float(self.SAMPLE_RATE),
                is_forced_split=False,
                start_sample=st_samp,
                end_sample=end_samp,
                speech_onset_sample=onset_samp,
            )
        self._speech_frames.clear()
        self._frame_rms.clear()
        self._frame_probs.clear()
        self._frame_starts.clear()
        self._in_speech = False
        return None
