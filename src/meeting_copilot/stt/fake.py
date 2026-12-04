"""Deterministic engine for tests: no model, no network, instant."""

from __future__ import annotations

import numpy as np

from meeting_copilot.audio import SAMPLE_RATE
from meeting_copilot.stt.base import Segment, STTEngine


class FakeSTT(STTEngine):
    name = "fake"
    supports_prompt = True

    def __init__(self, script: list[str] | None = None, segment_s: float = 5.0):
        # One scripted line per ``segment_s`` seconds of audio, cycling through ``script``.
        self.script = script or ["тестовая фраза"]
        self.segment_s = segment_s
        self.calls: list[dict] = []

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        language: str,
        prompt: str | None = None,
        timestamps: bool = True,
    ) -> list[Segment]:
        self.calls.append(
            {
                "n_samples": len(samples),
                "language": language,
                "prompt": prompt,
                "timestamps": timestamps,
            }
        )
        duration = len(samples) / SAMPLE_RATE
        segments, t, i = [], 0.0, 0
        while t < duration:
            end = min(t + self.segment_s, duration)
            segments.append(Segment(round(t, 3), round(end, 3), self.script[i % len(self.script)]))
            t, i = end, i + 1
        return segments
