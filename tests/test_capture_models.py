"""Real Silero VAD on synthesized speech. Skipped by default; run with: uv run pytest -m models

Needs the pinned model in ``data/models`` (the first live session downloads it) and the
macOS ``say`` command with the voice Milena. The network stays blocked.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from meeting_copilot.audio import load_tracks
from meeting_copilot.bench.tts import synthesize
from meeting_copilot.capture.phrases import PhraseCutter
from meeting_copilot.capture.vad import WINDOW, EnergyVAD, SileroVAD, silero_path

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(shutil.which("say") is None, reason="needs the macOS say command"),
]

MODELS = Path(__file__).parents[1] / "data" / "models"
SR = 16_000
PHRASES = ["Сегодня обсуждаем релиз мобильного приложения.", "Хорошо, тогда начнём с задач."]


@pytest.fixture(scope="module")
def silero() -> SileroVAD:
    if not silero_path(MODELS).exists():
        pytest.skip("Silero VAD is not in data/models yet: one live session downloads it")
    return SileroVAD.load(MODELS, download=lambda url, target: None)


@pytest.fixture(scope="module")
def call(tmp_path_factory) -> tuple[np.ndarray, list[tuple[int, int]], tuple[int, int]]:
    """Silence, phrase, silence, loud noise, silence, phrase, silence. Returns the audio,
    the sample spans of the two phrases and the span of the noise."""
    folder = tmp_path_factory.mktemp("vad")
    speech = []
    for i, text in enumerate(PHRASES):
        (folder / f"{i}.txt").write_text(text, encoding="utf-8")
        speech.append(load_tracks(synthesize(folder / f"{i}.txt", folder / f"{i}.wav"))[0].samples)
    noise = (np.random.default_rng(0).standard_normal(2 * SR) * 0.05).astype(np.float32)
    gap = np.zeros(SR, dtype=np.float32)
    parts = [gap, speech[0], gap, noise, gap, speech[1], gap]
    starts = np.cumsum([0] + [len(p) for p in parts])
    audio = np.concatenate(parts)
    spans = [(int(starts[1]), int(starts[2])), (int(starts[5]), int(starts[6]))]
    return audio, spans, (int(starts[3]), int(starts[4]))


def phrase_spans(vad, audio: np.ndarray) -> list[tuple[int, int]]:
    cutter = PhraseCutter(vad.stream())
    out = cutter.feed(audio) + cutter.flush()
    return [(p.start, p.start + len(p.samples)) for p in out if p.final]


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def test_silero_scores_speech_high_and_noise_low(silero, call):
    audio, spans, (n0, n1) = call
    stream = silero.stream()
    probs = np.array(
        [stream(audio[i : i + WINDOW]) for i in range(0, len(audio) // WINDOW * WINDOW, WINDOW)]
    )
    at = lambda s: probs[s[0] // WINDOW : s[1] // WINDOW]  # noqa: E731
    assert all(at(s).max() > 0.9 for s in spans)
    assert at((n0, n1)).mean() < 0.1


def test_silero_cuts_the_phrases_and_ignores_the_noise(silero, call):
    audio, spans, noise = call
    found = phrase_spans(silero, audio)
    assert found and not any(overlaps(f, noise) for f in found)
    assert all(any(overlaps(f, s) for f in found) for s in spans)  # both phrases are there
    assert all(any(overlaps(f, s) for s in spans) for f in found)  # nothing else is


def test_an_energy_detector_would_take_the_noise_for_speech(call):
    audio, _, noise = call
    assert any(overlaps(f, noise) for f in phrase_spans(EnergyVAD(), audio))
