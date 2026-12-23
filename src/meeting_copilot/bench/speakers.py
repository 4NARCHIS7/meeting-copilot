"""How well the voices of a recording are told apart, against a record of who spoke when.

The recording goes through what a live call uses: speech detection, phrases, ``Voices``.
Speech-to-text is not needed. A phrase has one label, so where people talk over each other
(or a change of speaker inside a phrase was missed) some speech is always credited to the
wrong one: ``floor`` is the error of perfect labels on the same phrases.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from meeting_copilot.audio import load_tracks
from meeting_copilot.capture.phrases import PhraseCutter
from meeting_copilot.capture.vad import VADModel
from meeting_copilot.constants import SAMPLE_RATE
from meeting_copilot.speakers import SpeakerModel, Voices

STEP = SAMPLE_RATE // 100  # speech is compared in steps of 10 ms
REAL_SPEAKER_S = 5.0  # a person who says less than this in all is not expected to be found

Turn = tuple[float, float, str]  # start, end, who


@dataclass(frozen=True)
class SpeakerScore:
    error: float  # share of the speech time credited to somebody else, or to nobody
    floor: float  # the same for perfect labels: one per phrase
    phrases_right: float  # share of phrases labelled with who speaks most in them
    unlabelled: float  # share of the speech time in phrases without a label
    voices: int  # labels used
    people: int  # in the reference, those with REAL_SPEAKER_S of speech
    speech_s: float


def read_turns(path: Path) -> list[Turn]:
    """Who spoke when: RTTM, or CSV with the columns start, end (seconds) and speaker."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".rttm":
        rows = [line.split() for line in text.splitlines() if line.startswith("SPEAKER")]
        return [(float(r[3]), float(r[3]) + float(r[4]), r[7]) for r in rows]
    table = csv.DictReader(text.splitlines())
    return [(float(r["start"]), float(r["end"]), r["speaker"]) for r in table]


def label_phrases(
    samples: np.ndarray, vad: VADModel, model: SpeakerModel
) -> list[tuple[int, int, str | None]]:
    """The phrases of a one-channel recording, cut where the speaker changes: first
    sample, last sample, speaker."""
    cutter = PhraseCutter(vad.stream())
    phrases = [
        p
        for i in range(0, len(samples), SAMPLE_RATE)
        for p in cutter.feed(samples[i : i + SAMPLE_RATE])
    ] + cutter.flush()
    voices = Voices(model)
    spans: list[tuple[int, int]] = []
    for p in phrases:
        if p.final and len(p.samples):
            for start, end, heard in voices.turns(p.samples):
                voices.add(len(spans), p.samples[start:end], heard)
                spans.append((p.start + start, p.start + end))
    labels = voices.labels()
    return [(start, end, labels[i]) for i, (start, end) in enumerate(spans)]


def score(phrases: list[tuple[int, int, str | None]], turns: list[Turn]) -> SpeakerScore:
    """Each label is matched with one person, in the way that suits the labels best."""
    people = sorted({who for _, _, who in turns})
    steps = max((end for _, end, _ in phrases), default=0) // STEP + 1
    talks = np.zeros((len(people), steps), dtype=bool)
    for start, end, who in turns:
        talks[people.index(who), int(start * 100) : int(end * 100)] = True
    # Steps each person talks in each phrase, and steps in which anybody does.
    each = [talks[:, start // STEP : end // STEP] for start, end, _ in phrases]
    said = np.array([t.sum(axis=1) for t in each]).reshape(len(phrases), len(people))
    speech = np.array([t.any(axis=0).sum() for t in each])
    total = float(speech.sum())
    if not total:
        raise ValueError("the reference has no speech where the recording has phrases")

    labels = sorted({who for _, _, who in phrases if who is not None}, key=int)
    of_label = [np.array([who == label for _, _, who in phrases]) for label in labels]
    match = _best_match([said[mask].sum(axis=0).tolist() for mask in of_label])
    right = sum(said[mask, match[i]].sum() for i, mask in enumerate(of_label) if i in match)
    person = {label: match.get(i) for i, label in enumerate(labels)}
    correct = [
        who is not None and person[who] == int(said[i].argmax())
        for i, (_, _, who) in enumerate(phrases)
        if speech[i]
    ]
    nobody = np.array([who is None for _, _, who in phrases])
    return SpeakerScore(
        error=1 - float(right) / total,
        floor=1 - float(said.max(axis=1).sum()) / total,
        phrases_right=sum(correct) / len(correct),
        unlabelled=float(speech[nobody].sum()) / total,
        voices=len(labels),
        people=int((said.sum(axis=0) >= REAL_SPEAKER_S * 100).sum()),
        speech_s=total / 100,
    )


def _best_match(said: list[list[int]]) -> dict[int, int]:
    """Label -> person, no person twice, with the most speech in all. Exact: a label is
    tried with every person still free (meetings have few of both)."""
    people = len(said[0]) if said else 0

    @cache
    def best(label: int, taken: int) -> tuple[int, tuple[tuple[int, int], ...]]:
        if label == len(said):
            return 0, ()
        options = [best(label + 1, taken)]  # nobody: more labels than people
        for p in range(people):
            if not taken >> p & 1:
                value, rest = best(label + 1, taken | 1 << p)
                options.append((value + said[label][p], ((label, p), *rest)))
        return max(options)

    return dict(best(0, 0)[1])


def bench_speakers(
    audio: Path, reference: Path, vad: VADModel, model: SpeakerModel
) -> SpeakerScore:
    track = load_tracks(audio)[0]
    return score(label_phrases(track.samples, vad, model), read_turns(reference))
