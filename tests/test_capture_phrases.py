"""Cutting a channel into phrases. The VAD here reads the speech probability straight
from the audio level, so a test writes its scores as audio: ``wins(30, 0.9)`` is 30
windows of speech, ``wins(19)`` 19 windows of silence."""

from __future__ import annotations

import numpy as np
import pytest

from meeting_copilot.capture.phrases import CutterConfig, PhraseAudio, PhraseCutter
from meeting_copilot.capture.vad import WINDOW

W = WINDOW
SR = 16_000


def wins(n: int, value: float = 0.0) -> np.ndarray:
    """``n`` VAD windows of a constant level."""
    return np.full(n * W, value, dtype=np.float32)


def cat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts)


def by_level(window: np.ndarray) -> float:
    """A VAD stream that reads the speech probability straight from the audio level."""
    return float(window[0])


def cut(audio: np.ndarray, config: CutterConfig | None = None) -> list[PhraseAudio]:
    cutter = PhraseCutter(by_level, config)
    return cutter.feed(audio) + cutter.flush()


def finals(phrases: list[PhraseAudio]) -> list[PhraseAudio]:
    return [p for p in phrases if p.final]


def handed_out(audio: np.ndarray) -> list[tuple[int, PhraseAudio]]:
    """Each phrase with the window that was being fed when it was handed out."""
    cutter = PhraseCutter(by_level)
    return [(i, p) for i in range(len(audio) // W) for p in cutter.feed(audio[i * W : (i + 1) * W])]


# Default windows: pad 6, min silence 19, min speech 8, drafts every 62, max phrase 469.


def test_a_phrase_is_cut_with_padding_on_both_sides():
    out = cut(cat(wins(10), wins(30, 0.9), wins(30)))
    assert len(out) == 2
    settled, p = out
    assert (p.key, p.final) == (0, True)
    assert p.start == 4 * W  # 6 windows of padding before the speech at window 10
    assert p.speech_end == 40 * W
    assert len(p.samples) == (46 - 4) * W  # and 6 after it
    assert p.t_start == pytest.approx(4 * W / SR)
    # 6 windows into the silence the final's audio was all there: handed out as a draft.
    assert (settled.key, settled.final, settled.settled) == (0, False, True)
    assert settled.start == p.start and np.array_equal(settled.samples, p.samples)


def test_no_draft_is_handed_out_during_a_silence_but_the_settled_one():
    # Speech in windows 10-63: the phrase (from window 4) is 62 windows long at window 65,
    # in its silence. A draft there would hold the engine just before the final.
    out = cut(cat(wins(10), wins(54, 0.9), wins(30)))
    assert [(p.final, p.settled) for p in out] == [(False, True), (True, False)]


def test_a_phrase_ends_after_enough_silence_not_at_the_first_pause():
    # 18 windows of silence (0.58 s) are a pause inside the phrase, 19 end it.
    out = cut(cat(wins(10), wins(20, 0.9), wins(18), wins(20, 0.9), wins(19), wins(40, 0.9)))
    assert [(p.key, p.speech_end // W) for p in finals(out)] == [(0, 68), (1, 127)]


def test_hysteresis_soft_windows_keep_a_phrase_but_do_not_revive_it():
    # Between the thresholds right after speech: still speech.
    (p,) = finals(cut(cat(wins(10), wins(10, 0.9), wins(25, 0.4), wins(5, 0.9), wins(30))))
    assert p.speech_end == 50 * W
    # Once silence has begun, the same soft windows count as silence.
    (p,) = finals(cut(cat(wins(10), wins(10, 0.9), wins(10, 0.1), wins(10, 0.4), wins(30))))
    assert p.speech_end == 20 * W


def test_short_bursts_are_dropped():
    assert cut(cat(wins(10), wins(3, 0.9), wins(40))) == []
    assert cut(cat(wins(10), wins(5, 0.9))) == []  # also at the end of the stream


def test_drafts_grow_and_share_the_key_of_their_final():
    out = cut(cat(wins(10), wins(200, 0.9), wins(30)))
    drafts, (final,) = [p for p in out if not p.final], finals(out)
    assert len(drafts) == 4 and all(d.key == final.key == 0 for d in drafts)
    assert [d.settled for d in drafts] == [False, False, False, True]
    sizes = [len(d.samples) for d in drafts]
    assert sizes == sorted(sizes) and sizes[0] == 62 * W
    for d in drafts:  # a draft is the beginning of the same audio
        assert d.start == final.start
        assert np.array_equal(d.samples, final.samples[: len(d.samples)])


def test_a_monologue_without_a_gap_is_cut_3_s_past_the_maximum_and_goes_on():
    out = finals(cut(wins(600, 0.9)))
    assert [p.key for p in out] == [0, 1]
    first, second = out
    assert (first.start, len(first.samples)) == (0, (469 + 94) * W)
    assert second.start == first.start + len(first.samples)  # nothing lost, nothing twice
    assert len(second.samples) == (600 - 563) * W


def test_a_monologue_with_no_breath_is_cut_at_the_next_gap_between_words():
    # No window under the threshold in the last 3 s at the 469-window limit: a cut there
    # would split a word. The phrase goes on to the gap at window 475 and is cut in it.
    out = handed_out(cat(wins(475, 0.9), wins(1, 0.4), wins(100, 0.9), wins(30)))
    first_at, first = next((i, p) for i, p in out if p.final)
    assert first_at == 475 and len(first.samples) == 475 * W
    second = next(p for _, p in out if p.final and p.key == 1)
    assert second.start == 475 * W


def test_silence_after_a_phrase_pads_the_next_one():
    out = finals(cut(cat(wins(10), wins(100, 0.9), wins(25), wins(50, 0.9), wins(40))))
    assert [p.start for p in out] == [4 * W, (135 - 6) * W]


def test_a_dropped_phrase_whose_draft_was_handed_out_still_gets_an_empty_final():
    config = CutterConfig(min_speech_s=5.0, partial_every_s=1.0)
    out = cut(cat(wins(10), wins(62, 0.9), wins(30), wins(200, 0.9), wins(30)), config)
    first = [p for p in out if p.key == 0]
    assert [p.final for p in first] == [False, False, True]
    assert len(first[-1].samples) == 0  # the screen drops the draft, nothing is transcribed
    assert finals(out)[1].key == 1 and len(finals(out)[1].samples) > 0


def test_the_result_does_not_depend_on_how_the_audio_was_split():
    audio = cat(wins(10), wins(100, 0.9), wins(25), wins(250, 0.9), wins(5, 0.2), wins(40))
    audio = cat(audio, np.full(300, 0.9, dtype=np.float32))  # not a whole window at the end
    whole = cut(audio)

    cutter, pieces, i = PhraseCutter(by_level), [], 0
    for size in [160, 333, 1000, 7] * 10_000:
        if i >= len(audio):
            break
        pieces += cutter.feed(audio[i : i + size])
        i += size
    pieces += cutter.flush()

    def shape(p: PhraseAudio) -> tuple:
        return (p.key, p.start, p.final, len(p.samples), p.speech_end)

    assert [shape(p) for p in pieces] == [shape(p) for p in whole]
    assert all(np.array_equal(a.samples, b.samples) for a, b in zip(pieces, whole, strict=True))


def test_a_monologue_is_cut_in_its_last_breath_not_in_a_word():
    # 13 s of speech, a breath of 5 windows (too short even for a long phrase to end in),
    # 5 s more: at the 15 s limit the cut goes back to the breath instead of splitting a word.
    out = finals(cut(cat(wins(406, 0.9), wins(5, 0.1), wins(160, 0.9), wins(30))))
    first, second = out
    assert first.start + len(first.samples) == second.start == 410 * W  # in the breath
    assert first.speech_end == 406 * W
    assert second.speech_end == (411 + 160) * W
    assert all(np.max(p.samples[-W:]) < 0.5 for p in [first])  # ends quiet


def test_a_long_phrase_ends_at_its_first_short_pause():
    # 12 s of speech, a pause of 8 windows (far short of the 19 that end a phrase), more
    # speech. Past 10 s the pause ends the phrase: 7 windows after the speech, at the end of
    # its settled draft, instead of 3 s later at the 15 s limit.
    out = handed_out(cat(wins(375, 0.9), wins(8, 0.1), wins(100, 0.9), wins(30)))
    (at_settled, settled), (at_final, final) = [(i, p) for i, p in out if p.key == 0][-2:]
    assert settled.settled and final.final
    assert (at_settled, at_final) == (380, 381)
    assert len(final.samples) == 381 * W and np.array_equal(final.samples, settled.samples)
    second = next(p for _, p in out if p.key == 1 and p.final)
    assert second.start == 381 * W  # the rest of the pause pads it: nothing lost, nothing twice
    assert second.speech_end == 483 * W


def test_a_short_pause_does_not_end_a_phrase_shorter_than_10_s():
    out = finals(cut(cat(wins(250, 0.9), wins(8, 0.1), wins(100, 0.9), wins(30))))
    assert len(out) == 1 and out[0].speech_end == 358 * W


def test_no_draft_is_handed_out_just_before_a_monologue_is_cut():
    # The cut comes at window 469 or later: a draft at 434 would still be transcribing at
    # 469, and the final would wait for it. The last draft is at 372, 97 windows before.
    first = [p for p in cut(wins(600, 0.9)) if p.key == 0]
    drafts = [len(p.samples) // W for p in first if not p.final]
    assert drafts == [62, 124, 186, 248, 310, 372]
    assert first[-1].final and len(first[-1].samples) == 563 * W  # no gap: 3 s past the limit


def test_a_pause_reaching_the_limit_still_gets_its_settled_draft():
    # Speech up to window 463, then silence: the pause is 6 windows long just as the phrase
    # reaches the 469-window limit. The settled draft comes first, then the phrase ends at
    # its end, so the final is that audio and takes its text.
    out = cut(cat(wins(463, 0.9), wins(30)))
    settled = [p for p in out if p.settled]
    (final,) = finals(out)
    assert len(settled) == 1 and len(final.samples) == 469 * W
    assert final.start == settled[0].start and np.array_equal(final.samples, settled[0].samples)
