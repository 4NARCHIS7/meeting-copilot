import json

import numpy as np

from meeting_copilot.bench.runner import render_markdown, run_bench, save_report
from meeting_copilot.glossary import Glossary
from meeting_copilot.stt.base import Segment, STTEngine
from meeting_copilot.stt.nemotron_mlx import StreamStep

REFERENCE = "Задеплоим сервис в Kubernetes и закроем задачи в Jira"


class ScriptedEngine(STTEngine):
    """Says the reference, but with Russian spellings unless prompted with the glossary."""

    name = "scripted"

    def __init__(self, supports_prompt: bool):
        self.supports_prompt = supports_prompt
        self.calls = 0

    def transcribe(self, samples, *, language, prompt=None):
        self.calls += 1
        if prompt:
            return [Segment(0, 1, REFERENCE)]
        return [Segment(0, 1, "Задеплоим сервис в кубернетис и закроем задачи в джира")]


class StreamingEngine(ScriptedEngine):
    name = "streaming"

    def stream(self, samples, *, language, chunk_s, delay_ms):
        words = REFERENCE.split()
        for i, word in enumerate(words):
            yield StreamStep((i + 1) * chunk_s, 0.01, (" " if i else "") + word)
        yield StreamStep(len(words) * chunk_s, 0.0, "")


def test_glossary_variant_fixes_terms(mono_wav, glossary_file):
    engine = ScriptedEngine(supports_prompt=False)
    report = run_bench([mono_wav], REFERENCE, [engine], Glossary.load(glossary_file), stream=False)
    raw, fixed = report.runs
    assert raw.variant == "raw" and raw.term_hits == 0 and raw.wer > 0
    assert fixed.glossary_via == "replace" and fixed.term_hits == fixed.term_total == 2
    assert fixed.wer == 0.0
    # warm-up + one transcription reused for both variants (the engine ignores prompts)
    assert engine.calls == 2


def test_prompting_engine_is_transcribed_per_variant(mono_wav, glossary_file):
    engine = ScriptedEngine(supports_prompt=True)
    report = run_bench([mono_wav], REFERENCE, [engine], Glossary.load(glossary_file), stream=False)
    assert engine.calls == 3  # warm-up + raw + prompted
    assert report.runs[1].glossary_via == "prompt+replace"


def test_streaming_measurement(mono_wav, glossary_file):
    report = run_bench(
        [mono_wav], REFERENCE, [StreamingEngine(False)], Glossary.load(glossary_file)
    )
    (s,) = report.streams
    assert s.wer == 0.0
    assert s.est_lag_ms == s.delay_ms + s.compute_p95_ms


def test_report_files(mono_wav, glossary_file, tmp_path):
    report = run_bench(
        [mono_wav], REFERENCE, [StreamingEngine(False)], Glossary.load(glossary_file)
    )
    md_path, json_path = save_report(report, tmp_path / "reports")
    md = md_path.read_text(encoding="utf-8")
    assert "| mono.wav | streaming | raw |" in md
    assert "## Streaming" in md
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["runs"][0]["engine"] == "streaming"
    assert render_markdown(report) == md


def test_audio_duration_is_measured(mono_wav, glossary_file):
    report = run_bench(
        [mono_wav],
        REFERENCE,
        [ScriptedEngine(False)],
        Glossary.load(glossary_file),
        stream=False,
    )
    assert np.isclose(report.runs[0].audio_s, 2.0, atol=0.05)


def test_each_engine_is_unloaded_after_its_runs(mono_wav, glossary_file):
    events: list[str] = []

    class Tracked(ScriptedEngine):
        def load(self):
            events.append(f"load {self.name}")

        def unload(self):
            events.append(f"unload {self.name}")

    first, second = Tracked(False), Tracked(True)
    first.name, second.name = "first", "second"
    report = run_bench(
        [mono_wav, mono_wav],
        REFERENCE,
        [first, second],
        Glossary.load(glossary_file),
        stream=False,
    )
    assert events == ["load first", "unload first", "load second", "unload second"]
    assert [r.engine for r in report.runs] == ["first"] * 4 + ["second"] * 4
