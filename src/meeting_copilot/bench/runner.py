"""Runs every engine over every benchmark recording and renders a report.

For each (recording, engine) pair two variants are scored:
* ``raw``      - the engine's output as is;
* ``glossary`` - with every glossary mechanism the engine supports: the prompt hint
                 (Whisper only) and the deterministic replacement (all engines).
Engines with a ``stream()`` method are additionally fed in small chunks, as live audio
would arrive, to measure whether they keep up with real time.
"""

from __future__ import annotations

import contextlib
import json
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import metadata
from pathlib import Path

from meeting_copilot.audio import SAMPLE_RATE, load_tracks
from meeting_copilot.bench.metrics import term_accuracy, wer
from meeting_copilot.constants import MIB
from meeting_copilot.glossary import Glossary
from meeting_copilot.stt.base import STTEngine


@dataclass(frozen=True)
class RunResult:
    audio: str
    engine: str
    variant: str  # raw | glossary
    glossary_via: str  # how the glossary was applied, "-" for raw
    audio_s: float
    load_s: float
    transcribe_s: float
    rtf: float  # transcribe time / audio duration; < 1 means faster than real time
    peak_mem_mb: float | None
    wer: float
    term_hits: int
    term_total: int
    terms_missed: dict[str, int]
    hypothesis: str

    @property
    def term_accuracy(self) -> float:
        return self.term_hits / self.term_total if self.term_total else 1.0


@dataclass(frozen=True)
class StreamResult:
    audio: str
    engine: str
    chunk_ms: int
    delay_ms: int
    steps: int
    compute_p50_ms: float
    compute_p95_ms: float
    rtf: float
    est_lag_ms: float  # model look-ahead + p95 compute: how late live text trails speech
    wer: float


@dataclass
class BenchReport:
    created_at: str
    environment: dict[str, str]
    language: str
    glossary_terms: int
    runs: list[RunResult] = field(default_factory=list)
    streams: list[StreamResult] = field(default_factory=list)


_NO_PROBES: tuple[Callable[[], None], Callable[[], float | None]] = (
    lambda: None,
    lambda: None,
)


def _peak_memory() -> tuple[Callable[[], None], Callable[[], float | None]]:
    """MLX peak-memory probes, or no-ops when MLX is absent (tests, Linux)."""
    try:
        import mlx.core as mx

        return mx.reset_peak_memory, (lambda: mx.get_peak_memory() / MIB)
    except (ImportError, AttributeError):
        return _NO_PROBES


def environment() -> dict[str, str]:
    env = {"python": platform.python_version(), "machine": platform.machine()}
    mac = platform.mac_ver()[0]
    if mac:
        env["macos"] = mac
    for pkg in ("mlx", "mlx-whisper", "mlx-audio", "torch", "gigaam"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            env[pkg] = metadata.version(pkg)
    return env


def run_bench(
    audio_paths: list[Path],
    reference: str,
    engines: list[STTEngine],
    glossary: Glossary,
    *,
    language: str = "ru",
    stream: bool = True,
    stream_chunk_s: float = 0.16,
    stream_delay_ms: int = 320,
) -> BenchReport:
    mlx_probes = _peak_memory()
    report = BenchReport(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        environment=environment(),
        language=language,
        glossary_terms=len(glossary),
    )
    # Benchmark recordings are single-speaker mono; decode each file once.
    recordings = [(path, load_tracks(path)[0].samples) for path in audio_paths]
    # Engines outside, recordings inside: each model is loaded once and unloaded before the
    # next one, so peak memory belongs to that model alone, not to everything loaded so far.
    for engine in engines:
        # MLX memory says nothing about an engine on PyTorch: its column stays empty.
        reset_peak, read_peak = mlx_probes if engine.runs_on_mlx else _NO_PROBES
        t0 = time.perf_counter()
        engine.load()
        # Warm-up on the first seconds: the first MLX call compiles kernels, and that
        # one-off cost must not be charged to whichever variant happens to run first.
        engine.transcribe(recordings[0][1][: 5 * SAMPLE_RATE], language=language)
        load_s = time.perf_counter() - t0
        try:
            for path, samples in recordings:
                _score_recording(
                    report,
                    engine,
                    path,
                    samples,
                    reference,
                    glossary,
                    language,
                    load_s,
                    reset_peak,
                    read_peak,
                )
                if stream and hasattr(engine, "stream"):
                    report.streams.append(
                        _measure_stream(
                            engine,
                            path.name,
                            samples,
                            reference,
                            language,
                            stream_chunk_s,
                            stream_delay_ms,
                        )
                    )
        finally:
            engine.unload()
    return report


def _score_recording(
    report, engine, path, samples, reference, glossary, language, load_s, reset_peak, read_peak
):
    audio_s = len(samples) / SAMPLE_RATE
    hint = glossary.prompt() if engine.supports_prompt else None
    prompts = {"raw": None, "glossary": hint}
    cache: dict[str | None, tuple[str, float, float | None]] = {}
    for variant, prompt in prompts.items():
        if prompt not in cache:  # Nemotron ignores prompts: transcribe once, reuse
            reset_peak()
            t0 = time.perf_counter()
            segments = engine.transcribe(samples, language=language, prompt=prompt)
            elapsed = time.perf_counter() - t0
            cache[prompt] = (" ".join(s.text for s in segments), elapsed, read_peak())
        text, elapsed, peak = cache[prompt]
        if variant == "glossary":
            text = glossary.apply(text)
            via = "prompt+replace" if engine.supports_prompt else "replace"
        else:
            via = "-"
        terms = term_accuracy(reference, text, glossary)
        report.runs.append(
            RunResult(
                audio=path.name,
                engine=engine.name,
                variant=variant,
                glossary_via=via,
                audio_s=round(audio_s, 2),
                load_s=round(load_s, 2),
                transcribe_s=round(elapsed, 2),
                rtf=round(elapsed / audio_s, 3) if audio_s else 0.0,
                peak_mem_mb=round(peak, 1) if peak is not None else None,
                wer=round(wer(reference, text), 4),
                term_hits=terms.hits,
                term_total=terms.total,
                terms_missed=terms.missed,
                hypothesis=text,
            )
        )


def _measure_stream(engine, audio_name, samples, reference, language, chunk_s, delay_ms):
    steps = list(engine.stream(samples, language=language, chunk_s=chunk_s, delay_ms=delay_ms))
    per_chunk = [s.compute_s * 1000 for s in steps[:-1]] or [0.0]  # last step is the flush
    p95 = statistics.quantiles(per_chunk, n=20)[18] if len(per_chunk) >= 20 else max(per_chunk)
    audio_s = len(samples) / SAMPLE_RATE
    return StreamResult(
        audio=audio_name,
        engine=engine.name,
        chunk_ms=int(chunk_s * 1000),
        delay_ms=delay_ms,
        steps=len(steps),
        compute_p50_ms=round(statistics.median(per_chunk), 1),
        compute_p95_ms=round(p95, 1),
        rtf=round(sum(s.compute_s for s in steps) / audio_s, 3) if audio_s else 0.0,
        est_lag_ms=round(delay_ms + p95, 0),
        wer=round(wer(reference, "".join(s.text for s in steps)), 4),
    )


def render_markdown(report: BenchReport) -> str:
    env = ", ".join(f"{k} {v}" for k, v in report.environment.items())
    lines = [
        f"# STT benchmark — {report.created_at}",
        "",
        f"Environment: {env}. Language: `{report.language}`. "
        f"Glossary: {report.glossary_terms} terms.",
        "",
        "WER is computed after lower-casing, ё→е and dropping punctuation. "
        "Terms = glossary terms spelled exactly as in the glossary. "
        "RTF < 1 means faster than real time.",
        "",
        "| Audio | Engine | Variant | WER | Terms | RTF | Load + warm-up, s | Peak MLX mem, MB |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in report.runs:
        variant = r.variant if r.variant == "raw" else f"glossary ({r.glossary_via})"
        mem = f"{r.peak_mem_mb:.0f}" if r.peak_mem_mb is not None else "—"
        lines.append(
            f"| {r.audio} | {r.engine} | {variant} | {r.wer:.1%} | "
            f"{r.term_hits}/{r.term_total} ({r.term_accuracy:.0%}) | {r.rtf:.3f} | "
            f"{r.load_s:.1f} | {mem} |"
        )
    if report.streams:
        lines += [
            "",
            "## Streaming (audio fed in small chunks, as a live call would arrive)",
            "",
            "| Audio | Engine | Chunk, ms | Look-ahead, ms | Compute p50 / p95, ms "
            "| RTF | Est. live lag, ms | WER |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for s in report.streams:
            lines.append(
                f"| {s.audio} | {s.engine} | {s.chunk_ms} | {s.delay_ms} | "
                f"{s.compute_p50_ms:.0f} / {s.compute_p95_ms:.0f} | {s.rtf:.3f} | "
                f"{s.est_lag_ms:.0f} | {s.wer:.1%} |"
            )
    missed = [r for r in report.runs if r.terms_missed]
    if missed:
        lines += ["", "## Missed terms", ""]
        for r in missed:
            items = ", ".join(f"{t}×{n}" for t, n in sorted(r.terms_missed.items()))
            lines.append(f"- {r.audio} / {r.engine} / {r.variant}: {items}")
    lines += ["", "## Transcripts", ""]
    for r in report.runs:
        lines += [
            f"<details><summary>{r.audio} / {r.engine} / {r.variant}</summary>",
            "",
            r.hypothesis,
            "",
            "</details>",
        ]
    return "\n".join(lines) + "\n"


def save_report(report: BenchReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at[:19].replace(":", "").replace("-", "")  # local, no offset
    md_path, json_path = out_dir / f"stt-{stamp}.md", out_dir / f"stt-{stamp}.json"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, json_path
