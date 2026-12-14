"""Real-model smoke tests. Skipped by default; run with: uv run pytest -m mlx

They need Apple Silicon, the ``mlx`` and ``gigaam`` extras, models already in their caches
(``mc bench`` downloads them: Hugging Face's, and ~/.cache/gigaam) and the macOS voice
Milena. The network stays blocked: models are read from the local cache only.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before anything imports huggingface_hub

import platform
import shutil

import pytest

from meeting_copilot.audio import load_tracks
from meeting_copilot.bench.metrics import wer
from meeting_copilot.bench.tts import synthesize
from meeting_copilot.stt import create_engine

pytestmark = [
    pytest.mark.mlx,
    pytest.mark.skipif(
        platform.machine() != "arm64" or shutil.which("say") is None,
        reason="needs Apple Silicon and the macOS say command",
    ),
]

PHRASE = "Сегодня обсуждаем релиз. Нужно закрыть все задачи до пятницы и обновить документацию."


@pytest.fixture(scope="module")
def tts_track(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tts")
    text = folder / "phrase.txt"
    text.write_text(PHRASE, encoding="utf-8")
    return load_tracks(synthesize(text, folder / "phrase.wav"))[0]


@pytest.mark.parametrize("engine_name", ["whisper-mlx", "nemotron-mlx", "gigaam"])
def test_engine_transcribes_russian(engine_name, tts_track):
    engine = create_engine(engine_name)
    segments = engine.transcribe(tts_track.samples, language="ru")
    text = " ".join(s.text for s in segments)
    assert wer(PHRASE, text) < 0.25, text
    assert all(0 <= s.start <= s.end <= tts_track.duration_s + 0.5 for s in segments)


@pytest.mark.parametrize("engine_name", ["nemotron-mlx", "gigaam"])
def test_engine_streams_russian(engine_name, tts_track):
    engine = create_engine(engine_name)
    steps = list(engine.stream(tts_track.samples, language="ru"))
    text = "".join(s.text for s in steps)
    assert wer(PHRASE, text) < 0.25, text


def test_a_shared_engine_loaded_in_one_thread_transcribes_in_another(tts_track):
    # A live session loads Whisper in a request thread and transcribes in its worker.
    import threading

    from meeting_copilot.stt import SerialSTT

    shared = SerialSTT(create_engine("whisper-mlx"))
    loader = threading.Thread(target=shared.load)
    loader.start()
    loader.join()
    out: list = []
    worker = threading.Thread(
        target=lambda: out.append(
            shared.transcribe(tts_track.samples, language="ru", timestamps=False)
        )
    )
    worker.start()
    worker.join()
    assert out and wer(PHRASE, " ".join(s.text for s in out[0])) < 0.25
