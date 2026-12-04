"""Silero VAD is pinned: one file, checked by size and SHA-256 before every load, never
in git or in the demo image. These tests pin a stand-in file the same way."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from meeting_copilot.capture import vad
from meeting_copilot.capture.vad import (
    WINDOW,
    EnergyVAD,
    SileroVAD,
    VADError,
    ensure_silero,
    silero_path,
)


def wins(n: int, value: float = 0.0) -> np.ndarray:
    return np.full(n * WINDOW, value, dtype=np.float32)


@pytest.fixture
def fake_model(monkeypatch) -> bytes:
    """Pins the "model" to these bytes, as SILERO_SIZE / SILERO_SHA256 pin the real one."""
    data = b"not really an onnx model" * 10
    monkeypatch.setattr(vad, "SILERO_SIZE", len(data))
    monkeypatch.setattr(vad, "SILERO_SHA256", hashlib.sha256(data).hexdigest())
    return data


def test_silero_is_downloaded_once_and_checked(tmp_path, fake_model):
    calls: list[str] = []

    def download(url: str, target: Path) -> None:
        calls.append(url)
        target.write_bytes(fake_model)

    models = tmp_path / "models"
    path = ensure_silero(models, download=download)
    assert path == silero_path(models) and path.read_bytes() == fake_model
    assert calls == [vad.SILERO_URL] and vad.SILERO_COMMIT in vad.SILERO_URL
    assert ensure_silero(models, download=download) == path
    assert len(calls) == 1  # already there: no second download
    assert [p.name for p in models.iterdir()] == [path.name]  # no .part left behind


def test_a_download_that_is_not_the_pinned_file_is_refused(tmp_path, fake_model):
    def tampered(url: str, target: Path) -> None:
        target.write_bytes(fake_model[:-1] + b"!")  # same size, different hash

    models = tmp_path / "models"
    with pytest.raises(VADError, match="SHA-256"):
        ensure_silero(models, download=tampered)
    assert list(models.iterdir()) == []  # nothing kept, the next start downloads again


def test_a_failed_download_is_a_vad_error(tmp_path, fake_model):
    def offline(url: str, target: Path) -> None:
        target.write_bytes(b"half")
        raise OSError("network is unreachable")

    with pytest.raises(VADError, match=r"cannot download.*unreachable"):
        ensure_silero(tmp_path / "models", download=offline)
    assert list((tmp_path / "models").iterdir()) == []


def test_the_download_stops_at_the_pinned_size(tmp_path, monkeypatch, fake_model):
    import httpx

    seen: dict = {}

    class Response:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            while True:  # a server that never stops sending
                yield b"x" * 64

    @contextmanager
    def stream(method, url, **kwargs):
        seen.update(kwargs, method=method, url=url)
        yield Response()

    monkeypatch.setattr(httpx, "stream", stream)
    with pytest.raises(VADError, match="larger than the pinned file"):
        ensure_silero(tmp_path / "models")
    assert seen["method"] == "GET" and seen["follow_redirects"] is False
    assert list((tmp_path / "models").iterdir()) == []


def test_a_model_file_that_was_changed_on_disk_is_not_loaded(tmp_path, fake_model):
    models = tmp_path / "models"
    models.mkdir()
    silero_path(models).write_bytes(b"something else entirely")
    with pytest.raises(VADError, match="Delete it"):
        SileroVAD.load(models, download=lambda url, target: None)
    with pytest.raises(VADError):
        SileroVAD(b"junk")


def test_energy_vad_scores_loud_windows_as_speech():
    stream = EnergyVAD().stream()
    assert stream(wins(1, 0.3)) == 1.0
    assert stream(wins(1, 0.0)) == 0.0
    assert stream(wins(1, 0.001)) == 0.0  # -60 dB
