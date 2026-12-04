from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Every test runs in an empty directory with no MC_* variables and no .env."""
    for key in list(os.environ):
        if key.upper().startswith("MC_"):
            monkeypatch.delenv(key)
    # Commands that index meetings must not load the real embedding model in unit tests.
    monkeypatch.setenv("MC_EMBEDDING_MODEL", "fake")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write_wav(path: Path, channels: list[np.ndarray], rate: int) -> Path:
    """Write float [-1, 1] channels as 16-bit PCM using only the standard library."""
    data = np.stack(channels, axis=1) if len(channels) > 1 else channels[0][:, None]
    pcm = (np.clip(data, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def tone(freq: float, seconds: float, rate: int, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def mono_wav(tmp_path: Path) -> Path:
    return write_wav(tmp_path / "mono.wav", [tone(440, 2.0, 44_100)], 44_100)


@pytest.fixture
def stereo_wav(tmp_path: Path) -> Path:
    # Left (me) speaks in the first 6 s, right (them) is a different tone for 12 s.
    left = np.concatenate([tone(300, 6.0, 48_000), np.zeros(6 * 48_000, dtype=np.float32)])
    right = tone(900, 12.0, 48_000, amp=0.3)
    return write_wav(tmp_path / "call.wav", [left, right], 48_000)


@pytest.fixture
def glossary_file(tmp_path: Path) -> Path:
    path = tmp_path / "glossary.toml"
    path.write_text(
        '[[term]]\ncanonical = "Kubernetes"\nvariants = ["кубернетис", "кубер нетис"]\n\n'
        '[[term]]\ncanonical = "pull request"\nvariants = ["пул реквест"]\n\n'
        '[[term]]\ncanonical = "Jira"\nvariants = ["джира", "джиру"]\n',
        encoding="utf-8",
    )
    return path


@pytest.fixture
def no_anthropic_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nothing the Anthropic SDK could find: no key or token in the environment, no
    profile on disk (an empty home directory)."""
    for key in list(os.environ):
        if key.startswith("ANTHROPIC_") and key != "ANTHROPIC_BASE_URL":
            monkeypatch.delenv(key)
    home = tmp_path / "empty-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
