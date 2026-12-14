"""Speech-to-text engines behind one interface; pick one by name from settings."""

from __future__ import annotations

from meeting_copilot.config import STTEngineName
from meeting_copilot.stt.base import Segment, SerialSTT, STTEngine, is_hallucination

__all__ = ["STTEngine", "Segment", "SerialSTT", "create_engine", "is_hallucination"]


def create_engine(name: STTEngineName | str) -> STTEngine:
    name = STTEngineName(name)
    if name is STTEngineName.FAKE:
        from meeting_copilot.stt.fake import FakeSTT

        return FakeSTT()
    if name is STTEngineName.WHISPER_MLX:
        from meeting_copilot.stt.whisper_mlx import WhisperMLX

        return WhisperMLX()
    if name is STTEngineName.NEMOTRON_MLX:
        from meeting_copilot.stt.nemotron_mlx import NemotronMLX

        return NemotronMLX()
    if name is STTEngineName.GIGAAM:
        from meeting_copilot.stt.gigaam import GigaAM

        return GigaAM()
    raise ValueError(f"Unknown STT engine: {name}")  # pragma: no cover - enum is exhaustive
