"""Audio file decoding into 16 kHz mono float32 tracks.

PyAV bundles FFmpeg, so wav / m4a / mp3 / opus / flac all work without a system ffmpeg.
A stereo file can be split into two tracks: in a two-channel meeting recording the
left channel is the microphone ("me") and the right one is the system audio ("them").
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import av
import numpy as np

from meeting_copilot.constants import SAMPLE_RATE


class Channel(StrEnum):
    ME = "me"  # microphone: the user
    THEM = "them"  # system audio: the other participants
    MIXED = "mixed"  # mono recording, both sides on one track


@dataclass(frozen=True)
class Track:
    channel: Channel
    samples: np.ndarray  # float32, mono, SAMPLE_RATE, range [-1, 1]

    @property
    def duration_s(self) -> float:
        return len(self.samples) / SAMPLE_RATE


class AudioDecodeError(RuntimeError):
    pass


def load_tracks(path: Path | str, *, split_stereo: bool = False) -> list[Track]:
    """Decode a file. With ``split_stereo`` a 2-channel file gives ME (left) and THEM (right)."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise AudioDecodeError(f"{Path(path).name}: no audio stream")
            stream = container.streams.audio[0]
            channels = stream.codec_context.channels
            keep_stereo = split_stereo and channels == 2
            resampler = av.AudioResampler(
                format="fltp", layout="stereo" if keep_stereo else "mono", rate=SAMPLE_RATE
            )
            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray())
            for out in resampler.resample(None):  # flush the resampler's buffer
                chunks.append(out.to_ndarray())
    except av.FFmpegError as exc:
        raise AudioDecodeError(f"{Path(path).name}: cannot decode audio ({exc})") from exc

    if split_stereo and channels != 2:
        raise AudioDecodeError(
            f"{Path(path).name}: --split-stereo needs a 2-channel file, this one has {channels}"
        )
    planes = np.concatenate(chunks, axis=1) if chunks else np.zeros((1, 0), dtype=np.float32)
    planes = np.clip(planes.astype(np.float32, copy=False), -1.0, 1.0)
    if keep_stereo:
        return [
            Track(Channel.ME, np.ascontiguousarray(planes[0])),
            Track(Channel.THEM, np.ascontiguousarray(planes[1])),
        ]
    return [Track(Channel.MIXED, np.ascontiguousarray(planes[0]))]
