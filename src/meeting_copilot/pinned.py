"""Small ONNX models fetched once and pinned: one file each, by address, size and SHA-256.

Their weights are neither in git nor in the demo image: the first use downloads the file
into ``data/models``, and every load checks its size and SHA-256 first, so a changed file
(on the server or on disk) is never run.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("meeting_copilot.pinned")

Downloader = Callable[[str, Path], None]


class ModelFileError(RuntimeError):
    """The model's file could not be downloaded, or is not the pinned one."""


@dataclass(frozen=True)
class PinnedModel:
    title: str  # in messages: "Silero VAD v6.3"
    filename: str
    url: str
    size: int
    sha256: str
    redirects: bool = False  # GitHub sends a release's file from another host
    error: type[ModelFileError] = ModelFileError

    def check(self, data: bytes, where: str) -> None:
        if len(data) != self.size or hashlib.sha256(data).hexdigest() != self.sha256:
            raise self.error(
                f"{where} is not {self.title} (size or SHA-256 differs)."
                " Delete it to download the model again."
            )

    def ensure(self, models_dir: Path, *, download: Downloader | None = None) -> Path:
        """The file, downloaded (and checked) first if it is not there yet."""
        path = models_dir / self.filename
        if path.exists():
            return path
        models_dir.mkdir(parents=True, exist_ok=True)
        # Two processes may fetch it at once (`mc serve` and `mc transcribe`): each its own.
        part = path.with_suffix(f".{os.getpid()}.part")
        log.info("downloading %s from %s", self.title, self.url)
        try:
            (download or self._download)(self.url, part)
            self.check(part.read_bytes(), "the download")
            part.replace(path)
        except self.error:
            raise
        except Exception as exc:
            raise self.error(f"cannot download {self.title}: {exc}") from exc
        finally:
            part.unlink(missing_ok=True)
        return path

    def _download(self, url: str, target: Path) -> None:
        import httpx

        with httpx.stream("GET", url, timeout=60, follow_redirects=self.redirects) as response:
            response.raise_for_status()
            size = 0
            with target.open("wb") as out:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > self.size:
                        raise self.error(
                            f"the {self.title} download is larger than the pinned file"
                        )
                    out.write(chunk)
