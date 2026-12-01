"""Synthetic benchmark audio from the macOS ``say`` voice "Milena".

Only for smoke-testing the pipeline before a real recording exists: TTS is far cleaner
than a human on a call, so its WER says nothing about real quality.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

VOICE = "Milena"


def synthesize(text_path: Path, out_path: Path, *, voice: str = VOICE, rate: int = 170) -> Path:
    say = shutil.which("say")
    if say is None:
        raise RuntimeError("The 'say' command exists only on macOS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603 - fixed binary, arguments are paths and constants, no shell
        [
            say,
            "-v",
            voice,
            "-r",
            str(rate),
            "-o",
            str(out_path),
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "-f",
            str(text_path),
        ],
        check=True,
    )
    return out_path
