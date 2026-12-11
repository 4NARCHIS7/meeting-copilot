"""The README's own links and pictures: every relative one exists, and pictures stay light."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
# [text](target) and ![alt](target); web links and anchors are not files of the repository
TARGETS = [t for t in re.findall(r"\]\(([^)\s]+)\)", README) if not re.match(r"[a-z]+:|#", t)]


def test_every_relative_link_and_picture_of_the_readme_exists():
    assert TARGETS, "the README links to files of the repository"
    missing = [t for t in TARGETS if not (ROOT / t.split("#")[0]).exists()]
    assert missing == []


def test_the_live_capture_recording_is_shown_and_light():
    gif = ROOT / "docs" / "media" / "live-capture.gif"
    assert "docs/media/live-capture.gif" in TARGETS
    data = gif.read_bytes()
    assert data[:6] in (b"GIF87a", b"GIF89a")
    # every clone carries it: a few MB at most
    assert len(data) < 3 * 1024 * 1024
