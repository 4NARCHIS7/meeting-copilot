"""Static checks of the web UI: no way to inject HTML, no third-party code or hosts."""

import re
from pathlib import Path

import pytest

WEB = Path(__file__).parents[1] / "src" / "meeting_copilot" / "web"
OUR_SCRIPTS = sorted([*WEB.glob("*.mjs"), *WEB.glob("*.js")])
FORBIDDEN = {
    "innerHTML": r"\binnerHTML\b",
    "outerHTML": r"\bouterHTML\b",
    "insertAdjacentHTML": r"\binsertAdjacentHTML\b",
    "dangerouslySetInnerHTML": r"dangerouslySetInnerHTML",
    "document.write": r"document\.write",
    "eval": r"(?<![\w.])eval\s*\(",
    "new Function": r"new\s+Function\s*\(",
    "string timers": r"set(?:Timeout|Interval)\s*\(\s*[\"'`]",
}


def test_there_are_scripts_to_check():
    assert {p.name for p in OUR_SCRIPTS} >= {
        "app.mjs",
        "api.mjs",
        "ask.mjs",
        "live.mjs",
        "theme.js",
    }


@pytest.mark.parametrize("script", OUR_SCRIPTS, ids=lambda p: p.name)
def test_no_html_injection_sinks(script):
    code = script.read_text(encoding="utf-8")
    found = [name for name, pattern in FORBIDDEN.items() if re.search(pattern, code)]
    assert not found, f"{script.name}: {found}"


@pytest.mark.parametrize(
    "path", [*OUR_SCRIPTS, WEB / "index.html", WEB / "style.css"], ids=lambda p: p.name
)
def test_no_external_hosts(path):
    # Everything is served by the app itself (CSP: 'self'); no CDNs, fonts or trackers.
    assert not re.search(r"https?://", path.read_text(encoding="utf-8")), path.name


def test_index_has_no_inline_script():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for tag in re.findall(r"<script[^>]*>", html):
        assert "src=" in tag  # inline scripts would be blocked by script-src 'self'
    assert "style=" not in html


def test_the_stylesheet_uses_only_files_we_serve():
    css = (WEB / "style.css").read_text(encoding="utf-8")
    used = re.findall(r"url\(\"([^\"]+)\"\)", css)
    assert used and len(used) == css.count("url(")
    for name in used:
        assert (WEB / name).is_file(), name


def test_vendored_files_match_their_recorded_checksums():
    import hashlib

    readme = (WEB / "vendor" / "README.md").read_text(encoding="utf-8")
    recorded = {
        name: digest
        for digest, name in re.findall(r"^([0-9a-f]{64})\s+(\S+)$", readme, re.MULTILINE)
    }
    files = {p.name for p in (WEB / "vendor").iterdir() if p.suffix != ".md"}
    assert set(recorded) == {name for name in files if not name.startswith("LICENSE")}
    for name, digest in recorded.items():
        assert hashlib.sha256((WEB / "vendor" / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize(
    "name",
    [
        "MAX_TITLE_CHARS",
        "MAX_QUESTION_CHARS",
        "MAX_QUERY_CHARS",
        "MAX_ISSUE_TITLE_CHARS",
        "MAX_REASON_CHARS",
        "MAX_SPEAKER_CHARS",
    ],
)
def test_input_limits_match_the_server(name):
    from meeting_copilot import constants

    code = (WEB / "api.mjs").read_text(encoding="utf-8")
    found = re.search(rf"export const {name} = (\d+);", code)
    assert found, f"api.mjs does not export {name}"
    assert int(found.group(1)) == getattr(constants, name)


def test_no_bare_input_limits():
    """A maxlength in the UI names its limit, so it cannot drift from the server's."""
    for script in OUR_SCRIPTS:
        code = script.read_text(encoding="utf-8")
        assert not re.search(r'maxlength="\d+"', code), script.name
