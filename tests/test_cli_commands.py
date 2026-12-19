"""Commands of `mc` that other tests do not run end to end (AUDIT T4): offline, fake models."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
from folder_kit import make_office_folder

from meeting_copilot.cli import folders as cli_folders
from meeting_copilot.cli import main

CORPUS = Path(__file__).parents[1] / "bench" / "kb"


def test_seed_demo_fills_the_cache_once_and_asks_before_paying(monkeypatch, capsys):
    monkeypatch.setenv("MC_RAG_MIN_COSINE", "0")  # the default is tuned for e5, not the fake
    assert main(["seed-demo", "--corpus", str(CORPUS), "--provider", "fake"]) == 0
    out = capsys.readouterr().out
    assert "archive: 7 meetings and 8 documents added" in out
    assert "cached: 7 summaries" in out and "4 example answers" in out
    assert main(["seed-demo", "--corpus", str(CORPUS), "--provider", "fake"]) == 0
    assert "archive: 0 meetings and 0 documents added" in capsys.readouterr().out  # once
    monkeypatch.setenv("MC_CLAUDE_API_KEY", "test-key")
    assert main(["seed-demo", "--corpus", str(CORPUS), "--provider", "claude", "--refresh"]) == 2
    assert "Nothing was sent" in capsys.readouterr().out


def test_rag_eval_with_the_fake_model_writes_a_report(isolated_env, capsys):
    assert main(["rag-eval", "--corpus", str(CORPUS), "--provider", "fake"]) == 0
    out = capsys.readouterr().out
    assert "Report:" in out and "## Per question" not in out  # the summary only
    assert list((isolated_env / "data" / "bench" / "reports").glob("rag-*.md"))


def test_kb_eval_writes_a_report(isolated_env, capsys):
    assert main(["kb-eval", "--corpus", str(CORPUS), "--embedding", "fake"]) in (0, 1)
    assert "Report:" in capsys.readouterr().out
    assert list((isolated_env / "data" / "bench" / "reports").glob("kb-*.json"))


def test_bench_scores_an_engine_against_the_reference(isolated_env, mono_wav, capsys):
    reference = isolated_env / "reference.txt"
    reference.write_text("раз два три", encoding="utf-8")
    args = ["bench", "--audio", str(mono_wav), "--reference", str(reference)]
    glossary = Path(__file__).parents[1] / "bench" / "glossary.toml"
    assert main([*args, "--engines", "fake", "--glossary", str(glossary), "--no-stream"]) == 0
    out = capsys.readouterr().out
    assert "fake" in out and "Report:" in out


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_live_feed_says_when_no_server_listens(mono_wav, capsys):
    with socket.socket() as s:  # a port that was free a moment ago: nobody listens there
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"ws://127.0.0.1:{port}/api/live/agent"
    assert main(["live-feed", str(mono_wav), "--server", url, "--fast"]) == 1
    assert "is `mc serve` running?" in capsys.readouterr().err


def test_folders_watch_prints_a_pass_and_stops_on_ctrl_c(isolated_env, monkeypatch, capsys):
    root = make_office_folder(isolated_env / "Work")
    assert main(["folders", "add", str(root), "--no-sync"]) == 0
    printed = []
    real_print, real_sleep = cli_folders._print_report, time.sleep
    monkeypatch.setattr(cli_folders, "_print_report", lambda r: printed.append(r) or real_print(r))
    deadline = time.monotonic() + 30

    pressed = []

    def sleep(seconds):  # one Ctrl-C, in the command's loop: not in the watcher's thread
        if threading.current_thread() is threading.main_thread() and not pressed:
            if printed or time.monotonic() > deadline:
                pressed.append(True)
                raise KeyboardInterrupt
            seconds = min(seconds, 0.05)
        return real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
    assert main(["folders", "watch"]) == 0
    out = capsys.readouterr().out
    assert printed and printed[0].added == 4
    assert "Watching connected folders" in out and "stopping…" in out
