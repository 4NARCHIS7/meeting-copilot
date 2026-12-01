import socket

import pytest
from fastapi.testclient import TestClient

from meeting_copilot.api import create_app
from meeting_copilot.cli import main
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db


def test_healthz(isolated_env):
    client = TestClient(create_app(load_settings(data_dir=isolated_env / "data")))
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["mode"] == "local"
    assert body["schema_version"] >= 1


def test_cli_transcribe_stores_meeting(monkeypatch, stereo_wav, capsys):
    monkeypatch.setenv("MC_STT_ENGINE", "fake")
    assert main(["transcribe", str(stereo_wav), "--split-stereo", "--title", "Демо"]) == 0
    out = capsys.readouterr().out
    assert "] Я: " in out and "] Собеседник: " in out and "Saved meeting #1" in out
    conn = open_db("data/meeting_copilot.sqlite3")
    assert conn.execute("SELECT title FROM meetings").fetchone()[0] == "Демо"


def test_cli_no_save_leaves_no_database(monkeypatch, mono_wav, isolated_env):
    monkeypatch.setenv("MC_STT_ENGINE", "fake")
    assert main(["transcribe", str(mono_wav), "--no-save"]) == 0
    assert not (isolated_env / "data").exists()


def test_cli_reports_config_errors(monkeypatch, capsys):
    monkeypatch.setenv("MC_UNKNOWN", "1")
    assert main(["db-init"]) == 2
    assert "MC_UNKNOWN" in capsys.readouterr().err


def test_cli_reports_bad_audio(monkeypatch, isolated_env, capsys):
    monkeypatch.setenv("MC_STT_ENGINE", "fake")
    bad = isolated_env / "bad.wav"
    bad.write_bytes(b"nope")
    assert main(["transcribe", str(bad)]) == 1
    assert "cannot decode" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore:A test tried to use socket")
def test_network_is_blocked_in_tests():
    # Guards the guard: if pytest-socket stops working, tests could silently call real APIs.
    with pytest.raises(Exception, match=r"(?i)socket"):
        socket.create_connection(("example.com", 80), timeout=1)
