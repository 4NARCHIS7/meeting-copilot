import socket
import sys
import threading

import httpx2
import pytest
from fastapi.testclient import TestClient

from meeting_copilot.api import create_app
from meeting_copilot.cli import main
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db


def test_healthz(isolated_env):
    client = TestClient(
        create_app(load_settings(data_dir=isolated_env / "data")), base_url="http://127.0.0.1"
    )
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


@pytest.mark.parametrize("engine", ["whisper-mlx", "nemotron-mlx"])
def test_cli_explains_that_mlx_engines_need_apple_silicon(monkeypatch, mono_wav, capsys, engine):
    for name in ("mlx", "mlx.core", "mlx_whisper", "mlx_audio", "mlx_audio.stt"):
        monkeypatch.setitem(sys.modules, name, None)  # as on Linux: the import fails
    monkeypatch.setenv("MC_STT_ENGINE", engine)
    assert main(["transcribe", str(mono_wav), "--no-save"]) == 1
    err = capsys.readouterr().err
    assert f"Error: {engine} runs only on Apple Silicon" in err
    assert "MC_STT_ENGINE=fake" in err


def test_cli_explains_a_failed_search_model_download(monkeypatch, isolated_env, capsys):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise httpx2.ConnectError("403 Forbidden")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    monkeypatch.setenv("MC_EMBEDDING_MODEL", "e5-small")
    assert main(["search", "релиз"]) == 1
    err = capsys.readouterr().err
    assert "Error: cannot get the search model intfloat/multilingual-e5-small" in err
    assert "ConnectError" in err and "MC_EMBEDDING_MODEL=fake" in err


@pytest.mark.filterwarnings("ignore:A test tried to use socket")
def test_network_is_blocked_in_tests():
    # Guards the guard: if pytest-socket stops working, tests could silently call real APIs.
    with pytest.raises(Exception, match=r"(?i)socket"):
        socket.create_connection(("example.com", 80), timeout=1)


def test_cli_transcribe_also_indexes_the_meeting(monkeypatch, stereo_wav, capsys):
    monkeypatch.setenv("MC_STT_ENGINE", "fake")
    assert main(["transcribe", str(stereo_wav), "--split-stereo"]) == 0
    assert "search chunks" in capsys.readouterr().out
    conn = open_db("data/meeting_copilot.sqlite3")
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] >= 1


def test_cli_knowledge_base_round_trip(tmp_path, capsys):
    from pathlib import Path

    from meeting_copilot.extract import ocr

    corpus = Path(__file__).parents[1] / "bench" / "kb"
    # Without text recognition (Linux CI) the two scans are reported as skipped.
    assert main(["ingest", str(corpus / "docs")]) == (0 if ocr.installed() else 1)
    if not ocr.installed():
        assert "dashboard.png" in capsys.readouterr().err
    assert main(["import-transcript", str(corpus / "meetings" / "2026-11-24_retro.md")]) == 0
    capsys.readouterr()
    assert main(["search", "откат helm rollback", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "1. architecture.md" in out and "fts #" in out
    assert main(["ingest", str(corpus / "docs" / "architecture.md")]) == 0
    assert "unchanged" in capsys.readouterr().out
    assert main(["reindex", "--meeting", "1"]) == 0
    assert main(["reindex", "--all"]) == 0
    assert "re-indexed 1 meetings" in capsys.readouterr().out


def test_cli_ingest_reports_rejected_files(tmp_path, capsys):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7 broken")
    assert main(["ingest", str(bad)]) == 1
    assert "cannot read PDF" in capsys.readouterr().err


DEMO_ENV = {
    "MC_MODE": "demo",
    "MC_DEMO_SECRET": "s" * 40,
    "MC_LLM_PROVIDER": "openrouter",
    "MC_OPENROUTER_API_KEY": "or-key",
}


@pytest.fixture
def no_server(monkeypatch):
    """`mc serve` without the server: records whether it would have started."""
    import uvicorn

    import meeting_copilot.api

    started: list = []
    monkeypatch.setattr(meeting_copilot.api, "create_app", lambda settings, **kw: "app")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.append(app))
    return started


def test_local_serve_loads_the_voice_model_ahead_of_the_first_call(monkeypatch, isolated_env):
    import uvicorn

    from meeting_copilot.api.context import Models

    loaded = threading.Event()
    monkeypatch.setattr(Models, "speakers", lambda self: loaded.set())
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setenv("MC_LLM_PROVIDER", "fake")
    assert main(["serve"]) == 0
    assert not loaded.is_set()  # turned off (conftest)
    monkeypatch.setenv("MC_SPEAKERS", "true")
    assert main(["serve"]) == 0
    assert loaded.wait(5)


def test_demo_starts_only_with_a_model_whose_price_is_known(monkeypatch, no_server, capsys):
    for key, value in DEMO_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MC_LLM_MODEL", "some-vendor/unpriced-model")
    assert main(["serve"]) == 2  # the daily budget could not apply to it
    assert "no known price" in capsys.readouterr().err and no_server == []
    monkeypatch.delenv("MC_LLM_MODEL")  # default: Haiku 5.5, built-in price
    assert main(["serve"]) == 0 and no_server == ["app"]


def test_demo_with_a_custom_price_or_a_free_model_starts(monkeypatch, no_server):
    for key, value in DEMO_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MC_LLM_MODEL", "some-vendor/unpriced-model")
    monkeypatch.setenv("MC_LLM_PRICE_INPUT_PER_MTOK", "1")
    monkeypatch.setenv("MC_LLM_PRICE_OUTPUT_PER_MTOK", "5")
    assert main(["serve"]) == 0
    monkeypatch.setenv("MC_LLM_PROVIDER", "fake")
    assert main(["serve"]) == 0 and len(no_server) == 2


def test_local_serve_warns_when_the_budget_cannot_cap_the_model(monkeypatch, no_server, capsys):
    """C3: a local server still starts, but says that the model's cost goes uncounted."""
    monkeypatch.setenv("MC_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("MC_OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("MC_LLM_MODEL", "some-vendor/unpriced-model")
    monkeypatch.setenv("MC_FOLDERS_WATCH", "false")
    assert main(["serve"]) == 0 and no_server == ["app"]
    err = capsys.readouterr().err
    assert "no known price" in err and "MC_LLM_PRICE_INPUT_PER_MTOK" in err
    monkeypatch.delenv("MC_LLM_MODEL")  # Haiku 5.5: priced, nothing to say
    assert main(["serve"]) == 0 and "no known price" not in capsys.readouterr().err


def test_demo_without_a_key_stops_before_serving(monkeypatch, no_server, capsys):
    for key, value in DEMO_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("MC_OPENROUTER_API_KEY")
    assert main(["serve"]) == 1
    assert "MC_OPENROUTER_API_KEY" in capsys.readouterr().err and no_server == []


def test_demo_with_claude_and_no_key_stops_before_serving(
    monkeypatch, no_server, capsys, no_anthropic_credentials
):
    """Security audit F10: Claude used to start without a key and fail on every question."""
    for key, value in DEMO_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MC_LLM_PROVIDER", "claude")
    assert main(["serve"]) == 1
    assert "MC_CLAUDE_API_KEY" in capsys.readouterr().err and no_server == []
