from pathlib import Path

import pytest

from meeting_copilot.config import (
    ConfigError,
    Mode,
    STTEngineName,
    allowed_env_names,
    load_settings,
)


def test_defaults_are_local_and_loopback():
    s = load_settings()
    assert s.mode is Mode.LOCAL
    assert s.api_host == "127.0.0.1"
    assert s.db_path == Path("data") / "meeting_copilot.sqlite3"


def test_default_speech_engine_is_gigaam(monkeypatch):
    # ADR 0009: GigaAM-v4 replaced Whisper as the default on 2026-12-16.
    monkeypatch.delenv("MC_STT_ENGINE", raising=False)
    assert load_settings().stt_engine is STTEngineName.GIGAAM


def test_known_env_variables_are_read(monkeypatch):
    monkeypatch.setenv("MC_STT_ENGINE", "fake")
    monkeypatch.setenv("MC_API_PORT", "9000")
    s = load_settings()
    assert s.stt_engine is STTEngineName.FAKE
    assert s.api_port == 9000


def test_unknown_env_variable_is_rejected(monkeypatch):
    monkeypatch.setenv("MC_STT_ENGIN", "fake")  # typo
    with pytest.raises(ConfigError, match="MC_STT_ENGIN"):
        load_settings()


def test_unknown_key_in_dotenv_is_rejected(isolated_env):
    (isolated_env / ".env").write_text("MC_MODE=local\nMC_SECRET_THING=1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings()


def test_dotenv_values_are_used(isolated_env):
    (isolated_env / ".env").write_text("MC_STT_ENGINE=fake\n", encoding="utf-8")
    assert load_settings().stt_engine is STTEngineName.FAKE


def test_variables_without_prefix_are_ignored(monkeypatch):
    monkeypatch.setenv("HOME_GROWN_SETTING", "x")
    load_settings()


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "example.com"])
def test_local_mode_refuses_network_bind(monkeypatch, host):
    monkeypatch.setenv("MC_API_HOST", host)
    with pytest.raises(ConfigError, match="loopback"):
        load_settings()


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_local_mode_accepts_loopback(monkeypatch, host):
    monkeypatch.setenv("MC_API_HOST", host)
    assert load_settings().api_host == host


def test_demo_mode_may_bind_all_interfaces(monkeypatch):
    monkeypatch.setenv("MC_MODE", "demo")
    monkeypatch.setenv("MC_API_HOST", "0.0.0.0")
    monkeypatch.setenv("MC_DEMO_SECRET", "x" * 32)
    assert load_settings().mode is Mode.DEMO


@pytest.mark.parametrize("secret", [None, "short"])
def test_demo_mode_needs_a_long_secret(monkeypatch, secret):
    monkeypatch.setenv("MC_MODE", "demo")
    if secret:
        monkeypatch.setenv("MC_DEMO_SECRET", secret)
    with pytest.raises(ConfigError, match="MC_DEMO_SECRET"):
        load_settings()


@pytest.mark.parametrize(
    ("name", "value"),
    [("MC_STT_ENGINE", "gpt"), ("MC_API_PORT", "70000"), ("MC_STT_LANGUAGE", "russian")],
)
def test_invalid_values_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError):
        load_settings()


def test_env_example_lists_exactly_the_allowed_variables():
    example = Path(__file__).parents[1] / ".env.example"
    names = {
        line.split("=", 1)[0]
        for line in example.read_text(encoding="utf-8").splitlines()
        if line.startswith("MC_")
    }
    assert names == set(allowed_env_names())
