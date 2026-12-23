"""`mc live-feed`: a recording played into the agent endpoint as a live call. The same
synthetic audio and scripted engine as test_agent_api.py."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_agent_api import (
    AGENT,
    LOOPBACK,
    TEXTS,
    URL,
    Server,
    call_audio,
    local,
    offline,
    wins,
)

from meeting_copilot.audio import Channel, Track
from meeting_copilot.capture.feed import FeedError, feed_tracks
from meeting_copilot.capture.protocol import AGENT_PATH
from meeting_copilot.cli import main
from meeting_copilot.pinned import PinnedModel


class StarletteLink:
    """Starlette's test WebSocket as a ``feed.Link``."""

    def __init__(self, ws):
        self.ws = ws

    def send(self, message):
        if isinstance(message, bytes):
            self.ws.send_bytes(message)
        else:
            self.ws.send_text(message)

    def recv(self) -> str:
        return self.ws.receive_text()


def test_feed_tracks_plays_a_recording_as_a_call(isolated_env):
    _, app = local(isolated_env)
    tracks = [Track(Channel.ME, call_audio(0.3)), Track(Channel.THEM, call_audio(0.5, 40))]
    pauses: list[float] = []
    now = [0.0]

    def sleep(seconds: float) -> None:
        pauses.append(seconds)
        now[0] += seconds

    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        saved = feed_tracks(StarletteLink(ws), tracks, speed=2.0, sleep=sleep, clock=lambda: now[0])
    assert saved["segments"] == 2
    assert len(pauses) == 24  # 2.4 s in 100 ms frames
    assert pauses == [pytest.approx(0.05)] * 24  # paced at twice real time


def test_feed_tracks_reports_the_servers_error(isolated_env, monkeypatch):
    monkeypatch.setattr(PinnedModel, "_download", offline)
    _, app = local(isolated_env, detector=None)
    client = TestClient(app, client=LOOPBACK)
    with (
        client.websocket_connect(URL, headers=dict(AGENT)) as ws,
        pytest.raises(FeedError, match="Silero"),
    ):
        feed_tracks(StarletteLink(ws), [Track(Channel.MIXED, wins(10))], speed=None)


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_live_feed_over_a_real_socket(isolated_env, capsys):
    from conftest import write_wav

    settings, app = local(isolated_env)
    left = np.concatenate([call_audio(0.3), wins(40)])
    right = np.concatenate([wins(40), call_audio(0.5)])
    wav = write_wav(isolated_env / "call.wav", [left, right], 16_000)
    (isolated_env / "ref.txt").write_text(f"{TEXTS[0.3]} {TEXTS[0.5]}", encoding="utf-8")
    with Server(app, settings) as address:
        code = main(
            [
                "live-feed",
                str(wav),
                "--split-stereo",
                "--fast",
                "--no-summary",
                "--server",
                f"ws://{address}{AGENT_PATH}",
                "--reference",
                str(isolated_env / "ref.txt"),
            ]
        )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Saved meeting #1: 2 segments" in out and "WER against ref.txt: 0.0%" in out
    assert "Latency from end of speech" in out
    assert "Finals transcribed during the pause before them: " in out
    assert "Speech engine: " in out and "After the stop: last phrases " in out
    assert "Audio intake behind real time" not in out  # --fast: it never is


def test_live_feed_refuses_a_bad_speed(isolated_env, capsys):
    assert main(["live-feed", "x.wav", "--speed", "0"]) == 1
    assert "--speed must be above 0" in capsys.readouterr().err


def test_live_feed_in_real_time_says_how_far_the_server_fell_behind(
    isolated_env, monkeypatch, capsys
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import websockets.sync.client
    from conftest import write_wav

    from meeting_copilot.capture import feed

    wav = write_wav(isolated_env / "call.wav", [wins(10)], 16_000)
    saved = {
        "meeting_id": None,
        "segments": 0,
        "duration_s": 0.3,
        "stats": {
            "finals": 0,
            "drafts": 0,
            "echoes_dropped": 0,
            "failures": 0,
            "latency_p50_s": None,
        },
        "timing": {
            "intake_behind_max_s": 0.4,
            "intake_behind_at_stop_s": 0.1,
            "last_phrases_s": 1.2,
            "summary_s": 0.0,
            "save_s": 0.3,
        },
    }
    monkeypatch.setattr(
        websockets.sync.client, "connect", lambda *a, **k: nullcontext(SimpleNamespace(send=None))
    )
    monkeypatch.setattr(feed, "feed_tracks", lambda *a, **k: saved)
    assert main(["live-feed", str(wav), "--no-summary"]) == 0
    out = capsys.readouterr().out
    assert "Audio intake behind real time: max 0.40 s, at the stop 0.10 s" in out
    assert "After the stop: last phrases 1.2 s, saving 0.3 s, summary 0.0 s" in out
