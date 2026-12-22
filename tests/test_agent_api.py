"""The Mac agent's WebSocket endpoint: a whole call on a fake audio stream, every refusal,
and the demo, where the route must not exist at all.

The audio is synthetic: each phrase is a constant level, an energy VAD finds it and a
scripted engine turns the level back into text, so the saved meeting can be checked
exactly. No model, no microphone; the last tests run a real uvicorn on loopback.
`mc live-feed`, the client side, is tested in test_live_feed.py."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect
from test_demo_api import demo_settings

from meeting_copilot.api import agent, context, create_app
from meeting_copilot.audio import Channel
from meeting_copilot.capture.protocol import AGENT_PATH, StartMessage, encode_frame
from meeting_copilot.capture.server import AgentCall
from meeting_copilot.capture.vad import WINDOW, EnergyVAD
from meeting_copilot.cli import server_options
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.live import LiveHub
from meeting_copilot.pinned import PinnedModel
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import MeetingSummary, stored_summary
from meeting_copilot.stt.base import Segment, STTEngine, mlx_missing
from meeting_copilot.transcripts import load_segments

URL = f"ws://127.0.0.1{AGENT_PATH}"
# Starlette's test client adds the handshake headers to the dict it is given: copy it.
AGENT = {"X-MC-Client": "agent"}
LOOPBACK = ("127.0.0.1", 50000)
SUMMARY = "САММАРИ:\n- Обсудили релиз.\nРЕШЕНИЯ:\n- нет\nЗАДАЧИ:\n- нет\n"
TEXTS = {0.3: "релиз переносим на пятницу", 0.5: "хорошо, предупрежу кубернетис команду"}


class LevelSTT(STTEngine):
    name = "level"
    supports_prompt = False

    def __init__(self, texts: dict[float, str] | None = None):
        self.texts = TEXTS if texts is None else texts
        self.loaded = 0

    def load(self) -> None:
        self.loaded += 1

    def transcribe(self, samples, *, language, prompt=None, timestamps=True):
        level = round(float(np.max(np.abs(samples))), 2) if len(samples) else 0.0
        text = self.texts.get(level, "")
        return [Segment(0.0, len(samples) / 16_000, text)] if text else []


def wins(n: int, value: float = 0.0) -> np.ndarray:
    return np.full(n * WINDOW, value, dtype=np.float32)


def call_audio(level: float, start: int = 10) -> np.ndarray:
    """2.4 s: silence, one second of "speech" from window ``start``, silence."""
    return np.concatenate([wins(start), wins(31, level), wins(75 - start - 31)])


def frames(channel: Channel, audio: np.ndarray, size: int = 1600) -> list[bytes]:
    return [encode_frame(channel, audio[i : i + size]) for i in range(0, len(audio), size)]


def local(root: Path, *, stt=None, llm=None, detector="energy", **overrides):
    settings = load_settings(data_dir=root / "data", llm_provider="fake", **overrides)
    app = create_app(
        settings,
        embedder=FakeEmbedder(),
        llm=llm or FakeLLM(script=[SUMMARY] * 5),
        stt=stt or LevelSTT(),
        vad=EnergyVAD() if detector == "energy" else detector,
    )
    return settings, app


def start(ws, channels=("me", "them"), summarize=False, title="Планёрка") -> dict:
    ws.send_text(
        json.dumps(
            {"type": "start", "title": title, "channels": list(channels), "summarize": summarize}
        )
    )
    return ws.receive_json()


def stop(ws) -> dict:
    ws.send_text(json.dumps({"type": "stop"}))
    return ws.receive_json()


# --------------------------------------------------------------------------- the call


def test_a_call_from_the_agent_is_saved_as_a_live_meeting(isolated_env):
    settings, app = local(isolated_env)
    client = TestClient(app, client=LOOPBACK)
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:
        started = start(ws)
        assert started["type"] == "started" and started["vad"] == "energy"
        assert started["stt"] == "level"
        session = app.state.hub.get(started["session"])
        assert (session.source, session.title, session.state) == ("agent", "Планёрка", "live")
        for me, them in zip(
            frames(Channel.ME, call_audio(0.3)),
            frames(Channel.THEM, call_audio(0.5, start=40)),
            strict=True,
        ):
            ws.send_bytes(me)
            ws.send_bytes(them)
        saved = stop(ws)

    assert saved["type"] == "saved" and saved["segments"] == 2
    assert saved["duration_s"] == pytest.approx(2.4, abs=0.1)
    assert saved["stats"]["finals"] == 2 and saved["stats"]["failures"] == 0
    assert saved["stats"]["engine_passes"] >= 2
    assert set(saved["timing"]) == {
        "intake_behind_max_s",
        "intake_behind_at_stop_s",
        "last_phrases_s",
        "summary_s",
        "save_s",
    }
    assert all(v >= 0 for v in saved["timing"].values())
    conn = open_db(settings.db_path)
    row = conn.execute("SELECT * FROM meetings WHERE id = ?", (saved["meeting_id"],)).fetchone()
    assert (row["source"], row["title"], row["stt_engine"]) == ("live", "Планёрка", "level")
    assert [(s.channel, s.text) for s in load_segments(conn, saved["meeting_id"])] == [
        (Channel.ME, "релиз переносим на пятницу"),
        (Channel.THEM, "хорошо, предупрежу кубернетис команду"),
    ]
    chunks = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE meeting_id = ?", (saved["meeting_id"],)
    ).fetchone()[0]
    assert chunks > 0  # searchable at once
    assert session.state == "ended" and session.meeting_id == saved["meeting_id"]
    kinds = [(e.type, e.data.get("source") or e.data.get("state")) for e in session.events]
    assert kinds[0] == ("status", "agent") and kinds[-1] == ("status", "ended")
    # The Live screen links the finished call to its meeting.
    assert session.events[-1].data == {"state": "ended", "meeting_id": saved["meeting_id"]}
    # Only text was kept: no audio file anywhere in the data folder.
    assert not [p for p in settings.data_dir.rglob("*") if p.suffix in {".wav", ".pcm", ".raw"}]
    assert app.state.agent_call is not None and not app.state.agent_call.session.running


def test_the_call_measures_how_far_its_audio_intake_fell_behind_real_time(isolated_env):
    settings, _ = local(isolated_env)
    now = [100.0]
    call = AgentCall(
        LiveHub(),
        StartMessage(type="start", channels=["me"], summarize=False),
        engine=LevelSTT(),
        vad=EnergyVAD(),
        glossary=Glossary([]),
        settings=settings,
        llm_factory=None,
        clock=lambda: now[0],
    )
    tenth = np.zeros(1600, dtype=np.float32)  # 0.1 s
    for i in range(10):  # on time
        now[0] = 100.0 + i * 0.1
        call.feed(Channel.ME, tenth)
    now[0] = 101.0 + 1.5  # the next 0.1 s is taken in 1.5 s late
    call.feed(Channel.ME, tenth)
    call.feed(Channel.ME, tenth)  # catching up
    saved = call.finish(settings.db_path, FakeEmbedder)
    assert saved["timing"]["intake_behind_max_s"] == pytest.approx(1.5)
    assert saved["timing"]["intake_behind_at_stop_s"] == pytest.approx(1.4)
    assert saved["timing"]["last_phrases_s"] == 0  # the clock stood still


def test_a_call_the_database_refuses_is_kept_as_a_file_to_import(isolated_env, monkeypatch):
    """The transcript lives only in memory until it is saved: if the database refuses it,
    it goes to data/unsaved in the format mc import-transcript reads, and both the agent
    and the Live screen are told where."""
    from meeting_copilot.capture import server
    from meeting_copilot.transcripts import parse_transcript

    def refuse(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(server, "save_meeting", refuse)
    settings, app = local(isolated_env)
    client = TestClient(app, client=LOOPBACK)
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:
        session = app.state.hub.get(start(ws)["session"])
        for me in frames(Channel.ME, call_audio(0.3)):
            ws.send_bytes(me)
        ws.send_text(json.dumps({"type": "stop"}))
        error, saved = ws.receive_json(), ws.receive_json()

    (kept,) = (settings.data_dir / "unsaved").iterdir()
    assert error["type"] == "error" and str(kept) in error["message"]
    assert saved["type"] == "saved" and saved["meeting_id"] is None and saved["segments"] == 1
    parsed = parse_transcript(kept.read_text(encoding="utf-8"), default_title="?")
    assert parsed.title == "Планёрка"
    assert [(s.channel, s.text) for s in parsed.segments] == [
        (Channel.ME, "релиз переносим на пятницу")
    ]
    notices = [e.data for e in session.events if e.type == "notice"]
    assert notices[-1] == {"level": "error", "message": error["message"]}
    assert session.state == "ended"


def test_the_rolling_summary_is_kept_with_the_meeting(isolated_env):
    settings, app = local(isolated_env)
    client = TestClient(app, client=LOOPBACK)
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["mixed"], summarize=True)
        for frame in frames(Channel.MIXED, call_audio(0.3)):
            ws.send_bytes(frame)
        saved = stop(ws)
    stored = (
        open_db(settings.db_path)
        .execute(
            "SELECT content FROM meeting_summaries WHERE meeting_id = ?", (saved["meeting_id"],)
        )
        .fetchone()
    )
    assert stored is not None and "Обсудили релиз" in stored[0]


class WaitingLLM(FakeLLM):
    """Answers only when told to: a slow provider."""

    def __init__(self, script):
        super().__init__(script=script)
        self.asked, self.answer = threading.Event(), threading.Event()

    def stream(self, request):
        self.asked.set()
        assert self.answer.wait(10)
        yield from super().stream(request)


def test_the_call_is_saved_before_its_final_summary_is_written(isolated_env):
    """The final summary may take minutes: a server that dies meanwhile must not take the
    transcript with it."""
    llm = WaitingLLM([SUMMARY])
    settings, app = local(isolated_env, llm=llm)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        session = app.state.hub.get(start(ws, channels=["me"], summarize=True)["session"])
        for frame in frames(Channel.ME, call_audio(0.3)):
            ws.send_bytes(frame)
        ws.send_text(json.dumps({"type": "stop"}))
        assert llm.asked.wait(10)
        conn = open_db(settings.db_path)
        (meeting_id,) = conn.execute("SELECT id FROM meetings").fetchone()
        assert [s.text for s in load_segments(conn, meeting_id)] == [TEXTS[0.3]]
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0  # searchable
        assert stored_summary(conn, meeting_id) is None and session.state == "live"
        llm.answer.set()
        assert ws.receive_json()["meeting_id"] == meeting_id
    assert stored_summary(conn, meeting_id).points == ["Обсудили релиз."]
    assert conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0] == 1


def test_the_summary_so_far_is_saved_with_the_call(isolated_env):
    """The provider fails at the end of the call: the summary the call had is kept."""

    def down():
        raise LLMError("provider is down")

    settings, _ = local(isolated_env)
    call = AgentCall(
        LiveHub(),
        StartMessage(type="start", channels=["me"], summarize=True),
        engine=LevelSTT(),
        vad=EnergyVAD(),
        glossary=Glossary([]),
        settings=settings,
        llm_factory=down,
    )
    call.session.summary = MeetingSummary(points=["Начало звонка"])
    call.feed(Channel.ME, call_audio(0.3))
    saved = call.finish(settings.db_path, FakeEmbedder)
    kept = stored_summary(open_db(settings.db_path), saved["meeting_id"])
    assert kept is not None and kept.points == ["Начало звонка"]


def test_an_evening_call_keeps_the_date_it_began_on(isolated_env, monkeypatch):
    """19:30 west of Greenwich is already tomorrow in UTC, and a call may end after
    midnight: its date, wherever only a date is shown, is the user's day when it began."""
    from meeting_copilot.capture import server

    settings, app = local(isolated_env)
    began = datetime(2026, 12, 21, 19, 30, tzinfo=timezone(timedelta(hours=-6)))
    monkeypatch.setattr(server, "local_now", lambda: began)
    client = TestClient(app, client=LOOPBACK, base_url="http://127.0.0.1")
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"], title="")
        for frame in frames(Channel.ME, call_audio(0.3)):
            ws.send_bytes(frame)
        meeting_id = stop(ws)["meeting_id"]
    meeting = client.get(f"/api/meetings/{meeting_id}").json()["meeting"]
    assert meeting["title"] == "Звонок 21.12.2026 19:30"
    assert meeting["started_at"] == "2026-12-21T19:30:00-06:00"
    assert "\ndate: 2026-12-21\n" in client.get(f"/api/meetings/{meeting_id}/export").text
    context = open_db(settings.db_path).execute("SELECT search_text FROM chunks").fetchone()[0]
    assert "(2026-12-21)" in context


def test_a_call_with_no_speech_saves_nothing(isolated_env):
    settings, app = local(isolated_env)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"])
        for frame in frames(Channel.ME, wins(100)):
            ws.send_bytes(frame)
        saved = stop(ws)
    assert (saved["meeting_id"], saved["segments"]) == (None, 0)
    assert open_db(settings.db_path).execute("SELECT COUNT(*) FROM meetings").fetchone()[0] == 0


def test_a_silent_microphone_is_shown_on_the_live_screen_during_the_call(isolated_env):
    """With AirPods as the input the agent once sent nothing usable for "me": the user's
    side was lost and nobody knew until the call was over."""
    _, app = local(isolated_env)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        session = app.state.hub.get(start(ws)["session"])
        quiet = np.zeros(11 * 16_000, dtype=np.float32)
        for me, them in zip(frames(Channel.ME, quiet), frames(Channel.THEM, quiet), strict=True):
            ws.send_bytes(me)
            ws.send_bytes(them)
        stop(ws)  # the server has taken every frame by its answer
    notices = [e for e in session.events if e.type == "notice"]
    assert len(notices) == 1 and notices[0].data["level"] == "warning"
    assert notices[0].data["message"].startswith("Микрофон («Я») присылает полную тишину")
    # said while the call was on, not after it
    assert notices[0].id < next(e.id for e in session.events if e.data.get("state") == "ended")


def test_the_call_is_saved_when_the_agent_vanishes(isolated_env):
    settings, app = local(isolated_env)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        session = app.state.hub.get(start(ws, channels=["me"])["session"])
        for frame in frames(Channel.ME, call_audio(0.3)):
            ws.send_bytes(frame)
    # The connection closed without a stop: the server still finishes and saves the call.
    deadline = time.monotonic() + 5
    while session.state != "ended" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.state == "ended" and session.meeting_id is not None
    conn = open_db(settings.db_path)
    assert [s.text for s in load_segments(conn, session.meeting_id)] == [TEXTS[0.3]]


def wait_resumed(folders, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while folders.paused and time.monotonic() < deadline:
        time.sleep(0.01)


def test_folder_passes_wait_while_a_call_is_recorded(isolated_env):
    """Parsing, OCR and embeddings would compete with the transcription for the CPU."""
    _, app = local(isolated_env)
    folders = app.state.folders
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"])
        assert folders.paused
        assert stop(ws)["type"] == "saved"
    assert not folders.paused
    # The agent vanished mid-call: the passes come back all the same.
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"])
        assert folders.paused
    wait_resumed(folders)
    assert not folders.paused


def test_folder_passes_come_back_even_if_saving_the_call_breaks(isolated_env, monkeypatch):
    _, app = local(isolated_env)
    folders = app.state.folders

    def broken(self, db_path, embedder):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(AgentCall, "finish", broken)
    paused_during = []

    def call() -> None:
        with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
            start(ws, channels=["me"])
            paused_during.append(folders.paused)
            stop(ws)

    with pytest.raises(RuntimeError, match="disk gone"):
        call()
    wait_resumed(folders)
    assert paused_during == [True]
    assert not folders.paused and not app.state.agent_busy


def test_stop_on_the_live_screen_ends_the_call(isolated_env):
    _, app = local(isolated_env)
    client = TestClient(app, client=LOOPBACK, base_url="http://127.0.0.1")
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:
        session_id = start(ws, channels=["me"])["session"]
        r = client.post(f"/api/live/{session_id}/stop", headers={"X-MC-Client": "web"})
        assert r.status_code == 200
        ws.send_bytes(encode_frame(Channel.ME, wins(1)))  # the next frame notices the stop
        assert ws.receive_json()["type"] == "saved"
    assert app.state.hub.get(session_id).state == "ended"


def test_one_agent_call_at_a_time(isolated_env):
    _, app = local(isolated_env)
    client = TestClient(app, client=LOOPBACK)
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"])
        with (
            pytest.raises(WebSocketDenialResponse) as refused,
            client.websocket_connect(URL, headers=dict(AGENT)),
        ):
            pass
        assert refused.value.status_code == 409
        stop(ws)
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:  # free again
        assert start(ws, channels=["me"])["type"] == "started"
        stop(ws)


def test_a_second_agent_is_refused_while_the_first_loads_its_models(isolated_env):
    class SlowToLoad(LevelSTT):
        def __init__(self):
            super().__init__()
            self.loading, self.release = threading.Event(), threading.Event()

        def load(self) -> None:
            self.loading.set()
            assert self.release.wait(5)

    engine = SlowToLoad()
    _, app = local(isolated_env, stt=engine)
    client = TestClient(app, client=LOOPBACK)
    with client.websocket_connect(URL, headers=dict(AGENT)) as ws:
        ws.send_text(json.dumps({"type": "start", "channels": ["me"], "summarize": False}))
        assert engine.loading.wait(5)  # no session yet: the first call is loading Whisper
        with (
            pytest.raises(WebSocketDenialResponse) as refused,
            client.websocket_connect(URL, headers=dict(AGENT)),
        ):
            pass
        assert refused.value.status_code == 409
        engine.release.set()
        assert ws.receive_json()["type"] == "started"
        stop(ws)
    assert len(app.state.hub.list()) == 1


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("url", "headers", "client_addr", "detail"),
    [
        # Every browser sends an Origin on a WebSocket handshake, even to its own server.
        (URL, AGENT | {"Origin": "http://127.0.0.1:8765"}, LOOPBACK, "Веб-страницам"),
        (URL, AGENT | {"Origin": "https://evil.example"}, LOOPBACK, "Веб-страницам"),
        (URL, {}, LOOPBACK, "x-mc-client"),
        (URL, {"X-MC-Client": "web"}, LOOPBACK, "x-mc-client"),
        # DNS rebinding: a loopback address under a foreign name.
        (f"ws://evil.example{AGENT_PATH}", dict(AGENT), LOOPBACK, "Host"),
        (URL, dict(AGENT), ("192.168.1.20", 50000), "только с этого компьютера"),
        (URL, dict(AGENT), ("testclient", 50000), "только с этого компьютера"),
    ],
    ids=["own-origin", "foreign-origin", "no-client", "web-client", "rebinding", "lan", "name"],
)
def test_anything_but_the_local_agent_is_refused(isolated_env, url, headers, client_addr, detail):
    _, app = local(isolated_env)
    client = TestClient(app, client=client_addr)
    with (
        pytest.raises(WebSocketDenialResponse) as refused,
        client.websocket_connect(url, headers=headers),
    ):
        pass
    assert refused.value.status_code == 403
    assert detail in refused.value.json()["detail"]
    assert app.state.hub.list() == []  # refused before anything started


def test_ipv4_mapped_loopback_is_loopback():
    assert context.is_loopback_ip("::ffff:127.0.0.1") and context.is_loopback_ip("::1")
    assert not context.is_loopback_ip("::ffff:10.0.0.1")
    assert not context.is_loopback_ip("localhost")


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ({"type": "start", "channels": []}, "Неверное сообщение start: channels"),
        ({"type": "start", "channels": ["me", "me"]}, "channels must not repeat"),
        ({"type": "start", "channels": ["left"]}, "Неверное сообщение start: channels.0"),
        (
            {"type": "start", "channels": ["me"], "protocol": 2},
            "Неверное сообщение start: protocol",
        ),
        ({"type": "start", "channels": ["me"], "extra": 1}, "Неверное сообщение start: extra"),
        ({"type": "hello"}, "Неверное сообщение start: type"),
    ],
)
def test_a_bad_start_message_is_an_error(isolated_env, message, error):
    _, app = local(isolated_env)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        ws.send_text(json.dumps(message))
        reply = ws.receive_json()
        assert reply["type"] == "error" and error in reply["message"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert app.state.hub.list() == []


def test_no_start_message_in_time_is_an_error(isolated_env, monkeypatch):
    monkeypatch.setattr(agent, "AGENT_START_TIMEOUT_S", 0.05)
    _, app = local(isolated_env)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        assert ws.receive_json() == {"type": "error", "message": "Агент не прислал сообщение start"}


@pytest.mark.parametrize(
    ("frame", "error"),
    [
        (b"\x00\x01\x02\x03", "16-bit samples"),  # an odd number of PCM bytes
        (b"\x00\x01", "16-bit samples"),  # no sample at all
        (b"\x00" + b"\x00\x00" * 16_001, "16-bit samples"),  # more than a second
        (b"\x07\x00\x00", "unknown channel code 7"),
        (encode_frame(Channel.THEM, wins(1)), "'them' was not announced"),
    ],
    ids=["odd-bytes", "empty", "too-long", "unknown-channel", "unannounced"],
)
def test_a_bad_frame_ends_the_call_but_keeps_what_was_said(isolated_env, frame, error):
    _, app = local(isolated_env)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"])
        for good in frames(Channel.ME, call_audio(0.3)):
            ws.send_bytes(good)
        ws.send_bytes(frame)
        reply = ws.receive_json()
        assert reply["type"] == "error" and error in reply["message"]
        saved = ws.receive_json()
    assert saved["type"] == "saved" and saved["segments"] == 1


def test_an_unexpected_text_message_is_an_error(isolated_env):
    _, app = local(isolated_env)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"])
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        assert ws.receive_json()["type"] == "saved"


def offline(url: str, target: Path) -> None:
    raise OSError("network is unreachable")


def test_the_speech_model_is_downloaded_on_first_use_and_errors_reach_the_agent(
    isolated_env, monkeypatch
):
    # No VAD given and none on disk: the server downloads Silero first, and when that
    # fails the agent hears why the call cannot start.
    monkeypatch.setattr(PinnedModel, "_download", offline)
    _, app = local(isolated_env, detector=None)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        reply = start(ws, channels=["me"])
    assert reply["type"] == "error" and "cannot download Silero VAD v6.3" in reply["message"]
    assert app.state.hub.list() == []


def test_the_engine_is_loaded_before_the_call_starts(isolated_env):
    engine = LevelSTT()
    _, app = local(isolated_env, stt=engine)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        start(ws, channels=["me"])
        assert engine.loaded == 1  # the first phrase does not wait for the model
        stop(ws)


# --------------------------------------------------------------------------- demo


def test_the_demo_has_no_agent_route(isolated_env):
    settings = demo_settings(isolated_env)
    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM(), vad=EnergyVAD())
    assert AGENT_PATH not in {getattr(r, "path", None) for r in app.routes}
    client = TestClient(app, client=LOOPBACK)
    # No route: closed before the handshake (a real server answers 403, or 404 without ws).
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(URL, headers=dict(AGENT)):
        pass
    plain = TestClient(app, base_url="http://127.0.0.1").get(AGENT_PATH)
    assert plain.status_code == 404  # what uvicorn with ws="none" makes of an upgrade
    assert server_options(settings)["ws"] == "none"
    assert server_options(load_settings())["ws"] == "auto"


# --------------------------------------------------------------------------- real server


class Server:
    """A real uvicorn on a free loopback port, with the options `mc serve` would use."""

    def __init__(self, app, settings):
        import uvicorn

        config = uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning", **server_options(settings)
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            assert time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.01)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        return f"127.0.0.1:{port}"

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(10)


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_browser_handshake_gets_a_real_403(isolated_env):
    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect

    settings, app = local(isolated_env)
    with Server(app, settings) as address, pytest.raises(InvalidStatus) as refused:
        connect(f"ws://{address}{AGENT_PATH}", additional_headers=AGENT, origin="http://x")
    assert refused.value.response.status_code == 403


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_demo_server_speaks_no_websocket(isolated_env):
    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect

    settings = demo_settings(isolated_env)
    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM(), vad=EnergyVAD())
    with Server(app, settings) as address, pytest.raises(InvalidStatus) as refused:
        connect(f"ws://{address}{AGENT_PATH}", additional_headers=AGENT)
    assert refused.value.response.status_code == 404


def test_an_engine_that_cannot_run_tells_the_agent_why(isolated_env):
    class Unavailable(LevelSTT):
        def load(self) -> None:
            raise mlx_missing("whisper-mlx")

    _, app = local(isolated_env, stt=Unavailable())
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        reply = start(ws, channels=["me"])
    assert reply["type"] == "error"
    assert reply["message"].startswith("whisper-mlx работает только на Mac с Apple Silicon")
    assert app.state.hub.list() == []
