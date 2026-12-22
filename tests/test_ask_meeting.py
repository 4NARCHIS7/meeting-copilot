"""Questions about one meeting (``meeting_id`` in POST /api/ask): the sources are that meeting
and nothing else, and a citation leads to the reply."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_demo_api import CountingLLM, ask_events, demo_settings, sse_events, visitor

from meeting_copilot.api import create_app
from meeting_copilot.audio import Channel
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.demo import cache
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.search import VectorIndex, search
from meeting_copilot.kb.store import import_transcript, ingest_document, reindex_meeting
from meeting_copilot.rag.answer import MEETING_REFUSALS, PART_OF_MEETING, ask, ask_meeting
from meeting_copilot.rag.meeting import MAX_REPLY_CHARS, read_meeting
from meeting_copilot.rag.prompt import MAX_SOURCE_CHARS, ONE_MEETING_RULES, PART_OF_MEETING_RULE
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import MAX_TRANSCRIPT_CHARS
from meeting_copilot.transcripts import StoredSegment, save_meeting

CORPUS = Path(__file__).parents[1] / "bench" / "kb"
WEB = {"X-MC-Client": "web"}
MB = 2**20


def no_embedder():
    raise AssertionError("a meeting that fits into the prompt is not searched")


def settings(**overrides):
    return load_settings(**{"llm_provider": "fake", "rag_min_cosine": 0.0, **overrides})


def add_meeting(conn, title: str, replies: list[tuple[Channel, str]], **kw) -> int:
    segments = [
        StoredSegment(channel, i * 10.0, i * 10.0 + 9, text, text)
        for i, (channel, text) in enumerate(replies)
    ]
    meeting_id = save_meeting(
        conn,
        title=title,
        source_name=None,
        duration_s=len(replies) * 10.0,
        stt_engine="fake",
        language="ru",
        segments=segments,
        **kw,
    )
    reindex_meeting(conn, FakeEmbedder(), meeting_id, workspace=kw.get("workspace", "shared"))
    return meeting_id


@pytest.fixture
def archive():
    conn = open_db(":memory:")
    ids = {}
    for name in ("2026-11-24_retro", "2026-11-10_mobile_planning"):
        path = CORPUS / "meetings" / f"{name}.md"
        import_transcript(conn, FakeEmbedder(), path, max_bytes=MB)
        ids[name[11:]] = conn.execute("SELECT MAX(id) FROM meetings").fetchone()[0]
    ingest_document(conn, FakeEmbedder(), CORPUS / "docs" / "release_checklist.md", max_bytes=MB)
    return conn, ids


def run(conn, llm, question, meeting_id, embedder=no_embedder, **overrides):
    events = list(ask_meeting(conn, embedder, llm, question, meeting_id, settings(**overrides)))
    answer = next(e.data for e in events if e.type == "answer")
    return next((e.data["sources"] for e in events if e.type == "sources"), []), answer


def test_the_model_gets_the_whole_meeting_in_order_and_nothing_else(archive):
    conn, ids = archive
    llm = FakeLLM()
    sources, answer = run(conn, llm, "Кто чинит нестабильные тесты?", ids["retro"])
    assert {(s["kind"], s["source_id"]) for s in sources} == {("meeting", ids["retro"])}
    said = conn.execute(
        "SELECT text FROM segments WHERE meeting_id = ? ORDER BY t_start", (ids["retro"],)
    ).fetchall()
    text = "\n".join(s["text"] for s in sources)
    positions = [text.index(r["text"]) for r in said]
    assert positions == sorted(positions)
    assert llm.requests[0].system.endswith(ONE_MEETING_RULES)
    assert "Ирина берёт" in answer["text"] and not answer["refused"]


def test_two_facts_of_one_minute_are_two_citations_each_at_its_own_reply(archive):
    conn, ids = archive
    sources, _ = run(conn, FakeLLM(), "CI", ids["retro"])
    number = {
        words: next(s["number"] for s in sources if words in s["text"])
        for words in ("Кэшировать зависимости", "Цель — 9 минут")
    }
    a, b = number["Кэшировать зависимости"], number["Цель — 9 минут"]
    script = (
        f"Кэшируют зависимости [{a}]. Цель - 9 минут [{b}].\nЦИТАТЫ:\n"
        f"[{a}] «Кэшировать зависимости между запусками»\n[{b}] «Цель — 9 минут»"
    )
    _, answer = run(conn, FakeLLM(script=[script]), "Что решили про CI?", ids["retro"])
    # 36: the reply itself, though its source starts with two short ones, at 24 and 33.
    assert next(s["t_start"] for s in sources if s["number"] == a) == 24.0
    assert [c["t_start"] for c in answer["citations"]] == [36.0, 50.0]


@pytest.mark.parametrize(("configured", "asked"), [(800, 2400), (100, 300), (4000, 4000)])
def test_a_list_of_tasks_has_room_for_its_quotes(archive, configured, asked):
    conn, ids = archive
    llm = FakeLLM()
    overrides = {"llm_max_output_tokens": configured}
    run(conn, llm, "Перечисли все задачи", ids["retro"], **overrides)
    list(ask(conn, FakeEmbedder(), llm, "Кто чинит тесты?", settings(**overrides)))
    assert [r.max_output_tokens for r in llm.requests] == [asked, configured]


def test_what_another_meeting_said_is_not_an_answer_here(archive):
    conn, ids = archive
    question = "На какую дату перенесли релиз мобильного приложения?"
    everywhere = list(ask(conn, FakeEmbedder(), FakeLLM(), question, settings()))[-1].data
    assert not everywhere["refused"]
    _, answer = run(conn, FakeLLM(script=["НЕТ_ОТВЕТА"]), question, ids["retro"])
    assert answer["refused"] and answer["reason"] == "no_answer"
    assert answer["text"] == MEETING_REFUSALS["no_answer"]


@pytest.mark.parametrize("workspaces", [None, ("a" * 32,)])
def test_an_empty_or_foreign_meeting_costs_nothing(archive, workspaces):
    conn, ids = archive
    meeting_id = ids["retro"] if workspaces else add_meeting(conn, "Тишина", [])
    llm = FakeLLM()
    events = list(
        ask_meeting(conn, no_embedder, llm, "Что?", meeting_id, settings(), workspaces=workspaces)
    )
    assert events[-1].data["reason"] == "nothing_relevant" and events[-1].spent_nothing
    assert events[0].data["sources"] == [] and llm.requests == []


def test_an_empty_question(archive):
    conn, ids = archive
    assert run(conn, FakeLLM(), "  ", ids["retro"])[1]["reason"] == "empty_question"


def test_secrets_do_not_reach_the_model(archive):
    conn, _ = archive
    key = "sk-proj-secretOpenAIKey1234567890abcd"
    meeting_id = add_meeting(conn, "Ключи", [(Channel.ME, f"временный ключ {key}")])
    llm = FakeLLM()
    run(conn, llm, "Какой ключ?", meeting_id)
    assert key not in llm.requests[0].sources[0].text
    assert "[REDACTED]" in llm.requests[0].sources[0].text


def test_a_long_reply_is_cut_into_sources_that_reach_the_model_whole(archive):
    conn, _ = archive
    words = [f"слово{i}" for i in range(700)]
    meeting_id = add_meeting(conn, "Монолог", [(Channel.THEM, " ".join(words))])
    sources = read_meeting(conn, no_embedder, "?", meeting_id).hits
    assert len(sources) > 1
    assert all(len(h.text) <= MAX_SOURCE_CHARS and h.t_start == 0.0 for h in sources)
    assert all(len(h.text) <= MAX_REPLY_CHARS + 40 for h in sources)
    said = " ".join(h.text.split(": ", 1)[1] for h in sources)
    assert said.replace("\n", " ").split() == words


@pytest.fixture
def long_meeting(archive):
    """Over the limit, with one reply that answers the question, and a twin of that reply in
    another meeting."""
    conn, _ = archive
    needle = (Channel.THEM, "Бюджет на нагрузочный стенд согласовали: 4821 доллар в месяц.")
    filler = "Обсуждаем вёрстку карточки номер {} и отступы между блоками на странице настроек."
    replies = [(Channel.ME, filler.format(i)) for i in range(1200)]
    replies[700] = needle
    add_meeting(conn, "Другая", [needle])
    return conn, add_meeting(conn, "Длинная", replies)


def test_a_long_meeting_is_searched_within_itself_and_the_answer_says_so(long_meeting):
    conn, meeting_id = long_meeting
    llm = FakeLLM()
    question = "Какой бюджет на нагрузочный стенд согласовали?"
    sources, answer = run(conn, llm, question, meeting_id, embedder=FakeEmbedder)
    assert {s["source_id"] for s in sources} == {meeting_id}
    assert sum(len(s["text"]) for s in sources) < MAX_TRANSCRIPT_CHARS
    assert [s["t_start"] for s in sources] == sorted(s["t_start"] for s in sources)
    assert "4821" in answer["text"]
    assert [c["t_start"] for c in answer["citations"]] == [7000.0]
    assert PART_OF_MEETING in answer["warnings"]
    assert llm.requests[0].system.endswith(PART_OF_MEETING_RULE)


@pytest.mark.parametrize("mode", ["hybrid", "fts", "vector"])
def test_search_in_one_meeting(long_meeting, mode):
    conn, meeting_id = long_meeting
    index = VectorIndex()
    query = "бюджет на нагрузочный стенд"
    kw = {"k": 5, "mode": mode, "index": index}
    assert len({h.source_id for h in search(conn, FakeEmbedder(), query, **kw)}) > 1
    hits = search(conn, FakeEmbedder(), query, meeting_id=meeting_id, **kw)
    assert hits and {h.source_id for h in hits} == {meeting_id}
    # A meeting added later is found through the same index, which only reads what is new.
    late = add_meeting(conn, "Поздняя", [(Channel.ME, "Бюджет на нагрузочный стенд урезали.")])
    (hit,) = search(conn, FakeEmbedder(), query, meeting_id=late, **kw)
    assert hit.source_id == late


# ------------------------------------------------------------------------------- the API


@pytest.fixture
def api(isolated_env):
    s = settings(data_dir=isolated_env / "data")
    conn = open_db(s.db_path)
    retro = CORPUS / "meetings" / "2026-11-24_retro.md"
    import_transcript(conn, FakeEmbedder(), retro, max_bytes=MB)
    conn.close()
    app = create_app(s, embedder=FakeEmbedder(), llm=FakeLLM())
    return TestClient(app, base_url="http://127.0.0.1:8765")


def test_api_answers_from_the_meeting(api):
    r = api.post("/api/ask", headers=WEB, json={"question": "Кто чинит тесты?", "meeting_id": 1})
    answer = next(d for _, kind, d in sse_events(r.text) if kind == "answer")
    assert [(c["kind"], c["source_id"]) for c in answer["citations"]] == [("meeting", 1)]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"meeting_id": 99}, 404),
        ({"meeting_id": 0}, 422),
        ({"meeting_id": 2**63}, 422),
        ({"meeting_id": 1, "live_session_id": "abcdef123456"}, 422),
    ],
)
def test_api_refuses_a_meeting_that_is_not_there(api, body, status):
    r = api.post("/api/ask", headers=WEB, json={"question": "?", **body})
    assert r.status_code == status


def test_demo_meeting_questions(isolated_env):
    """Another visitor's meeting does not exist, the stored example answers are about the
    archive, and a question about a meeting counts towards the daily limit."""
    s = demo_settings(isolated_env, demo_questions_per_day=1)
    conn = open_db(s.db_path)
    retro = CORPUS / "meetings" / "2026-11-24_retro.md"
    import_transcript(conn, FakeEmbedder(), retro, max_bytes=MB)
    question = "Кто чинит нестабильные тесты?"
    cache.store_answer(conn, question, 0, list(ask(conn, FakeEmbedder(), FakeLLM(), question, s)))
    foreign = add_meeting(conn, "Чужая", [(Channel.ME, "секрет")], workspace="b" * 32)
    conn.close()
    llm = CountingLLM()
    client = visitor(create_app(s, embedder=FakeEmbedder(), llm=llm))

    r = client.post("/api/ask", headers=WEB, json={"question": "?", "meeting_id": foreign})
    assert r.status_code == 404
    assert ask_events(client, question)["answer"]["cached"] and llm.calls == 0
    answer = ask_events(client, question, meeting_id=1)["answer"]
    assert "cached" not in answer and llm.calls == 1
    refused = ask_events(client, question, meeting_id=1)["answer"]
    assert refused["reason"] == "visitor_limit"
    assert refused["text"] == MEETING_REFUSALS["visitor_limit"]
