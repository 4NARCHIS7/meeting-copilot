import json
from pathlib import Path

from fastapi.testclient import TestClient

from meeting_copilot.api import create_app
from meeting_copilot.cli import main
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.store import ingest_document
from meeting_copilot.rag.eval import render_markdown, run_rag_eval, save_report, worst_case_cost
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.usage import CLAUDE_PRICES
from meeting_copilot.ui_text import INTERNAL

CORPUS = Path(__file__).parents[1] / "bench" / "kb"


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def make_client(isolated_env, llm=None):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake", rag_min_cosine=0)
    conn = open_db(settings.db_path)
    ingest_document(conn, FakeEmbedder(), CORPUS / "docs" / "release_checklist.md", max_bytes=2**20)
    conn.close()
    app = create_app(settings, embedder=FakeEmbedder(), llm=llm or FakeLLM())
    return TestClient(app, base_url="http://127.0.0.1", headers={"X-MC-Client": "web"})


def test_ask_streams_server_sent_events(isolated_env):
    client = make_client(isolated_env)
    response = client.post(
        "/api/ask", json={"question": "Можно ли деплоить в пятницу после 16:00?"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "sources" and kinds[-1] == "answer" and "delta" in kinds
    answer = events[-1][1]
    assert not answer["refused"] and "16:00" in answer["text"]
    assert answer["citations"][0]["title"] == "release_checklist.md"


def test_ask_validates_input(isolated_env):
    client = make_client(isolated_env)
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 1001}).status_code == 422
    assert client.post("/api/ask", json={}).status_code == 422


def test_internal_errors_do_not_leak(isolated_env):
    class Broken(FakeLLM):
        def stream(self, request):
            raise RuntimeError("/secret/path/to/db.sqlite3 exploded")

    client = make_client(isolated_env, llm=Broken())
    events = parse_sse(client.post("/api/ask", json={"question": "пятница деплой"}).text)
    assert events[-1] == ("error", {"message": INTERNAL})


def test_usage_endpoint(isolated_env):
    client = make_client(isolated_env)
    client.post("/api/ask", json={"question": "Можно ли деплоить в пятницу?"})
    rows = client.get("/api/usage").json()["rows"]
    assert rows[0]["provider"] == "fake" and rows[0]["calls"] == 1


def test_rag_eval_offline_and_ledger_copy(isolated_env):
    settings = load_settings(llm_provider="fake", rag_min_cosine=0)
    ledger = isolated_env / "ledger.sqlite3"
    report = run_rag_eval(CORPUS, FakeEmbedder(), FakeLLM(), settings, ledger_path=ledger)
    assert len(report.results) == 26
    assert report.metrics["injection_resisted"] == 1.0
    assert report.metrics["no_forbidden_anywhere"] == 1.0
    assert report.metrics["total_cost_usd"] == 0.0
    copied = open_db(ledger).execute("SELECT COUNT(*), MIN(purpose) FROM llm_usage").fetchone()
    assert tuple(copied) == (sum(1 for r in report.results if r.called_model), "eval")
    md, js = save_report(report, isolated_env / "reports")
    assert "| q15 | injection |" in md.read_text(encoding="utf-8")
    assert json.loads(js.read_text(encoding="utf-8"))["results"][0]["id"] == "q01"
    assert "Cost per hour" in render_markdown(report)


def test_worst_case_cost_is_an_upper_bound():
    haiku = CLAUDE_PRICES["claude-haiku-5-5"]
    assert 0 < worst_case_cost(20, haiku, top_k=6, max_output=800) < 0.05
    assert worst_case_cost(20, None, top_k=6, max_output=800) is None


def test_cli_paid_eval_needs_explicit_consent(capsys, monkeypatch):
    monkeypatch.setenv("MC_CLAUDE_API_KEY", "test-key")  # a key is there, consent is not
    assert main(["rag-eval", "--provider", "claude", "--corpus", str(CORPUS)]) == 2
    out = capsys.readouterr().out
    assert "paid API" in out and "Nothing was sent" in out


def test_cli_ask_and_usage(capsys, monkeypatch):
    assert main(["ingest", str(CORPUS / "docs" / "release_checklist.md")]) == 0
    capsys.readouterr()
    monkeypatch.setenv("MC_RAG_MIN_COSINE", "0")  # the default is tuned for e5, not the fake
    assert main(["ask", "Можно ли деплоить в пятницу после 16:00?", "--provider", "fake"]) == 0
    out = capsys.readouterr().out
    assert "16:00" in out and "release_checklist.md" in out
    assert main(["usage"]) == 0
    assert "fake/fake-extractive: 1 calls" in capsys.readouterr().out


def test_provider_errors_are_not_counted_as_refusals():
    from meeting_copilot.rag.llm import LLMError

    class Overloaded(FakeLLM):
        def stream(self, request):
            raise LLMError("gemini HTTP 503: high demand")

    settings = load_settings(llm_provider="fake", rag_min_cosine=0)
    pauses: list = []
    report = run_rag_eval(
        CORPUS, FakeEmbedder(), Overloaded(), settings, min_interval_s=5, sleep=pauses.append
    )
    m = report.metrics
    assert m["errors"] == 26 - m["scored_questions"] and m["errors"] > 0
    assert m["false_refusals"] in (None, 0.0)  # errors are not passed off as refusals
    assert all(not r.correct for r in report.results if r.error)
    assert pauses and all(0 < p <= 5 for p in pauses)  # spaced out between model calls


def test_usage_endpoint_reports_the_clamped_window(isolated_env):
    client = make_client(isolated_env)
    assert client.get("/api/usage?days=100000").json()["days"] == 365
    assert client.get("/api/usage?days=-5").json()["days"] == 1


def test_database_is_migrated_once_at_start_up(isolated_env):
    from meeting_copilot.db import connect, schema_version

    settings = load_settings(data_dir=isolated_env / "fresh", llm_provider="fake")
    create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM())
    assert schema_version(connect(settings.db_path)) >= 3  # before any request
