"""Answers from a language model: ask, cost ledger, answer eval, demo cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meeting_copilot.cli.common import (
    SET_PRICES,
    load_glossary,
    max_document_bytes,
    open_conn,
    with_llm_overrides,
)
from meeting_copilot.config import LLMProviderName, Settings
from meeting_copilot.kb.embeddings import create_embedder


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.rag.answer import ask
    from meeting_copilot.rag.llm import create_llm

    settings = with_llm_overrides(settings, args)
    conn = open_conn(settings)
    llm = create_llm(settings)
    embedder = create_embedder(settings.embedding_model)
    status = 0
    for event in ask(conn, embedder, llm, args.question, settings):
        if event.type == "delta":
            print(event.data["text"], end="", flush=True)
        elif event.type == "error":
            print(f"\nError: {event.data['message']}", file=sys.stderr)
            status = 1
        elif event.type == "answer":
            a = event.data
            print("\n\n" + ("─" * 60))
            print(("ОТКАЗ: " if a["refused"] else "") + a["text"])
            for c in a["citations"]:
                print(f"  [{c['number']}] {c['citation']}\n      «{c['quote']}»")
            for w in a["warnings"]:
                print(f"  ! {w}")
            u = a.get("usage")
            if u:
                cost = "unknown price" if u["cost_usd"] is None else f"${u['cost_usd']:.6f}"
                print(
                    f"  {a['provider']}/{a['model']}: {u['input_tokens']} in / "
                    f"{u['output_tokens']} out tokens, {cost}, first token {a['ttft_ms']} ms, "
                    f"total {a['latency_ms']} ms"
                )
    return status


def cmd_usage(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.rag.usage import spent_today, summary

    conn = open_conn(settings)
    rows = summary(conn, args.days)
    if not rows:
        print("No model calls logged yet.")
    for r in rows:
        cost = "unknown" if r.cost_usd is None else f"${r.cost_usd:.4f}"
        latency = "—" if r.avg_latency_ms is None else f"{r.avg_latency_ms:.0f} ms"
        print(
            f"{r.day}  {r.provider}/{r.model}: {r.calls} calls, {r.input_tokens} in / "
            f"{r.output_tokens} out tokens, {cost}, avg {latency}"
        )
    print(
        f"Spent today: ${spent_today(conn):.4f}"
        f" of ${settings.llm_daily_budget_usd:.2f} daily budget"
    )
    if any(r.cost_usd is None for r in rows):
        print(f"Calls with an unknown cost are not counted: {SET_PRICES}.")
    return 0


def cmd_rag_eval(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.eval import load_questions
    from meeting_copilot.rag.eval import (
        render_markdown,
        run_rag_eval,
        save_report,
        worst_case_cost,
    )
    from meeting_copilot.rag.llm import create_llm
    from meeting_copilot.rag.usage import FREE, price_for

    settings = with_llm_overrides(settings, args)
    llm = create_llm(settings)
    price = price_for(llm.provider, llm.model, settings)
    if not llm.local and price != FREE:
        n = len(load_questions(args.corpus / "questions.toml"))
        worst = worst_case_cost(n, price, settings.rag_top_k, settings.llm_max_output_tokens)
        bound = f"unknown ({SET_PRICES})" if worst is None else f"${worst:.4f}"
        print(f"{llm.provider}/{llm.model} is a paid API: {n} questions, worst case {bound}.")
        if not args.yes:
            print("Nothing was sent. Re-run with --yes to spend it.")
            return 2
    report = run_rag_eval(
        args.corpus,
        create_embedder(settings.embedding_model),
        llm,
        settings,
        glossary=load_glossary(settings, args.glossary),
        ledger_path=settings.db_path,
        min_interval_s=args.min_interval,
    )
    md_path, json_path = save_report(report, settings.data_dir / "bench" / "reports")
    print(render_markdown(report).split("\n## Per question")[0])
    print(f"Report: {md_path}\nRaw data: {json_path}")
    return 0


def cmd_seed_demo(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.demo.seed import import_corpus, load_examples, plan_seed, run_seed
    from meeting_copilot.rag.llm import create_llm
    from meeting_copilot.rag.usage import FREE, price_for

    settings = with_llm_overrides(settings, args)
    questions = load_examples(args.corpus)
    conn = open_conn(settings)
    embedder = create_embedder(settings.embedding_model)
    meetings, documents = import_corpus(
        conn, embedder, args.corpus, max_bytes=max_document_bytes(settings)
    )
    print(f"archive: {meetings} meetings and {documents} documents added")
    plan = plan_seed(conn, questions, refresh=args.refresh)
    if not plan.calls:
        print("demo cache is complete: nothing to compute")
        return 0
    llm = create_llm(settings)
    price = price_for(llm.provider, llm.model, settings)
    if not llm.local and price != FREE:
        worst = plan.worst_case_usd(price, llm.model)
        bound = f"unknown ({SET_PRICES})" if worst is None else f"${worst:.4f}"
        print(f"{llm.provider}/{llm.model} is a paid API: {plan.calls} calls, worst case {bound}.")
        if not args.yes:
            print("Nothing was sent. Re-run with --yes to spend it.")
            return 2
    report = run_seed(
        conn, embedder, llm, settings, plan, questions, progress=lambda m: print(f"  {m}")
    )
    print(
        f"cached: {report.summaries} summaries, {report.replay_summaries} replay summaries,"
        f" {report.answers} example answers"
    )
    for error in report.errors:
        print(f"  failed: {error}", file=sys.stderr)
    return 1 if report.errors else 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    providers = [p.value for p in LLMProviderName]

    p = sub.add_parser("ask", help="answer a question from the knowledge base, with citations")
    p.add_argument("question")
    p.add_argument("--provider", choices=providers, help="override MC_LLM_PROVIDER")
    p.add_argument("--model", help="override MC_LLM_MODEL")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("usage", help="tokens and cost of model calls")
    p.add_argument("--days", type=int, default=7)
    p.set_defaults(func=cmd_usage)

    p = sub.add_parser("rag-eval", help="answer quality, refusals, injection, latency and cost")
    p.add_argument("--corpus", type=Path, default=Path("bench/kb"))
    p.add_argument("--provider", choices=providers, help="override MC_LLM_PROVIDER")
    p.add_argument("--model", help="override MC_LLM_MODEL")
    p.add_argument("--glossary", type=Path)
    p.add_argument("--yes", action="store_true", help="confirm spending on a paid API")
    p.add_argument(
        "--min-interval",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="pause between model calls, e.g. 6 for a 10 requests/minute free tier",
    )
    p.set_defaults(func=cmd_rag_eval)

    p = sub.add_parser(
        "seed-demo", help="load the demo archive and cache its summaries and example answers"
    )
    p.add_argument("--corpus", type=Path, default=Path("bench/kb"))
    p.add_argument("--provider", choices=providers, help="override MC_LLM_PROVIDER")
    p.add_argument("--model", help="override MC_LLM_MODEL")
    p.add_argument("--refresh", action="store_true", help="recompute what is already cached")
    p.add_argument("--yes", action="store_true", help="confirm spending on a paid API")
    p.set_defaults(func=cmd_seed_demo)
