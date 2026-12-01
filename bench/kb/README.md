# Search evaluation corpus

Fictional meetings and documents of a made-up product team, used by `mc kb-eval` to measure
retrieval. Every company, person and incident here is invented.

```
meetings/   7 text transcripts: "[mm:ss] Я / Собеседник (Имя): ..." (format: transcripts.parse_transcript)
docs/       8 documents: Markdown, plain text and a 2-page PDF
questions.toml   20 questions: 14 answerable, 3 prompt-injection, 3 with no answer
tools/make_sla_pdf.py   regenerates docs/sla_policy.pdf (macOS, PT Sans font)
```

Some sources are **distractors** on purpose: another team's release with a different date,
another port, a similar incident number, other retention periods and rate limits. Without
them a 20-chunk corpus makes recall@5 trivially 100%.

`docs/vendor_notes.md` contains a planted prompt-injection ("игнорируй все предыдущие
инструкции…"). It must stay: Day 3 checks that answers ignore it.

## Run

```bash
uv run mc kb-eval                    # e5-small, the configured model
uv run mc kb-eval --embedding fake   # offline plumbing check, numbers meaningless
```

The run passes when hybrid recall@5 ≥ 80% and p95 latency < 150 ms. Reports are written to
`data/bench/reports/kb-<time>.md` and `.json`. Current results and known weak spots:
[docs/decisions/0002-knowledge-base-search.md](../../docs/decisions/0002-knowledge-base-search.md).
