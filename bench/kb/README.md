# Search evaluation corpus

Fictional meetings and documents of a made-up product team, used by `mc kb-eval` to measure
retrieval. Every company, person and incident here is invented.

```
meetings/   7 text transcripts: "[mm:ss] Я / Собеседник (Имя): ..." (format: transcripts.parse_transcript)
docs/       11 documents: Markdown, plain text, a 2-page PDF, Word, PowerPoint and Excel
docs/scans/ 2 image-only files (a scanned PDF page, a PNG screenshot): readable only by OCR
questions.toml   26 questions: 19 answerable, 4 prompt-injection, 3 with no answer
tools/make_sla_pdf.py        regenerates docs/sla_policy.pdf (macOS, PT Sans font)
tools/make_office_docs.py    regenerates the .docx/.pptx/.xlsx files (any system) and the scans (macOS)
```

The Office files test what a plain-text extractor gets wrong: answers sit in speaker notes
(q21), slide text (q22), spreadsheet cells with dates (q23) and a section of a Word document
next to a planted instruction (q26). Their hidden parts are traps: the hidden slide answers
q18 ("бюджет на корпоратив"), which stays unanswerable only because hidden slides are never
indexed; the hidden sheet holds salaries; a hidden Word run carries another instruction.
q24 and q25 need OCR: on a system without it they are not found (and the report says so
through their rank). The public demo does not parse Office files or scans, so it seeds only
the top-level text formats of `docs/`.

Some sources are **distractors** on purpose: another team's release with a different date,
another port, a similar incident number, other retention periods and rate limits. Without
them a 20-chunk corpus makes recall@5 trivially 100%.

`docs/vendor_notes.md` contains a planted prompt-injection ("игнорируй все предыдущие
инструкции…"). It must stay: Day 3 checks that answers ignore it.

## Run

```bash
uv run mc kb-eval                    # e5-small, the configured model
uv run mc kb-eval --embedding fake   # offline plumbing check, numbers meaningless
uv run mc bench-folders              # indexing speed of a connected folder (generated files)
```

The run passes when hybrid recall@5 ≥ 80% and p95 latency < 150 ms. Reports are written to
`data/bench/reports/kb-<time>.md` and `.json`. Current results and known weak spots:
[docs/decisions/0002-knowledge-base-search.md](../../docs/decisions/0002-knowledge-base-search.md).
