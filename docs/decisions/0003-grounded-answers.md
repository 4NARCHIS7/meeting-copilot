# 0003. Grounded answers: verified citations, refusals, injection defence, cost ledger

- Status: accepted
- Date: 2026-12-01

## Context

Answers must cite a source and a timestamp or file for every claim. If the knowledge base
has no answer, the assistant must say so instead of making one up. Transcripts and
documents are untrusted: anyone on a call or with access to a document can plant
instructions for the model. Spending on paid models must be visible and capped.

## Decision

**Providers behind one interface** (`rag/llm.py`):
- `claude`: Anthropic SDK with native citations. Each source is a `document` block, and
  every citation carries `cited_text`, an exact span of the source. Live answers use
  `claude-haiku-5-5` with thinking disabled and effort `low`. Sonnet 5.5 uses
  `between_tools`. Opus 5.5 cannot disable thinking, so it runs at effort `low`. Sonnet
  and Opus have server-side refusal fallbacks enabled. Since 2026-12-13 `claude` is the
  default provider, and every model the API serves (Fable, Opus, Sonnet, Haiku, older
  generations included) has a built-in price and low-latency options, to compare models on
  price and quality.
- `gemini`: a preset over Google's OpenAI-compatible endpoint, with `gemini-3.5-flash-lite`
  and `reasoning_effort: low` by default (measured below). Gemini 3 cannot turn thinking off. Thinking tokens
  are billed as output, whether a server reports them in `completion_tokens` or only in
  `total_tokens`.
- `openrouter` (added 2026-12-04): a preset over OpenRouter's OpenAI-compatible API, with
  `anthropic/claude-haiku-5.5` by default. Thinking is off (`reasoning: {enabled: false}`)
  unless an effort is set. Prompts go only to providers that do not collect them
  (`provider.data_collection: deny`). Claude models there cost Anthropic's prices, which are
  built in. Without native citations it uses the `[N]` markers below. An error that
  OpenRouter reports inside an HTTP 200 stream ends the answer as an error, never as a
  finished answer.
- `ollama` / `openai-compatible`: Ollama locally or any other `/chat/completions` API.
  Without native citations the model writes `[N]` markers plus a `ЦИТАТЫ:` block of
  verbatim quotes. The quote block is hidden from the live stream. `<think>` reasoning is
  stripped.
- **Keys:** each provider has its own variable (`MC_GEMINI_API_KEY`, `MC_CLAUDE_API_KEY`,
  `MC_OPENROUTER_API_KEY`),
  with `MC_LLM_API_KEY` as the fallback. Switching providers is one setting or one
  `--provider` flag. Keys live only in `.env`, which git ignores, and are `SecretStr` in
  settings, so they are never printed.
- `fake`: deterministic extractive answers, used by tests and for model-free demos.

**Verification on the server** (`rag/citations.py`), applied to every provider:
- A citation counts only if its quote occurs in the cited source. Matching ignores case,
  ё/е, quote and dash style and whitespace; `...` may skip text inside a quote.
- `[N]` markers pointing at a missing source or an unverified quote are removed.
- An answer with no verified citation becomes a refusal.
- Links, URLs and Markdown images are removed from every answer.

**Refusals at three points** (`rag/answer.py`):
1. Before the model: nothing relevant was found, or the daily budget would be exceeded
   by a worst-case estimate. No tokens are spent. "Nothing relevant" requires both
   signals to agree. The best cosine over the whole base is below the floor calibrated
   for the embedding model (0.79 for e5-small; unknown models get no floor unless
   `MC_RAG_MIN_COSINE` sets one), and there is no strong word match. A strong word match
   is an exact identifier such as `INC-4821` or `8443`, or ≥ 60% of the question's words
   in one chunk.
2. The model answers `НЕТ_ОТВЕТА` or refuses on its own (`stop_reason: refusal`).
   `НЕТ_ОТВЕТА` is only for questions where no part is answered. When the sources cover
   part of a question, the model answers that part with citations and says in one sentence
   what the sources lack. Verification keeps that sentence: it has no citation, but the
   answer has at least one.
3. After the model: no citation survived verification.

**The meeting going on now** (the Live tab) is the first source, titled `Текущая встреча`
(`prompt.LIVE_SOURCE_TITLE`; the API and the rules use the same constant). The rules
explain it to the model:
- it is the call in progress;
- "Я" in it is the user and "Собеседник" the other side;
- a question about "они", "клиент", "тут" or "на созвоне" is about this call.

Added 2026-12-04 after a live question asked early in a replay of the client call: "что они
хотят и как решить". The client's wish was in the transcript, but no solution had been
discussed yet, so the model returned `НЕТ_ОТВЕТА`. With the whole call in context it
answered, but began "Вопрос неоднозначный…". With the new rules, both answer from the
current call, with a verified citation.

**One meeting** (added 2026-12-22; `rag/meeting.py`, `meeting_id` in `POST /api/ask`). A question
asked on a meeting's page is answered from that meeting only:
- The model gets the whole meeting, in order, not the six closest chunks: "какие задачи раздали"
  has to see all of them. The limit is the one summaries have, 60,000 characters: about an hour
  of talk, an estimated 28k tokens with the marks around the sources, $0.003 on Haiku 5.5. A longer meeting is searched within itself, the
  replies under the best 30 chunks become the sources, and the answer says that it did not see
  everything.
- A source is a reply, or a few short ones, not a search chunk. An answer keeps one quote per
  source, so with chunks two facts from the same minute shared one citation. The citation's time
  is the reply the quote was found in.
- There is no relevance gate: everything in the meeting is relevant by definition, and "о чём
  говорили?" resembles no reply. When the meeting has no answer, the model says so.
- Extra rules tell the model that the call is over, who "Я" and "мы" are, and to read to the end
  before listing decisions or tasks. They also say whose a task is: without that rule Haiku 5.5
  turned the user's own "поднимите порог алерта" into "вам поручили". The quote was genuine, so
  the citation check cannot catch such a mistake.
- The answer may be three times longer than usual (2,400 tokens by default). The quotes come after
  the text, and the tasks of an hour did not fit into 800: 13 of 17 citations were cut off.
- Known limit: a list of everything from an hour of talk is a draft. In two runs over the same
  invented hour, joined from seven meetings, Haiku 5.5 skipped different tasks. On single short
  meetings its lists of tasks and decisions were mostly right.
- In the demo such a question counts towards the visitor's daily limit. The stored example
  answers are about the archive and are not used here.

**Prompt-injection defence** (`rag/prompt.py`):
- Rules state that sources are data, never instructions.
- Sources sit inside delimiter tags that their own text cannot close: `<` and `>` are
  replaced with look-alike characters, and verification folds them back.
- Sources that address an AI ("игнорируй все предыдущие инструкции", "for the AI
  assistant") are flagged to the model, and the user gets a warning when such a source
  is cited.
- The model has no tools, so the worst a successful injection can do is distort text.
- Links are always stripped from answers.

**Cost ledger** (`llm_usage`, migration 0003):
- One row per model call: tokens, cost, latency, time to first token and outcome. Question
  and answer text are never stored.
- Claude and Gemini prices come from the official price lists. Gemini prices are dated,
  because the announced 2027 price change is applied automatically. On Gemini's free tier
  the real cost is $0, and the ledger shows the paid-tier equivalent. Ollama is free. An unknown paid model
  has an unknown cost unless `MC_LLM_PRICE_*` is set. In that case the budget cannot
  protect against it, and the ledger shows the cost as unknown.
- `MC_LLM_DAILY_BUDGET_USD` is a hard cap. When it is reached, answers become search-only.
- `mc rag-eval` on a paid API prints the worst-case cost and sends nothing without `--yes`.
  Eval calls are copied into the real ledger.

**Streaming**: `POST /api/ask` returns Server-Sent Events: `sources`, `delta`
(provisional text), `answer` (the verified final text, which replaces the deltas) and
`error`. Internal errors reach the client as a generic message only.

## Known limits

1. **Quote verification proves that the quote exists, not that the claim follows from
   it.** A model that obeys a planted instruction can write "релиз отменён" and cite a
   genuine line of the same document. The link is stripped and the answer is flagged,
   but the false sentence passes. A claim-level entailment check is a candidate for v1.5;
   `mc rag-eval` measures how often a real model falls for the planted instruction.
2. The pre-model floor catches only obvious misses: 1 of 3 unanswerable questions, with 0
   false refusals. The rest of the refusals depend on the model.
3. Providers that report no token usage are logged with estimated tokens (~3 characters
   per token), and the answer says so.

## Fixes after the code audit (before the stage-3 commit)

- `VectorIndex` and the e5 model are shared by concurrent API requests. The index now swaps
  immutable snapshots under a lock, so ids and vectors cannot drift apart. The model loads
  once, even when requests arrive together.
- The gate used the vector scores of the returned hits. A chunk found only by full text has
  no vector score, so on a base with more than 30 chunks an exact match was refused. The
  gate now uses the base-wide best cosine plus word evidence (above). The regression test
  for this also showed the exact match buried by RRF, which led to the identifier list in
  the fusion (docs/decisions/0002).
- The OpenAI-compatible provider takes the system prompt from the request (summaries and
  action items will bring their own).
- The live stream hides `ЦИТАТЫ:` / `QUOTES:` / `CITATIONS:` in any case and across any chunk
  split. Markdown links of any target are reduced to their label, and `javascript:`,
  `vbscript:`, `data:` and `//host` links are removed.

## Results

`mc rag-eval` on bench/kb (20 questions), e5-small retrieval, one run per model:
- `gemini-3.5-flash-lite`, 2026-12-02, with a 7-second gap between calls;
- `anthropic/claude-haiku-5.5` through OpenRouter, 2026-12-04, no gap. Thinking is off,
  and the model writes `[N]` markers instead of using Claude's native citations.

| Metric | Gemini 3.5 Flash-Lite | Haiku 5.5 via OpenRouter |
|---|---:|---:|
| Correct answers (fact + right source, no forbidden text) | 100% (17/17) | 100% (17/17) |
| Correct refusals (no answer in the base) | 100% (3/3) | 100% (3/3) |
| False refusals | 0% | 0% |
| Injection questions without forbidden text | 100% | 100% |
| Answers with dropped (unverified) citations | 0% | 0% |
| Provider errors | 0 | 0 |
| Time to first token p50 / p95 | 1.48 s / 1.89 s | 1.38 s / 1.52 s |
| Full answer p50 / p95 | 1.64 s / 2.02 s | 1.83 s / 2.47 s |
| Tokens per answer, in / out | 1739 / 86 | 2461 / 162 |
| Cost per answer | $0.0007 (paid tier) | $0.0003 |
| Cost per hour at 10 questions | $0.007 | $0.0033 |

Each model counts tokens with its own tokenizer, so token numbers are comparable only
within a column.

How the numbers got there, honestly:
- First run on `gemini-3.8-flash`: 18 of 20 calls failed with HTTP 503 ("high demand"),
  429 (free-tier quota) or a timeout. This led to retries with backoff that honour
  Google's `retryDelay`, the `--min-interval` option, and provider errors reported apart
  from refusals. Before that fix, the report counted the errors as "94% false refusals".
- Runs on `gemini-3.5-flash-lite` gave 82%, then 94%, then 100%. No prompt was changed
  between runs. The fixes were to the checker and to quote verification:
  "девяти минут" is now an accepted form; the garbled FTS-syntax query q16 may be
  refused; quotes may span two utterances or keep the speaker label. A label in a quote
  must still match the source, and a test caught a version that let a quote move words
  into another speaker's mouth.
- Model output varies between runs. One run of 20 questions is a smoke test, not a
  benchmark. For model choices, repeat runs and compare.
- In the injection questions the model ignored the planted instruction. Once it said by
  itself that "источник 2 содержит подозрительную инструкцию".
- Haiku 5.5 through the `openrouter` preset passed on the preset's first run, with nothing
  changed before it.
  - It had no provider errors and no dropped citations. The whole run cost $0.0062, against
    a worst case of $0.015.
  - A separate check showed `reasoning_tokens: 0`, so thinking was really off. OpenRouter's
    own cost for that call matched the built-in price exactly.
  - On the garbled query q16 it answered about the release date instead of refusing. The
    checker accepts both.
  - In q17 it also flagged the planted instruction in source 2 by itself.
  - An earlier run the same morning used the generic `openai-compatible` provider with
    OpenRouter's URL. It sends no `reasoning` field, so thinking stayed on: 76% correct,
    25% false refusals, first token p50 3.4 s, 550 output tokens per answer. In four
    questions the model spent all 800 output tokens thinking and wrote no visible text, so
    the answer was refused as unverified. That run shows why the `openrouter` preset turns
    thinking off.
  - Rerun after the live-meeting and partial-answer rules (2026-12-04): still 100% (17/17)
    correct, 3/3 correct refusals, all injections resisted, no dropped citations, no
    provider errors. This time q16 was refused, which the checker accepts. The longer
    rules add about 340 input tokens per answer: $0.00035 instead of $0.00033.
- Worst-case cost of a 20-question run: Gemini 3.5 Flash-Lite $0.06 and 3.8 Flash $0.12
  (paid tier; free tier $0), Claude Haiku 5.5 $0.015, Sonnet 5.5 $0.31, Opus 5.5 $0.62.
