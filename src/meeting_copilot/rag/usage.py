"""Token and cost ledger, prices and the daily budget.

Every model call is logged with tokens, cost, latency and outcome - never the question or
the answer.

The daily budget is a hard cap, also under parallel requests. Before a paid call its
worst-case cost (full prompt + max_output_tokens) is *reserved*: in one BEGIN IMMEDIATE
transaction, today's spending plus open reservations plus this one must fit the budget.
SQLite lets one such transaction run at a time, so two requests cannot both see the same
"there is still room" and overshoot together. When the call ends, the reservation is
swapped for the real cost in the same transaction that logs the call.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, date, datetime

from meeting_copilot.config import Settings
from meeting_copilot.db import inserted_id
from meeting_copilot.rag.llm import Usage, claude_name


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float


FREE = Price(0.0, 0.0, 0.0, 0.0)

# platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-13); 5-minute cache writes.
# Every model the API serves, so any of them can be compared on price and quality.
_OPUS_5 = Price(5.0, 25.0, 6.25, 0.50)
_FABLE_5_1 = Price(10.0, 50.0, 12.50, 0.25)
_FABLE_5_2 = Price(8.0, 40.0, 10.0, 0.20)
CLAUDE_PRICES: dict[str, Price] = {
    "claude-fable-5-2": _FABLE_5_2,
    "claude-mythos-5-2": _FABLE_5_2,
    "claude-fable-5-1": _FABLE_5_1,
    "claude-mythos-5-1": _FABLE_5_1,
    "claude-fable-5": Price(10.0, 50.0, 12.50, 1.0),
    "claude-mythos-5": Price(10.0, 50.0, 12.50, 1.0),
    "claude-opus-5-5": Price(4.0, 20.0, 5.0, 0.20),
    "claude-opus-5": _OPUS_5,
    "claude-opus-4-8": _OPUS_5,
    "claude-opus-4-7": _OPUS_5,
    "claude-opus-4-6": _OPUS_5,
    "claude-opus-4-5": _OPUS_5,
    "claude-sonnet-5-5": Price(2.0, 10.0, 2.50, 0.10),
    "claude-sonnet-5": Price(2.0, 10.0, 2.50, 0.20),
    "claude-sonnet-4-6": Price(3.0, 15.0, 3.75, 0.30),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.125, 0.01),
    "claude-haiku-4-5": Price(1.0, 5.0, 1.25, 0.10),
}
# OpenRouter charges Anthropic's prices for the same models (openrouter.ai/api/v1/models,
# checked 2026-12-04); its names differ: "anthropic/claude-haiku-5.5".

# Haiku 5.5 charges more when the whole prompt is over 100k tokens (never the case here).
HAIKU_LONG_PROMPT = Price(0.50, 2.50, 0.625, 0.05)
HAIKU_LONG_PROMPT_TOKENS = 100_000

# aistudio.google.com/docs/pricing (checked 2026-12-02), paid Standard tier, text input.
# (model, valid from, price): some prices change on a date already announced. Gemini has
# no cache-write charge (implicit caching), so cache_write = input. On the FREE tier the
# real cost is 0: the ledger then shows what the same traffic would cost on a paid key.
_FLASH_2026 = Price(0.75, 3.75, 0.75, 0.075)
_FLASH_2027 = Price(1.50, 7.50, 1.50, 0.15)
GEMINI_PRICES: list[tuple[str, date, Price]] = [
    ("gemini-3.8-flash", date(2000, 1, 1), _FLASH_2026),
    ("gemini-3.8-flash", date(2027, 1, 1), _FLASH_2027),
    ("gemini-3.6-flash", date(2000, 1, 1), _FLASH_2026),
    ("gemini-3.6-flash", date(2027, 1, 1), _FLASH_2027),
    ("gemini-3.5-flash-lite", date(2000, 1, 1), Price(0.30, 2.50, 0.30, 0.03)),
    ("gemini-3.1-flash-lite", date(2000, 1, 1), Price(0.25, 1.50, 0.25, 0.025)),
]


def gemini_price(model: str, today: date) -> Price | None:
    current = None
    for name, valid_from, price in GEMINI_PRICES:
        if name == model and valid_from <= today:
            current = price
    return current


def price_for(
    provider: str, model: str, settings: Settings, today: date | None = None
) -> Price | None:
    """None means unknown: tokens are logged, cost is not, and the budget cannot apply."""
    if provider in ("fake", "ollama"):
        return FREE
    if provider == "claude" and (price := CLAUDE_PRICES.get(claude_name(model))):
        return price
    if (
        provider == "openrouter"
        and model.startswith("anthropic/")
        and (price := CLAUDE_PRICES.get(claude_name(model)))
    ):
        return price
    if provider == "gemini" and (price := gemini_price(model, today or datetime.now(UTC).date())):
        return price
    if (
        settings.llm_price_input_per_mtok is not None
        and settings.llm_price_output_per_mtok is not None
    ):
        inp = settings.llm_price_input_per_mtok
        return Price(inp, settings.llm_price_output_per_mtok, inp, inp)
    return None


def cost_usd(usage: Usage, price: Price | None, model: str = "") -> float | None:
    if price is None:
        return None
    prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    if claude_name(model) == "claude-haiku-5-5" and prompt > HAIKU_LONG_PROMPT_TOKENS:
        price = HAIKU_LONG_PROMPT
    total = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_write_tokens * price.cache_write
        + usage.cache_read_tokens * price.cache_read
    )
    return round(total / 1_000_000, 8)


def record(
    conn: sqlite3.Connection,
    *,
    purpose: str,
    provider: str,
    model: str,
    usage: Usage,
    cost: float | None,
    latency_ms: float | None,
    ttft_ms: float | None,
    outcome: str,
    reservation: int | None = None,
) -> None:
    """Log one call; ``reservation`` (from ``reserve``) is closed in the same transaction."""
    with conn:
        if reservation is not None:
            conn.execute("DELETE FROM llm_reservations WHERE id = ?", (reservation,))
        conn.execute(
            "INSERT INTO llm_usage (purpose, provider, model, input_tokens, output_tokens,"
            " cache_read_tokens, cache_write_tokens, tokens_estimated, cost_usd, latency_ms,"
            " ttft_ms, outcome) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                purpose,
                provider,
                model,
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_read_tokens,
                usage.cache_write_tokens,
                int(usage.estimated),
                cost,
                latency_ms,
                ttft_ms,
                outcome,
            ),
        )


def _today_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def spent_today(conn: sqlite3.Connection) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(cost_usd), 0) FROM llm_usage WHERE substr(created_at, 1, 10) = ?",
        (_today_utc(),),
    ).fetchone()
    return float(row[0])


# A reservation older than this belongs to a process that died mid-call; it stops counting.
# Longer than the slowest call: timeout x (retries + 1) plus backoff waits.
RESERVATION_TTL_MIN = 15
_STALE = f"-{RESERVATION_TTL_MIN} minutes"


def _reserved(conn: sqlite3.Connection) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(amount_usd), 0) FROM llm_reservations"
        " WHERE created_at >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)",
        (_STALE,),
    ).fetchone()
    return float(row[0])


def committed_today(conn: sqlite3.Connection) -> float:
    """Spent today plus what calls in flight have set aside."""
    return spent_today(conn) + _reserved(conn)


def reserve(conn: sqlite3.Connection, amount: float, budget: float) -> int | None:
    """Set ``amount`` aside for a call about to start if it fits today's ``budget``.

    Returns the reservation id, or None when the budget has no room. Close it with
    ``record(..., reservation=id)`` or ``release``. Must be called outside a transaction.
    """
    conn.execute("BEGIN IMMEDIATE")  # takes the write lock first: check and insert are atomic
    try:
        conn.execute(
            "DELETE FROM llm_reservations"
            " WHERE created_at < strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)",
            (_STALE,),
        )
        if committed_today(conn) + amount > budget:
            conn.execute("COMMIT")
            return None
        cur = conn.execute("INSERT INTO llm_reservations (amount_usd) VALUES (?)", (amount,))
        conn.execute("COMMIT")
        return inserted_id(cur)
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def release(conn: sqlite3.Connection, reservation: int) -> None:
    """Drop a reservation without logging a call (nothing was sent). Idempotent."""
    with conn:
        conn.execute("DELETE FROM llm_reservations WHERE id = ?", (reservation,))


@dataclass(frozen=True)
class UsageRow:
    day: str
    provider: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None if any call of the group had an unknown price
    avg_latency_ms: float | None


def summary(conn: sqlite3.Connection, days: int = 7) -> list[UsageRow]:
    rows = conn.execute(
        "SELECT substr(created_at, 1, 10) AS day, provider, model, COUNT(*),"
        " SUM(input_tokens), SUM(output_tokens),"
        " CASE WHEN COUNT(cost_usd) = COUNT(*) THEN SUM(cost_usd) END, AVG(latency_ms)"
        " FROM llm_usage WHERE created_at >= date('now', ?)"
        " GROUP BY day, provider, model ORDER BY day DESC, provider, model",
        (f"-{int(days)} days",),
    ).fetchall()
    return [UsageRow(*r) for r in rows]
