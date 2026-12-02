"""Token and cost ledger, prices and the daily budget.

Every model call is logged with tokens, cost, latency and outcome - never the question or
the answer. The daily budget is checked before a paid call using a worst-case estimate
(full prompt + max_output_tokens), so a single request cannot overshoot it by much.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, date, datetime

from meeting_copilot.config import Settings
from meeting_copilot.rag.llm import Usage


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float


FREE = Price(0.0, 0.0, 0.0, 0.0)

# platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-01); 5-minute cache writes.
CLAUDE_PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(4.0, 20.0, 5.0, 0.20),
    "claude-sonnet-5-5": Price(2.0, 10.0, 2.50, 0.10),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.125, 0.01),
}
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
    if provider == "claude" and model in CLAUDE_PRICES:
        return CLAUDE_PRICES[model]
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
    if model == "claude-haiku-5-5" and prompt > HAIKU_LONG_PROMPT_TOKENS:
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
) -> None:
    with conn:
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
