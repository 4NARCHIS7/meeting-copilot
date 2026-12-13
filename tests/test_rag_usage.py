import pytest

from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.rag.llm import Usage
from meeting_copilot.rag.usage import (
    CLAUDE_PRICES,
    FREE,
    cost_usd,
    price_for,
    record,
    spent_today,
    summary,
)


def test_prices():
    s = load_settings()
    assert price_for("ollama", "qwen3:14b", s) == FREE
    assert price_for("claude", "claude-sonnet-5-5", s) == CLAUDE_PRICES["claude-sonnet-5-5"]
    assert price_for("openai-compatible", "gemini-x", s) is None  # unknown: no guessing
    s2 = load_settings(llm_price_input_per_mtok=0.3, llm_price_output_per_mtok=2.5)
    assert price_for("openai-compatible", "gemini-x", s2).output == 2.5


def test_openrouter_claude_models_cost_what_anthropic_charges():
    s = load_settings()
    haiku = price_for("openrouter", "anthropic/claude-haiku-5.5", s)
    assert haiku == CLAUDE_PRICES["claude-haiku-5-5"]
    assert (haiku.input, haiku.output) == (0.10, 0.50)  # openrouter.ai/api/v1/models
    assert (
        price_for("openrouter", "anthropic/claude-sonnet-5.5", s)
        == CLAUDE_PRICES["claude-sonnet-5-5"]
    )
    # Other models and variants: unknown, so no guessing (the batch tier costs half).
    assert price_for("openrouter", "anthropic/claude-haiku-5.5:batch", s) is None
    assert price_for("openrouter", "openai/gpt-x", s) is None
    assert price_for("openrouter", "claude-haiku-5-5", s) is None
    # A prompt over 100k tokens costs more on Haiku 5.5, under either name.
    long = Usage(input_tokens=150_000, output_tokens=0)
    assert cost_usd(long, haiku, "anthropic/claude-haiku-5.5") == pytest.approx(0.075)
    assert cost_usd(long, haiku, "claude-haiku-5-5") == pytest.approx(0.075)


def test_every_claude_model_has_a_price():
    """Any model can be compared on price: platform.claude.com pricing, 2026-12-13."""
    s = load_settings()
    expected = {
        "claude-fable-5-2": (8.0, 40.0, 10.0, 0.20),
        "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
        "claude-opus-4-7": (5.0, 25.0, 6.25, 0.50),
        "claude-sonnet-5": (2.0, 10.0, 2.50, 0.20),
        "claude-sonnet-4-6": (3.0, 15.0, 3.75, 0.30),
        "claude-haiku-4-5": (1.0, 5.0, 1.25, 0.10),
    }
    for model, (inp, out, write, read) in expected.items():
        price = price_for("claude", model, s)
        assert (price.input, price.output, price.cache_write, price.cache_read) == (
            inp,
            out,
            write,
            read,
        ), model
    # Pinned snapshots and OpenRouter's names cost the same as the model itself.
    assert price_for("claude", "claude-haiku-4-5-20251001", s) == CLAUDE_PRICES["claude-haiku-4-5"]
    assert (
        price_for("openrouter", "anthropic/claude-opus-4.7", s) == CLAUDE_PRICES["claude-opus-4-7"]
    )
    assert price_for("claude", "claude-unreleased-9", s) is None


def test_cost_calculation():
    usage = Usage(input_tokens=10_000, output_tokens=500, cache_read_tokens=1000)
    sonnet = CLAUDE_PRICES["claude-sonnet-5-5"]
    assert cost_usd(usage, sonnet) == pytest.approx((10_000 * 2 + 500 * 10 + 1000 * 0.1) / 1e6)
    assert cost_usd(usage, None) is None


def test_haiku_long_prompt_tier():
    haiku = CLAUDE_PRICES["claude-haiku-5-5"]
    short = cost_usd(Usage(100_000, 0), haiku, "claude-haiku-5-5")
    long = cost_usd(Usage(100_001, 0), haiku, "claude-haiku-5-5")
    assert short == pytest.approx(0.01) and long == pytest.approx(100_001 * 0.5 / 1e6)


def test_ledger_and_summary():
    conn = open_db(":memory:")
    for cost in (0.01, 0.02):
        record(
            conn,
            purpose="answer",
            provider="claude",
            model="claude-haiku-5-5",
            usage=Usage(100, 10),
            cost=cost,
            latency_ms=900,
            ttft_ms=300,
            outcome="answered",
        )
    record(
        conn,
        purpose="eval",
        provider="openai-compatible",
        model="g",
        usage=Usage(5, 5),
        cost=None,
        latency_ms=100,
        ttft_ms=None,
        outcome="answered",
    )
    assert spent_today(conn) == pytest.approx(0.03)
    rows = {(r.provider, r.model): r for r in summary(conn)}
    haiku = rows[("claude", "claude-haiku-5-5")]
    assert (haiku.calls, haiku.input_tokens, haiku.cost_usd) == (2, 200, pytest.approx(0.03))
    assert rows[("openai-compatible", "g")].cost_usd is None  # unknown price stays unknown
