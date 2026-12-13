"""Provider-neutral language-model interface for grounded answers.

A provider receives the question and numbered sources and streams back events:
* ``TextDelta``      - a piece of answer text, shown live (provisional until verified);
* ``CitationDelta``  - a native citation (Claude): the exact quoted text of source N,
                       attached to the text streamed so far;
* ``Finished``       - token usage and why generation stopped.
Providers without native citations write "[N]" markers and a quote list instead; both
forms end up in the same server-side verification (``rag.citations``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from meeting_copilot.config import LLMProviderName, Settings


@dataclass(frozen=True)
class Source:
    number: int  # 1-based, as the model sees it
    citation: str  # "Планёрка (2026-11-10), 00:04–02:33" - where the text comes from
    text: str  # what may be quoted
    suspicious: bool = False  # contains text that looks like instructions to an AI


@dataclass(frozen=True)
class LLMRequest:
    system: str
    question: str
    sources: list[Source]
    max_output_tokens: int


@dataclass(frozen=True)
class TextDelta:
    text: str
    block: int = 0  # content block index: native citations belong to one block of text


@dataclass(frozen=True)
class CitationDelta:
    source_number: int
    quote: str
    block: int = 0


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    estimated: bool = False  # the API reported no usage; counted from text length


@dataclass(frozen=True)
class Finished:
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = "end_turn"  # end_turn | max_tokens | refusal | ...
    model: str = ""


LLMEvent = TextDelta | CitationDelta | Finished


class LLMError(RuntimeError):
    """The provider failed (network, authentication, bad model name...)."""


class LLMProvider(Protocol):
    provider: str  # "claude", "ollama", ...: written to the usage ledger
    model: str
    native_citations: bool  # True: citations arrive as CitationDelta, no quote list needed
    local: bool  # True: runs on this machine and costs nothing

    def stream(self, request: LLMRequest) -> Iterator[LLMEvent]: ...


def estimate_tokens(text: str) -> int:
    """Rough count for display and for APIs that report no usage: ~3 characters per token
    for mixed Russian / English text."""
    return max(1, len(text) // 3)


def token_upper_bound(text: str) -> int:
    """A count the real one never exceeds: byte-level tokenizers make at most one token per
    UTF-8 byte. For budget reservations, where ``estimate_tokens`` could be beaten by text
    written to be expensive (rare characters, emoji: several tokens per character)."""
    return max(1, len(text.encode("utf-8")))


OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434/v1"
CLAUDE_DEFAULT_MODEL = "claude-haiku-5-5"  # fastest and cheapest Claude; others: MC_LLM_MODEL
_DATE_SUFFIX = re.compile(r"-\d{8}$")


def claude_name(model: str) -> str:
    """Anthropic's model name, also for OpenRouter's "anthropic/claude-haiku-5.5" and for
    pinned snapshots such as "claude-haiku-4-5-20251001"."""
    return _DATE_SUFFIX.sub("", model.removeprefix("anthropic/").replace(".", "-"))


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
# Measured on bench/kb (docs/decisions/0003): fast and stable; gemini-3.8-flash hit free-tier
# quota and overload (HTTP 429 / 503) during the same tests. Override with MC_LLM_MODEL.
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_DEFAULT_EFFORT = "low"  # Gemini 3 cannot turn thinking off; keep it short for speed
OPENROUTER_URL = "https://openrouter.ai/api/v1"
# The same Haiku 5.5 as the `claude` provider, without native citations (markers instead).
OPENROUTER_DEFAULT_MODEL = "anthropic/claude-haiku-5.5"


def openrouter_options(effort: str | None) -> dict[str, Any]:
    """Request fields only OpenRouter knows.

    * Live answers need a fast first token, so thinking is off unless
      MC_LLM_REASONING_EFFORT asks for it (a model that cannot turn it off, such as
      Opus 5.5, needs an effort there).
    * Prompts go only to upstream providers that do not collect them: in the public demo
      they are visitors' questions.
    """
    reasoning = {"effort": effort} if effort and effort != "none" else {"enabled": False}
    return {"reasoning": reasoning, "provider": {"data_collection": "deny"}}


def api_key_for(settings: Settings, provider: LLMProviderName) -> str | None:
    """The provider's own key if set, else the generic MC_LLM_API_KEY."""
    specific = {
        LLMProviderName.GEMINI: settings.gemini_api_key,
        LLMProviderName.CLAUDE: settings.claude_api_key,
        LLMProviderName.OPENROUTER: settings.openrouter_api_key,
    }.get(provider)
    secret = specific or settings.llm_api_key
    return secret.get_secret_value() if secret else None


def create_llm(settings: Settings) -> LLMProvider:
    name = settings.llm_provider
    key = api_key_for(settings, name)
    if name is LLMProviderName.FAKE:
        from meeting_copilot.rag.providers.fake import FakeLLM

        return FakeLLM()
    if name is LLMProviderName.CLAUDE:
        from meeting_copilot.rag.providers.claude import ClaudeLLM

        claude = ClaudeLLM(
            model=settings.llm_model or CLAUDE_DEFAULT_MODEL,
            api_key=key,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
        if not claude.has_credentials:  # like the other providers: fail here, not mid-answer
            raise LLMError(
                "No Claude key: put MC_CLAUDE_API_KEY=... into .env"
                " (or set ANTHROPIC_API_KEY, or log in with `ant auth login`)"
            )
        return claude
    from meeting_copilot.rag.providers.openai_compat import OpenAICompatibleLLM

    if name is LLMProviderName.GEMINI:
        if not key:
            raise LLMError("No Gemini key: put MC_GEMINI_API_KEY=... into .env")
        return OpenAICompatibleLLM(
            provider="gemini",
            model=settings.llm_model or GEMINI_DEFAULT_MODEL,
            base_url=settings.llm_base_url or GEMINI_URL,
            api_key=key,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
            local=False,
            reasoning_effort=settings.llm_reasoning_effort or GEMINI_DEFAULT_EFFORT,
        )
    if name is LLMProviderName.OPENROUTER:
        if not key:
            raise LLMError("No OpenRouter key: put MC_OPENROUTER_API_KEY=... into .env")
        return OpenAICompatibleLLM(
            provider="openrouter",
            model=settings.llm_model or OPENROUTER_DEFAULT_MODEL,
            base_url=settings.llm_base_url or OPENROUTER_URL,
            api_key=key,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
            local=False,
            extra_body=openrouter_options(settings.llm_reasoning_effort),
        )
    if not settings.llm_model:
        raise LLMError(
            f"MC_LLM_MODEL is required for {name.value}, e.g. a model you pulled with `ollama pull`"
        )
    if name is LLMProviderName.OLLAMA:
        return OpenAICompatibleLLM(
            provider="ollama",
            model=settings.llm_model,
            base_url=settings.llm_base_url or OLLAMA_DEFAULT_URL,
            api_key=key,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
            local=True,
            reasoning_effort=settings.llm_reasoning_effort,
        )
    if not settings.llm_base_url:
        raise LLMError("MC_LLM_BASE_URL is required for openai-compatible")
    return OpenAICompatibleLLM(
        provider="openai-compatible",
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=key,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        local=False,
        reasoning_effort=settings.llm_reasoning_effort,
    )
