"""Claude through the official Anthropic SDK, with native citations.

Every source is a separate ``document`` block with citations enabled. Claude then attaches
citations to its text, and each carries ``cited_text`` - an exact span of that document -
so quotes are checkable by construction (we still verify them, see ``rag.citations``).
``cited_text`` is not billed as output tokens.

Live answers need a fast first token, so thinking is switched off where the model allows
it (Haiku 5.5 and Sonnet 5: "disabled"; Sonnet 5.5: "between_tools", i.e. no up-front
thinking) and effort is "low". Fable and Opus 5.5 cannot turn thinking off, only lower
effort; Opus 4.x and Sonnet 4.6 do not think unless asked. Server-side refusal fallbacks are
enabled where the API offers them (Fable 5.1/5.2, Opus 5/5.5, Sonnet 5.5). Every model the
API serves gets options here, so models can be compared on equal terms (``mc rag-eval
--model``); an unlisted one is called with the API's defaults.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import anthropic
import httpx2

from meeting_copilot.rag.llm import (
    CitationDelta,
    Finished,
    LLMError,
    LLMEvent,
    LLMRequest,
    TextDelta,
    Usage,
    claude_name,
)
from meeting_copilot.rag.prompt import SUSPICIOUS_NOTE, SYSTEM_NATIVE_CITATIONS

_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Per-model request options for low-latency answers (platform.claude.com, checked 2026-12-13).
_LOW: dict[str, Any] = {"output_config": {"effort": "low"}}
_LOW_FALLBACK: dict[str, Any] = {**_LOW, "fallbacks": "default"}
_MODEL_OPTIONS: dict[str, dict[str, Any]] = {
    "claude-fable-5-2": _LOW_FALLBACK,
    "claude-mythos-5-2": _LOW_FALLBACK,
    "claude-fable-5-1": _LOW_FALLBACK,
    "claude-mythos-5-1": _LOW_FALLBACK,
    "claude-fable-5": _LOW,
    "claude-mythos-5": _LOW,
    "claude-opus-5-5": _LOW_FALLBACK,
    "claude-opus-5": _LOW_FALLBACK,
    "claude-opus-4-8": _LOW,
    "claude-opus-4-7": _LOW,
    "claude-opus-4-6": _LOW,
    "claude-opus-4-5": _LOW,
    "claude-sonnet-5-5": {"thinking": {"type": "between_tools"}, **_LOW_FALLBACK},
    "claude-sonnet-5": {"thinking": {"type": "disabled"}, **_LOW},
    "claude-sonnet-4-6": _LOW,
    "claude-haiku-5-5": {"thinking": {"type": "disabled"}, **_LOW},
    # claude-haiku-4-5: no options. It rejects `effort` and does not think unless asked.
}


def _documents(request: LLMRequest) -> list[dict[str, Any]]:
    docs = []
    for s in request.sources:
        doc: dict[str, Any] = {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": s.text or " "},
            "title": f"[{s.number}] {s.citation}",
            "citations": {"enabled": True},
        }
        if s.suspicious:
            doc["context"] = SUSPICIOUS_NOTE  # visible to the model, never citable
        docs.append(doc)
    return docs


class ClaudeLLM:
    provider = "claude"
    native_citations = True
    local = False

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        timeout_s: float,
        max_retries: int = 2,
        client: anthropic.Anthropic | None = None,  # tests inject a client on a mock transport
    ):
        self.model = model
        # api_key=None lets the SDK find ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = client or anthropic.Anthropic(
            api_key=api_key,
            timeout=timeout_s,
            max_retries=max_retries,  # SDK backs off itself
        )

    @property
    def has_credentials(self) -> bool:
        """A key, a token or a profile was found. Without one the SDK fails only when a
        request is sent, with a TypeError rather than an API error."""
        c = self._client
        return bool(c.api_key or c.auth_token or c.credentials is not None)

    def stream(self, request: LLMRequest) -> Iterator[LLMEvent]:
        options = dict(_MODEL_OPTIONS.get(claude_name(self.model), {}))
        fallbacks = options.pop("fallbacks", None)
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_output_tokens,
            # A cache breakpoint after the system prompt: it is the same for every answer
            # (and every live summary refresh), so repeated calls read it from the prompt
            # cache. Below the model's minimum cacheable length it is simply not cached.
            "system": [
                {
                    "type": "text",
                    "text": request.system or SYSTEM_NATIVE_CITATIONS,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        *_documents(request),
                        {"type": "text", "text": f"Вопрос: {request.question}"},
                    ],
                }
            ],
            **options,
        }
        api: Any  # the beta and the plain Messages API take the same stream() call
        if fallbacks:
            api = self._client.beta.messages
            params.update(betas=[_FALLBACK_BETA], fallbacks=fallbacks)
        else:
            api = self._client.messages
        begun = False  # has the answer started? Then a lost connection broke it off
        try:
            with api.stream(**params) as stream:
                for event in stream:
                    begun = True
                    if event.type != "content_block_delta":
                        continue
                    delta = event.delta
                    if delta.type == "text_delta" and delta.text:
                        yield TextDelta(delta.text, block=event.index)
                    elif delta.type == "citations_delta":
                        citation = delta.citation
                        index = getattr(citation, "document_index", None)
                        if index is not None:
                            yield CitationDelta(index + 1, citation.cited_text, block=event.index)
                final = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise LLMError(
                "Claude: no valid API key (set MC_LLM_API_KEY or ANTHROPIC_API_KEY)"
            ) from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Claude: unknown model {self.model!r}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            # Since anthropic 2.17 the SDK also wraps a connection lost mid-stream this way.
            if begun:
                raise LLMError("Claude: the connection broke off mid-answer") from exc
            raise LLMError("Claude: cannot reach the API") from exc
        except anthropic.APIError as exc:  # e.g. a response that does not parse
            raise LLMError(f"Claude: {type(exc).__name__}") from exc
        # Failures the SDK does not turn into its own errors. Everything else that leaves
        # stream() is an LLMError, so the answer ends with an error event and the budget
        # reservation is settled, instead of the response breaking off mid-stream.
        except httpx2.HTTPError as exc:  # the same, from SDKs before 2.17
            raise LLMError("Claude: the connection broke off mid-answer") from exc
        except AssertionError as exc:  # get_final_message(): the stream had no message
            raise LLMError("Claude: the answer stream ended before the message") from exc
        except TypeError as exc:
            if "authentication method" not in str(exc):
                raise  # a bug, not a provider failure
            raise LLMError(
                "Claude: no API key (set MC_CLAUDE_API_KEY or ANTHROPIC_API_KEY)"
            ) from exc
        u = final.usage
        yield Finished(
            Usage(
                input_tokens=u.input_tokens or 0,
                output_tokens=u.output_tokens or 0,
                cache_read_tokens=getattr(u, "cache_read_input_tokens", None) or 0,
                cache_write_tokens=getattr(u, "cache_creation_input_tokens", None) or 0,
            ),
            final.stop_reason or "end_turn",
            final.model or self.model,
        )
