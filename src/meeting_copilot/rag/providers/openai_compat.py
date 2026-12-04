"""Any OpenAI-compatible /chat/completions API: Ollama locally, Gemini, OpenRouter, vLLM...

Streams Server-Sent Events with httpx. Citations are not native here: the model writes
"[N]" markers and a quote list, verified afterwards by ``rag.citations``.
Reasoning models (Qwen3, DeepSeek-R1) may put their thinking in "<think>...</think>" or in
a separate delta field; both are dropped so that only the answer reaches the user.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator

import httpx

from meeting_copilot.rag.llm import (
    Finished,
    LLMError,
    LLMEvent,
    LLMRequest,
    TextDelta,
    Usage,
    estimate_tokens,
)
from meeting_copilot.rag.prompt import SYSTEM_MARKERS, user_message_with_markers

_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"


class _ThinkFilter:
    """Removes <think>...</think> from a stream whose tags may be split across chunks."""

    def __init__(self) -> None:
        self.inside = False
        self.pending = ""

    def feed(self, text: str) -> str:
        self.pending += text
        out = []
        while self.pending:
            tag = _THINK_CLOSE if self.inside else _THINK_OPEN
            idx = self.pending.find(tag)
            if idx >= 0:
                if not self.inside:
                    out.append(self.pending[:idx])
                self.pending = self.pending[idx + len(tag) :]
                self.inside = not self.inside
                continue
            # Keep a possible partial tag at the end for the next chunk.
            keep = next(
                (k for k in range(len(tag) - 1, 0, -1) if self.pending.endswith(tag[:k])), 0
            )
            emit = self.pending[: len(self.pending) - keep]
            if not self.inside:
                out.append(emit)
            self.pending = self.pending[len(self.pending) - keep :]
            break
        return "".join(out)

    def flush(self) -> str:
        rest, self.pending = ("" if self.inside else self.pending), ""
        return rest


def _usage(u: dict) -> Usage:
    """Reasoning ("thinking") tokens are billed as output. Some servers count them inside
    completion_tokens, others only in total_tokens: take whichever is larger."""
    prompt = int(u.get("prompt_tokens") or 0)
    completion = int(u.get("completion_tokens") or 0)
    total = int(u.get("total_tokens") or 0)
    output = max(completion, total - prompt)
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return Usage(input_tokens=prompt - cached, output_tokens=output, cache_read_tokens=cached)


RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


class _Retryable(Exception):  # internal control flow, never escapes this module
    def __init__(self, message: str, wait: float | None = None):
        super().__init__(message)
        self.message = message
        self.wait = wait


def _error_message(provider: str, status: int, raw: str) -> str:
    """The API's own message (Google wraps it in a list), not a wall of JSON."""
    try:
        data = json.loads(raw)
        data = data[0] if isinstance(data, list) else data
        message = str(data["error"]["message"])
    except (ValueError, KeyError, IndexError, TypeError):
        message = raw
    return f"{provider} HTTP {status}: {' '.join(message.split())[:240]}"


def _suggested_wait(response: httpx.Response, raw: str) -> float | None:
    """Seconds the server asks us to wait: Retry-After header or Google's retryDelay."""
    header = response.headers.get("retry-after")
    if header and header.replace(".", "", 1).isdigit():
        return float(header)
    match = _RETRY_DELAY.search(raw)
    return float(match.group(1)) if match else None


def _stream_error(provider: str, error: object) -> Exception:
    """A failure reported inside the stream after HTTP 200 (OpenRouter: the upstream
    provider dropped out). Retried like the same HTTP status, but only before any text."""
    code = error.get("code") if isinstance(error, dict) else None
    message = error.get("message", "") if isinstance(error, dict) else error
    text = f"{provider} stream error {code}: {' '.join(str(message).split())[:240]}"
    return _Retryable(text) if code in RETRY_STATUSES else LLMError(text)


class OpenAICompatibleLLM:
    """Retries overload / rate-limit answers (429, 5xx) and network hiccups with exponential
    backoff, honouring the wait the server suggests - but only before any text has been
    streamed: a half-shown answer is never silently restarted."""

    native_citations = False

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str,
        api_key: str | None,
        timeout_s: float,
        local: bool,
        reasoning_effort: str | None = None,
        extra_body: dict | None = None,  # provider-specific request fields (OpenRouter)
        max_retries: int = 3,
        backoff_s: float = 1.0,
        max_wait_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,  # tests inject a mock transport
        sleep=time.sleep,  # tests replace waiting with a no-op
    ):
        self.provider = provider
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.local = local
        self.reasoning_effort = reasoning_effort
        self.extra_body = dict(extra_body or {})
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.max_wait_s = max_wait_s
        self.retries_done = 0  # for diagnostics and tests
        self._sleep = sleep
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=5.0), headers=headers, transport=transport
        )

    def stream(self, request: LLMRequest) -> Iterator[LLMEvent]:
        user = user_message_with_markers(request.question, request.sources)
        system = request.system or SYSTEM_MARKERS  # callers (summaries...) bring their own
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": request.max_output_tokens,
            "temperature": 0,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        body.update(self.extra_body)
        attempt = 0
        while True:
            produced: list[str] = []
            try:
                yield from self._attempt(body, system + user, produced)
                return
            except _Retryable as exc:
                if produced or attempt >= self.max_retries:
                    raise LLMError(exc.message) from None
                wait = exc.wait if exc.wait is not None else self.backoff_s * 2**attempt
                self._sleep(min(wait, self.max_wait_s))
                attempt += 1
                self.retries_done += 1

    def _attempt(self, body: dict, prompt: str, produced: list[str]) -> Iterator[LLMEvent]:
        usage: Usage | None = None
        stop_reason = "end_turn"
        think = _ThinkFilter()
        try:
            with self._client.stream(
                "POST", f"{self.base_url}/chat/completions", json=body
            ) as response:
                if response.status_code >= 400:
                    raw = response.read().decode("utf-8", "replace")
                    message = _error_message(self.provider, response.status_code, raw)
                    if response.status_code in RETRY_STATUSES:
                        raise _Retryable(message, _suggested_wait(response, raw))
                    raise LLMError(message)
                for line in response.iter_lines():
                    if not line.startswith("data:"):  # also ": keep-alive" comments
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise _stream_error(self.provider, chunk["error"])
                    if chunk.get("usage"):
                        usage = _usage(chunk["usage"])
                    for choice in chunk.get("choices") or []:
                        text = (choice.get("delta") or {}).get("content") or ""
                        visible = think.feed(text)
                        if visible:
                            produced.append(visible)
                            yield TextDelta(visible)
                        if choice.get("finish_reason") == "length":
                            stop_reason = "max_tokens"
                        elif choice.get("finish_reason") == "error":
                            raise LLMError(f"{self.provider}: the answer stopped with an error")
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            raise _Retryable(
                f"{self.provider} at {self.base_url}: {exc.__class__.__name__}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.provider} at {self.base_url}: {exc.__class__.__name__}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"{self.provider}: malformed streaming response") from exc
        tail = think.flush()
        if tail:
            produced.append(tail)
            yield TextDelta(tail)
        if usage is None:  # some servers ignore include_usage: estimate, and say so
            usage = Usage(
                estimate_tokens(prompt),
                estimate_tokens("".join(produced)),
                estimated=True,
            )
        yield Finished(usage, stop_reason, self.model)
