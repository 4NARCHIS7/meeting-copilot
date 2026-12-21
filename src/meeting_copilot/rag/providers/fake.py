"""Offline language model for tests and model-free demos.

Default behaviour is an "extractive" answer: the source sentence sharing the most word
stems with the question, quoted verbatim with a [N] marker - or NO_ANSWER when nothing
overlaps. ``script`` replaces that with fixed outputs, which tests use to imitate a model
that hallucinates, cites a source that does not exist or obeys a planted instruction.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from meeting_copilot.kb.text import stems
from meeting_copilot.rag.llm import (
    Finished,
    LLMEvent,
    LLMRequest,
    TextDelta,
    Usage,
    estimate_tokens,
)
from meeting_copilot.rag.prompt import NO_ANSWER, QUOTES_HEADER, user_message_with_markers

_SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
_TIMESTAMP_PREFIX = re.compile(r"^\[\d+:\d{2}(?::\d{2})?\]\s*[^:]{1,40}:\s*")


class FakeLLM:
    provider = "fake"
    model = "fake-extractive"
    native_citations = False
    local = True

    def __init__(
        self,
        script: list[str] | None = None,
        chunk_chars: int = 12,
        stop_reasons: list[str] | None = None,  # one per answer; "end_turn" after the last
    ):
        self.script = list(script or [])
        self.chunk_chars = chunk_chars
        self.stop_reasons = list(stop_reasons or [])
        self.requests: list[LLMRequest] = []

    def _extractive(self, request: LLMRequest) -> str:
        wanted = set(stems(request.question))
        best: tuple[int, int, str] | None = None
        for source in request.sources:
            for raw in _SENTENCE.split(source.text):
                sentence = _TIMESTAMP_PREFIX.sub("", raw.strip())
                score = len(wanted & set(stems(sentence)))
                if sentence and (best is None or score > best[0]):
                    best = (score, source.number, sentence)
        if best is None or best[0] == 0:
            return NO_ANSWER
        _, number, sentence = best
        return f"{sentence} [{number}]\n\n{QUOTES_HEADER}\n[{number}] «{sentence}»"

    def stream(self, request: LLMRequest) -> Iterator[LLMEvent]:
        self.requests.append(request)
        text = self.script.pop(0) if self.script else self._extractive(request)
        for i in range(0, len(text), self.chunk_chars):
            yield TextDelta(text[i : i + self.chunk_chars])
        prompt = request.system + user_message_with_markers(request.question, request.sources)
        yield Finished(
            Usage(estimate_tokens(prompt), estimate_tokens(text), estimated=True),
            self.stop_reasons.pop(0) if self.stop_reasons else "end_turn",
            self.model,
        )
