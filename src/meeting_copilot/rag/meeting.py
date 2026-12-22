"""One meeting as the sources of an answer: for a question asked on the meeting's own page.

The archive is searched because it does not fit into a prompt. One meeting usually does, so
the model gets all of it, in order, and "какие задачи раздали?" sees every task instead of
the six chunks closest to the question. A source is one reply, or a few short ones, not a
search chunk: an answer keeps one quote per source, so two facts from the same minute of talk
would otherwise share one citation and lead to the same moment.

A meeting too long for that is searched like the archive, limited to itself, and the replies
under the best chunks become the sources; ``MeetingExcerpt.complete`` says which it was.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from meeting_copilot.db import read_snapshot, row_by_id
from meeting_copilot.kb.chunking import pack, transcript_line
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.kb.search import SearchHit, VectorIndex, search
from meeting_copilot.transcripts import StoredSegment, load_segments

MAX_MEETING_CHARS = 60_000  # about an hour of talk, ~20k tokens; a longer one is searched
SOURCE_WORDS = 15  # a source is full once it has this many
MAX_SOURCE_WORDS = 60  # a longer reply does not join the ones before it
MAX_REPLY_CHARS = 1200  # a longer reply is cut into several sources (prompt.MAX_SOURCE_CHARS)
SEARCH_K = 30  # chunks taken from a meeting that does not fit: about half the limit


@dataclass(frozen=True)
class MeetingExcerpt:
    hits: list[SearchHit]  # the sources, in the order they were said
    replies: list[list[StoredSegment]]  # the replies each of them is made of
    complete: bool  # False: only the parts of a long meeting closest to the question


def _cut_long(segments: Sequence[StoredSegment]) -> list[StoredSegment]:
    out: list[StoredSegment] = []
    for seg in segments:
        if len(seg.text) <= MAX_REPLY_CHARS:
            out.append(seg)
        else:
            out += [replace(seg, text=t) for t in pack([seg.text], max_chars=MAX_REPLY_CHARS)]
    return out


def _group(segments: Sequence[StoredSegment]) -> list[list[StoredSegment]]:
    """Neighbouring replies together, until there are SOURCE_WORDS of them."""
    groups: list[list[StoredSegment]] = []
    words = chars = 0
    for seg in segments:
        n, size = len(seg.text.split()), len(seg.text)
        joins = words < SOURCE_WORDS and words + n <= MAX_SOURCE_WORDS
        if groups and joins and chars + size <= MAX_REPLY_CHARS:
            groups[-1].append(seg)
            words, chars = words + n, chars + size
        else:
            groups.append([seg])
            words, chars = n, size
    return groups


def _closest(segments: list[StoredSegment], hits: Sequence[SearchHit]) -> list[list[StoredSegment]]:
    """The replies under ``hits``, in order, as runs: what was not said in a row must not
    look like it was."""
    spans = [(h.t_start or 0.0, h.t_end or 0.0) for h in hits]
    runs: list[list[StoredSegment]] = []
    in_a_row = False
    for seg in segments:
        wanted = any(start <= seg.t_start and seg.t_end <= end for start, end in spans)
        if wanted and in_a_row:
            runs[-1].append(seg)
        elif wanted:
            runs.append([seg])
        in_a_row = wanted
    return runs


def read_meeting(
    conn: sqlite3.Connection,
    embedder: Callable[[], Embedder],
    question: str,
    meeting_id: int,
    *,
    index: VectorIndex | None = None,
    workspaces: Sequence[str] | None = None,
) -> MeetingExcerpt:
    """What the model is given about ``meeting_id``; nothing when it is gone, empty or not in
    ``workspaces``. ``embedder`` is called only for a meeting that has to be searched: loading
    the model takes seconds."""
    with read_snapshot(conn):
        row = row_by_id(conn, "meetings", meeting_id)
        if row is None or (workspaces is not None and row["workspace"] not in workspaces):
            return MeetingExcerpt([], [], True)
        segments = [s for s in load_segments(conn, meeting_id) if s.text.strip()]

    complete = sum(len(transcript_line(s)) + 1 for s in segments) <= MAX_MEETING_CHARS
    runs = [segments]
    if not complete:
        found = search(
            conn,
            embedder(),
            question,
            k=SEARCH_K,
            index=index,
            workspaces=workspaces,
            meeting_id=meeting_id,
        )
        runs = _closest(segments, found)

    hits: list[SearchHit] = []
    replies: list[list[StoredSegment]] = []
    room = MAX_MEETING_CHARS
    for group in (g for run in runs for g in _group(_cut_long(run))):
        text = redact_secrets("\n".join(transcript_line(s) for s in group))
        room -= len(text) + 1
        if room < 0 and not complete:  # replies of many pages: keep what fits
            break
        replies.append(group)
        hits.append(
            SearchHit(
                chunk_id=0,
                score=1.0,
                text=text,
                kind="meeting",
                source_id=meeting_id,
                source_title=row["title"],
                source_date=row["started_at"],
                t_start=group[0].t_start,
                t_end=max(s.t_end for s in group),
                page=None,
                section=None,
                fts_rank=None,
                vector_rank=None,
                vector_score=None,
            )
        )
    return MeetingExcerpt(hits, replies, complete)
