"""Hybrid search: full-text (BM25 over stems) + vectors (cosine), fused with RRF.

Why both: full-text finds exact identifiers and rare words ("INC-4821", "порт 8443") that
embeddings blur; embeddings find paraphrases and other languages ("когда выйдет версия"
vs "релиз перенесли") that share no words. Reciprocal Rank Fusion combines the two rank
lists without having to calibrate BM25 scores against cosines:

    score(chunk) = sum over lists of weight / (60 + rank in that list)

A third list holds chunks that contain every identifier of the question (a token with a
digit: "INC-4821", "8443") with weight 2, so an exact match found only by full text is not
outranked by chunks that are merely similar in both lists.

Vectors are searched by brute force in numpy: a year of meetings is tens of thousands of
chunks, a matrix of a few dozen MB, one matrix-vector product per query.

``workspaces`` limits both lists to some workspaces (the demo: the shared archive plus the
visitor's own sandbox); chunks of other workspaces are never candidates, not merely hidden.
``meeting_id`` limits them to one meeting in the same way.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from meeting_copilot.constants import MAX_QUERY_CHARS
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.kb.store import check_embedding_model
from meeting_copilot.kb.text import fts_query, stems
from meeting_copilot.transcripts import format_timestamp

RRF_K = 60
CANDIDATES = 30


class Mode(StrEnum):
    HYBRID = "hybrid"
    FTS = "fts"
    VECTOR = "vector"


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    score: float  # RRF score in hybrid mode, -BM25 in fts mode, cosine in vector mode
    text: str
    kind: str  # "meeting" | "document" | "live" (the meeting going on right now)
    source_id: int
    source_title: str
    source_date: str | None
    t_start: float | None
    t_end: float | None
    page: int | None
    section: str | None
    fts_rank: int | None  # 1-based position in the full-text list, None if not there
    vector_rank: int | None
    vector_score: float | None
    document_kind: str | None = None  # "pdf", "pptx", ...: says what ``page`` counts
    identifier_match: bool = False

    @property
    def citation(self) -> str:
        """Where the text comes from, in the form an answer will quote it."""
        if self.kind in ("meeting", "live"):
            date = f" ({self.source_date[:10]})" if self.source_date else ""
            span = ""
            if self.t_start is not None:
                span = f", {format_timestamp(self.t_start)}"
                if self.t_end is not None and self.t_end > self.t_start:
                    span += f"–{format_timestamp(self.t_end)}"
            return f"{self.source_title}{date}{span}"
        if self.page is not None:
            unit = "слайд" if self.document_kind == "pptx" else "стр."
            where = f"{self.source_title}, {unit} {self.page}"
            # A slide's title says more than its number; a PDF page has no section.
            return f"{where} › {self.section}" if self.section else where
        if self.section:
            return f"{self.source_title} › {self.section}"
        return self.source_title


@dataclass(frozen=True)
class _Snapshot:
    version: str | None
    ids: np.ndarray  # chunk ids, ascending; row i of the matrix belongs to ids[i]
    matrix: np.ndarray
    workspaces: np.ndarray  # workspace of each row
    meetings: np.ndarray  # the meeting each row belongs to, 0 for a document's chunk
    deletes: str | None = None  # kb_meta counters when it was taken (migration 0010)
    rewrites: str | None = None


_EMPTY = _Snapshot(
    None,
    np.zeros(0, dtype=np.int64),
    np.zeros((0, 0), dtype=np.float32),
    np.zeros(0, dtype=object),
    np.zeros(0, dtype=np.int64),
)

_INDEX_KEYS = ("index_version", "index_deletes", "index_rewrites")
_VECTORS = (
    "SELECT v.chunk_id, v.vector, c.workspace, COALESCE(c.meeting_id, 0) FROM chunk_vectors v"
    " JOIN chunks c ON c.id = v.chunk_id WHERE v.chunk_id > ? ORDER BY v.chunk_id"
)


class VectorIndex:
    """All chunk vectors in one numpy matrix, brought up to date when the index moves.

    Shared by concurrent requests: an update builds a new immutable snapshot and swaps it
    in under a lock, and every search works on one snapshot, so ids and vectors always
    belong together and two threads never load the same version twice.

    After a write only what changed is read: chunk ids only grow, so new chunks are the ids
    above the last one loaded, and deleted chunks are dropped by their ids. A vector
    rewritten in place (another model) makes it read everything again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = _EMPTY
        self.full_loads = 0  # how many times every vector was read (tests, benchmarks)

    def snapshot(self, conn: sqlite3.Connection) -> _Snapshot:
        rows = conn.execute(
            "SELECT key, value FROM kb_meta WHERE key IN (?, ?, ?)", _INDEX_KEYS
        ).fetchall()
        meta = dict(rows)
        version = meta.get("index_version")
        current = self._snapshot
        if version == current.version:
            return current
        with self._lock:
            current = self._snapshot
            if version == current.version:  # another thread loaded it while we waited
                return current
            # Counters first, rows second: if a write lands in between, the snapshot is
            # labelled older than its rows and is brought up to date on the next search.
            deletes, rewrites = meta.get("index_deletes"), meta.get("index_rewrites")
            if current.version is None or rewrites != current.rewrites:
                fresh = self._load(conn, _EMPTY, after=0)
                self.full_loads += 1
            else:
                kept = current
                if deletes != current.deletes:
                    kept = self._without_deleted(conn, current)
                last = int(current.ids[-1]) if len(current.ids) else 0
                fresh = self._load(conn, kept, after=last)
            self._snapshot = _Snapshot(
                version,
                fresh.ids,
                fresh.matrix,
                fresh.workspaces,
                fresh.meetings,
                deletes,
                rewrites,
            )
            return self._snapshot

    @staticmethod
    def _without_deleted(conn: sqlite3.Connection, snap: _Snapshot) -> _Snapshot:
        """The snapshot minus chunks that are gone: only their ids are read."""
        if not len(snap.ids):
            return snap
        last = int(snap.ids[-1])
        query = "SELECT chunk_id FROM chunk_vectors WHERE chunk_id <= ?"
        alive = np.fromiter((r[0] for r in conn.execute(query, (last,))), dtype=np.int64)
        keep = np.isin(snap.ids, alive, assume_unique=True)
        if keep.all():
            return snap
        return _Snapshot(
            snap.version,
            snap.ids[keep],
            snap.matrix[keep],
            snap.workspaces[keep],
            snap.meetings[keep],
        )

    @staticmethod
    def _load(conn: sqlite3.Connection, base: _Snapshot, *, after: int) -> _Snapshot:
        """``base`` plus the vectors of chunks with ids above ``after``."""
        rows = conn.execute(_VECTORS, (after,)).fetchall()
        if not rows:
            return base
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        matrix = np.stack([np.frombuffer(r[1], dtype="<f4") for r in rows])
        workspaces = np.array([r[2] for r in rows], dtype=object)
        meetings = np.array([r[3] for r in rows], dtype=np.int64)
        if len(base.ids):
            ids = np.concatenate([base.ids, ids])
            matrix = np.concatenate([base.matrix, matrix])
            workspaces = np.concatenate([base.workspaces, workspaces])
            meetings = np.concatenate([base.meetings, meetings])
        return _Snapshot(base.version, ids, matrix, workspaces, meetings)

    def refresh(self, conn: sqlite3.Connection) -> None:
        self.snapshot(conn)

    def top(
        self,
        conn: sqlite3.Connection,
        query_vector: np.ndarray,
        n: int,
        workspaces: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        meeting_id: int | None = None,
    ) -> list[tuple[int, float]]:
        want_meeting, want_doc = _kind_filter(kinds)
        if not want_meeting and not want_doc:
            return []
        snap = self.snapshot(conn)
        mask = np.ones(len(snap.ids), dtype=bool)
        if workspaces is not None:
            mask &= np.isin(snap.workspaces, list(workspaces))
        if meeting_id is not None:
            mask &= snap.meetings == meeting_id
        if want_meeting and not want_doc:
            mask &= snap.meetings != 0
        elif want_doc and not want_meeting:
            mask &= snap.meetings == 0
        rows = np.flatnonzero(mask)
        if not len(rows):
            return []
        # Score every row, then pick: indexing the matrix by rows first copies the matrix
        # on each query (at 50k chunks ~8x slower); picking from the scores copies a vector.
        scores = (snap.matrix @ query_vector.astype(np.float32))[rows]
        n = min(n, len(scores))
        best = np.argpartition(-scores, n - 1)[:n]
        best = best[np.argsort(-scores[best])]
        return [(int(snap.ids[rows[i]]), float(scores[i])) for i in best]


def _kind_filter(kinds: Sequence[str] | None) -> tuple[bool, bool]:
    if kinds is None:
        return True, True
    kind_set = set(kinds)
    return "meeting" in kind_set, "document" in kind_set


def _fts_top(
    conn: sqlite3.Connection,
    query: str,
    n: int,
    workspaces: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    meeting_id: int | None = None,
) -> list[tuple[int, float]]:
    want_meeting, want_doc = _kind_filter(kinds)
    if not want_meeting and not want_doc:
        return []
    match = fts_query(query)
    if match is None:
        return []
    if workspaces is None and want_meeting and want_doc and meeting_id is None:
        rows = conn.execute(
            "SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ?"
            " ORDER BY bm25(chunks_fts) LIMIT ?",
            (match, n),
        ).fetchall()
    else:
        clauses = ["chunks_fts MATCH ?"]
        params: list[object] = [match]
        if workspaces is not None:
            placeholders = ",".join("?" * len(workspaces))  # only "?" characters reach the SQL
            clauses.append(f"c.workspace IN ({placeholders})")
            params.extend(workspaces)
        if meeting_id is not None:
            clauses.append("c.meeting_id = ?")
            params.append(meeting_id)
        if want_meeting and not want_doc:
            clauses.append("c.meeting_id IS NOT NULL")
        elif want_doc and not want_meeting:
            clauses.append("c.document_id IS NOT NULL")
        params.append(n)
        sql = (
            "SELECT f.rowid, bm25(chunks_fts) FROM chunks_fts f"  # noqa: S608
            " JOIN chunks c ON c.id = f.rowid"
            f" WHERE {' AND '.join(clauses)}"
            " ORDER BY bm25(chunks_fts) LIMIT ?"
        )
        rows = conn.execute(sql, params).fetchall()
    return [(int(r[0]), -float(r[1])) for r in rows]  # bm25(): lower is better


_HYDRATE_SQL = (
    "SELECT c.id, c.text, c.meeting_id, c.document_id, c.t_start, c.t_end, c.page,"
    " c.section, m.title AS meeting_title, m.started_at AS meeting_date,"
    " d.name AS document_name, d.kind AS document_kind"
    " FROM chunks c LEFT JOIN meetings m ON m.id = c.meeting_id"
    " LEFT JOIN documents d ON d.id = c.document_id"
)


def _in_workspaces(column: str, workspaces: Sequence[str] | None) -> tuple[str, list[str]]:
    """SQL condition limiting ``column`` to ``workspaces`` (None: no limit)."""
    if workspaces is None:
        return "", []
    placeholders = ",".join("?" * len(workspaces))  # only "?" characters reach the SQL text
    return f" AND {column} IN ({placeholders})", list(workspaces)


def _hydrate(
    conn: sqlite3.Connection, ids: list[int], workspaces: Sequence[str] | None = None
) -> dict[int, sqlite3.Row]:
    """The chunks behind ``ids``, re-checked against ``workspaces`` in the same statement:
    an id from an older index snapshot may by now belong to another workspace."""
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))  # only "?" characters reach the SQL text
    scope_sql, scope_params = _in_workspaces("c.workspace", workspaces)
    sql = f"{_HYDRATE_SQL} WHERE c.id IN ({placeholders}){scope_sql}"
    rows = conn.execute(sql, [*ids, *scope_params]).fetchall()
    return {r["id"]: r for r in rows}


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    # Best cosine over the whole knowledge base (the vector top-1), not just over the hits:
    # a hit that came from full-text only has no vector score of its own.
    best_vector_score: float | None
    # Share of the question's word stems found in the best full-text chunk (0..1).
    lexical_coverage: float
    # A question term with a digit ("INC-4821", "8443", "p95") occurs verbatim in a chunk.
    identifier_match: bool


LEXICAL_TOP = 3  # full-text candidates inspected for lexical coverage
# An exact identifier match ("INC-4821", "8443") acts as a third ranked list in the fusion,
# weighted 2x: otherwise a chunk found only by full text (1/61) loses to vaguely similar
# chunks that sit in both lists (1/61 + 1/62).
EXACT_MATCH_WEIGHT = 2.0


def _identifiers(query_stems: set[str]) -> set[str]:
    return {s for s in query_stems if any(c.isdigit() for c in s) and len(s) >= 3}


def _candidate_stems(
    conn: sqlite3.Connection, ids: list[int], workspaces: Sequence[str] | None = None
) -> dict[int, set[str]]:
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))  # only "?" characters reach the SQL text
    scope_sql, scope_params = _in_workspaces("c.workspace", workspaces)
    rows = conn.execute(
        "SELECT f.rowid, f.stems FROM chunks_fts f JOIN chunks c ON c.id = f.rowid"  # noqa: S608
        f" WHERE f.rowid IN ({placeholders}){scope_sql}",
        [*ids, *scope_params],
    ).fetchall()
    return {int(r[0]): set(r[1].split()) for r in rows}


def search(
    conn: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    *,
    k: int = 5,
    mode: Mode | str = Mode.HYBRID,
    index: VectorIndex | None = None,
    candidates: int = CANDIDATES,
    workspaces: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    meeting_id: int | None = None,
) -> list[SearchHit]:
    return search_detailed(
        conn,
        embedder,
        query,
        k=k,
        mode=mode,
        index=index,
        candidates=candidates,
        workspaces=workspaces,
        kinds=kinds,
        meeting_id=meeting_id,
    ).hits


def search_detailed(
    conn: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    *,
    k: int = 5,
    mode: Mode | str = Mode.HYBRID,
    index: VectorIndex | None = None,
    candidates: int = CANDIDATES,
    workspaces: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    meeting_id: int | None = None,
) -> SearchResult:
    """Like ``search`` plus the relevance evidence the answer pipeline needs for its gate.
    ``workspaces``: search only these (None: all). ``meeting_id``: only this meeting."""
    mode = Mode(mode)
    query = query.strip()[:MAX_QUERY_CHARS]
    want_meeting, want_doc = _kind_filter(kinds)
    if not query or (not want_meeting and not want_doc):
        return SearchResult([], None, 0.0, False)
    fts = (
        _fts_top(conn, query, candidates, workspaces, kinds, meeting_id)
        if mode in (Mode.HYBRID, Mode.FTS)
        else []
    )
    vec: list[tuple[int, float]] = []
    if mode in (Mode.HYBRID, Mode.VECTOR):
        check_embedding_model(conn, embedder)
        vec = (index or VectorIndex()).top(
            conn, embedder.embed_query(query), candidates, workspaces, kinds, meeting_id
        )

    fts_rank = {cid: i for i, (cid, _) in enumerate(fts, start=1)}
    vec_rank = {cid: i for i, (cid, _) in enumerate(vec, start=1)}
    vec_score = dict(vec)

    wanted = set(stems(query))
    identifiers = _identifiers(wanted)
    candidate_stems = _candidate_stems(conn, [cid for cid, _ in fts], workspaces)
    exact = [
        cid for cid, _ in fts if identifiers and identifiers <= candidate_stems.get(cid, set())
    ]
    exact_set = set(exact)
    exact_rank = {cid: i for i, cid in enumerate(exact, start=1)}
    coverage = (
        max(
            (
                len(wanted & candidate_stems.get(cid, set())) / len(wanted)
                for cid, _ in fts[:LEXICAL_TOP]
            ),
            default=0.0,
        )
        if wanted
        else 0.0
    )
    if mode is Mode.FTS:
        scored = fts
    elif mode is Mode.VECTOR:
        scored = vec
    else:
        fused: dict[int, float] = {}
        for ranks, weight in ((fts_rank, 1.0), (vec_rank, 1.0), (exact_rank, EXACT_MATCH_WEIGHT)):
            for cid, rank in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + weight / (RRF_K + rank)
        scored = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    top = scored[:k]

    rows = _hydrate(conn, [cid for cid, _ in top], workspaces)
    hits = []
    for cid, score in top:
        r = rows.get(cid)
        if r is None:  # deleted (or now in another workspace) since the index was read
            continue
        is_meeting = r["meeting_id"] is not None
        hits.append(
            SearchHit(
                chunk_id=cid,
                score=score,
                # Chunks are scrubbed when written; this covers ones indexed before 0.5.0.
                text=redact_secrets(r["text"]),
                kind="meeting" if is_meeting else "document",
                source_id=r["meeting_id"] if is_meeting else r["document_id"],
                source_title=r["meeting_title"] if is_meeting else r["document_name"],
                source_date=r["meeting_date"] if is_meeting else None,
                t_start=r["t_start"],
                t_end=r["t_end"],
                page=r["page"],
                section=r["section"],
                fts_rank=fts_rank.get(cid),
                vector_rank=vec_rank.get(cid),
                vector_score=vec_score.get(cid),
                document_kind=None if is_meeting else r["document_kind"],
                identifier_match=cid in exact_set,
            )
        )
    best_vector = vec[0][1] if vec else None
    return SearchResult(hits, best_vector, coverage, bool(exact))
