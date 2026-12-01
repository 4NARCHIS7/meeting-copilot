"""Hybrid search: full-text (BM25 over stems) + vectors (cosine), fused with RRF.

Why both: full-text finds exact identifiers and rare words ("INC-4821", "порт 8443") that
embeddings blur; embeddings find paraphrases and other languages ("когда выйдет версия"
vs "релиз перенесли") that share no words. Reciprocal Rank Fusion combines the two rank
lists without having to calibrate BM25 scores against cosines:

    score(chunk) = sum over lists of 1 / (60 + rank in that list)

Vectors are searched by brute force in numpy: a year of meetings is tens of thousands of
chunks, a matrix of a few dozen MB, one matrix-vector product per query.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.store import check_embedding_model
from meeting_copilot.kb.text import fts_query
from meeting_copilot.transcripts import format_timestamp

MAX_QUERY_CHARS = 1000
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
    kind: str  # "meeting" | "document"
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

    @property
    def citation(self) -> str:
        """Where the text comes from, in the form an answer will quote it."""
        if self.kind == "meeting":
            date = f" ({self.source_date[:10]})" if self.source_date else ""
            span = ""
            if self.t_start is not None:
                span = f", {format_timestamp(self.t_start)}"
                if self.t_end is not None and self.t_end > self.t_start:
                    span += f"–{format_timestamp(self.t_end)}"
            return f"{self.source_title}{date}{span}"
        if self.page is not None:
            return f"{self.source_title}, стр. {self.page}"
        if self.section:
            return f"{self.source_title} › {self.section}"
        return self.source_title


class VectorIndex:
    """All chunk vectors in one numpy matrix, reloaded only when the index version moves."""

    def __init__(self) -> None:
        self._version: str | None = None
        self._ids = np.zeros(0, dtype=np.int64)
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def refresh(self, conn: sqlite3.Connection) -> None:
        version = conn.execute("SELECT value FROM kb_meta WHERE key = 'index_version'").fetchone()
        version = version[0] if version else None
        if version == self._version:
            return
        rows = conn.execute(
            "SELECT chunk_id, vector FROM chunk_vectors ORDER BY chunk_id"
        ).fetchall()
        if rows:
            self._ids = np.array([r[0] for r in rows], dtype=np.int64)
            self._matrix = np.stack([np.frombuffer(r[1], dtype="<f4") for r in rows])
        else:
            self._ids = np.zeros(0, dtype=np.int64)
            self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._version = version

    def top(
        self, conn: sqlite3.Connection, query_vector: np.ndarray, n: int
    ) -> list[tuple[int, float]]:
        self.refresh(conn)
        if not len(self._ids):
            return []
        scores = self._matrix @ query_vector.astype(np.float32)
        n = min(n, len(scores))
        best = np.argpartition(-scores, n - 1)[:n]
        best = best[np.argsort(-scores[best])]
        return [(int(self._ids[i]), float(scores[i])) for i in best]


def _fts_top(conn: sqlite3.Connection, query: str, n: int) -> list[tuple[int, float]]:
    match = fts_query(query)
    if match is None:
        return []
    rows = conn.execute(
        "SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ?"
        " ORDER BY bm25(chunks_fts) LIMIT ?",
        (match, n),
    ).fetchall()
    return [(int(r[0]), -float(r[1])) for r in rows]  # bm25(): lower is better


_HYDRATE_SQL = (
    "SELECT c.id, c.text, c.meeting_id, c.document_id, c.t_start, c.t_end, c.page,"
    " c.section, m.title AS meeting_title, m.started_at AS meeting_date,"
    " d.name AS document_name"
    " FROM chunks c LEFT JOIN meetings m ON m.id = c.meeting_id"
    " LEFT JOIN documents d ON d.id = c.document_id"
)


def _hydrate(conn: sqlite3.Connection, ids: list[int]) -> dict[int, sqlite3.Row]:
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))  # only "?" characters reach the SQL text
    sql = f"{_HYDRATE_SQL} WHERE c.id IN ({placeholders})"
    rows = conn.execute(sql, ids).fetchall()
    return {r["id"]: r for r in rows}


def search(
    conn: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    *,
    k: int = 5,
    mode: Mode | str = Mode.HYBRID,
    index: VectorIndex | None = None,
    candidates: int = CANDIDATES,
) -> list[SearchHit]:
    mode = Mode(mode)
    query = query.strip()[:MAX_QUERY_CHARS]
    if not query:
        return []
    fts = _fts_top(conn, query, candidates) if mode in (Mode.HYBRID, Mode.FTS) else []
    vec: list[tuple[int, float]] = []
    if mode in (Mode.HYBRID, Mode.VECTOR):
        check_embedding_model(conn, embedder)
        vec = (index or VectorIndex()).top(conn, embedder.embed_query(query), candidates)

    fts_rank = {cid: i for i, (cid, _) in enumerate(fts, start=1)}
    vec_rank = {cid: i for i, (cid, _) in enumerate(vec, start=1)}
    vec_score = dict(vec)
    if mode is Mode.FTS:
        scored = fts
    elif mode is Mode.VECTOR:
        scored = vec
    else:
        fused: dict[int, float] = {}
        for ranks in (fts_rank, vec_rank):
            for cid, rank in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        scored = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    top = scored[:k]

    rows = _hydrate(conn, [cid for cid, _ in top])
    hits = []
    for cid, score in top:
        r = rows.get(cid)
        if r is None:  # deleted between the index read and now
            continue
        is_meeting = r["meeting_id"] is not None
        hits.append(
            SearchHit(
                chunk_id=cid,
                score=score,
                text=r["text"],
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
            )
        )
    return hits
