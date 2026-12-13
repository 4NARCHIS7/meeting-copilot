"""Objects shared by concurrent API requests: the vector index and the embedding model."""

import threading
import time

import numpy as np
import pytest

from meeting_copilot.db import connect, open_db
from meeting_copilot.kb.embeddings import E5OnnxEmbedder, FakeEmbedder
from meeting_copilot.kb.search import VectorIndex
from meeting_copilot.kb.store import ingest_document

MB = 2**20


def test_vector_index_snapshots_stay_consistent_under_concurrent_writes(tmp_path):
    db = tmp_path / "kb.sqlite3"
    open_db(db).close()
    embedder = FakeEmbedder()
    index = VectorIndex()
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer():
        conn = connect(db)
        try:
            for i in range(25):
                doc = tmp_path / f"doc{i}.txt"
                doc.write_text(f"Документ номер {i} про релиз и дежурства", encoding="utf-8")
                ingest_document(conn, embedder, doc, max_bytes=MB)
        except BaseException as exc:  # noqa: BLE001 - reported by the test's thread
            errors.append(exc)
        finally:
            stop.set()
            conn.close()

    def reader():
        conn = connect(db)
        query = embedder.embed_query("релиз")
        try:
            while not stop.is_set():
                snap = index.snapshot(conn)
                assert len(snap.ids) == snap.matrix.shape[0]  # ids and rows belong together
                for chunk_id, score in index.top(conn, query, 5):
                    assert chunk_id in set(snap.ids.tolist()) or chunk_id > 0
                    assert -1.0001 <= score <= 1.0001
        except BaseException as exc:  # noqa: BLE001 - reported by the test's thread
            errors.append(exc)
        finally:
            conn.close()

    threads = [threading.Thread(target=reader) for _ in range(6)] + [
        threading.Thread(target=writer)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors
    final = index.snapshot(connect(db))
    assert len(final.ids) == 25 and final.matrix.shape == (25, embedder.dim)


def test_vector_index_reload_happens_once_per_version(tmp_path, monkeypatch):
    db = tmp_path / "kb.sqlite3"
    conn = open_db(db)
    doc = tmp_path / "a.txt"
    doc.write_text("релиз", encoding="utf-8")
    ingest_document(conn, FakeEmbedder(), doc, max_bytes=MB)
    conn.close()
    index = VectorIndex()
    loads = 0
    original = np.stack

    def counting_stack(*args, **kwargs):
        nonlocal loads
        loads += 1
        time.sleep(0.05)  # widen the race window
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "stack", counting_stack)
    threads = [threading.Thread(target=lambda: index.snapshot(connect(db))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert loads == 1


def test_e5_model_is_loaded_once_by_concurrent_requests(monkeypatch):
    import huggingface_hub
    import onnxruntime
    import tokenizers

    created = []

    class Node:
        def __init__(self, name="input_ids", shape=(1, 1, 384)):
            self.name, self.shape = name, shape

    class SlowSession:
        def __init__(self, *args, **kwargs):
            time.sleep(0.1)  # a real model takes seconds: plenty of time for a race
            created.append(self)

        def get_inputs(self):
            return [Node("input_ids"), Node("attention_mask")]

        def get_outputs(self):
            return [Node(shape=(None, None, 384))]

    class FakeTokenizer:
        @staticmethod
        def from_file(path):
            return FakeTokenizer()

        def enable_truncation(self, **kwargs):
            pass

        def token_to_id(self, token):
            return 1

        def enable_padding(self, **kwargs):
            pass

    monkeypatch.setattr(onnxruntime, "InferenceSession", SlowSession)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "unused")
    monkeypatch.setattr(tokenizers, "Tokenizer", FakeTokenizer)

    embedder = E5OnnxEmbedder()
    threads = [threading.Thread(target=embedder.load) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(created) == 1
    assert embedder.dim == 384


@pytest.mark.parametrize("n", [1, 3])
def test_top_on_an_empty_index_is_empty(tmp_path, n):
    conn = open_db(tmp_path / "empty.sqlite3")
    assert VectorIndex().top(conn, np.ones(4, dtype=np.float32), n) == []
