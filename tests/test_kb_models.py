"""Real embedding model tests. Skipped by default; run with: uv run pytest -m models

They need the multilingual-e5-small ONNX files in the Hugging Face cache (`mc kb-eval`
downloads them). The network stays blocked: the model is read from the local cache only.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before anything imports huggingface_hub

from pathlib import Path

import numpy as np
import pytest

from meeting_copilot.kb.embeddings import E5OnnxEmbedder
from meeting_copilot.kb.eval import RECALL_TARGET, run_eval

pytestmark = pytest.mark.models
CORPUS = Path(__file__).parents[1] / "bench" / "kb"


@pytest.fixture(scope="module")
def e5():
    embedder = E5OnnxEmbedder()
    embedder.load()
    return embedder


def test_vectors_are_normalised(e5):
    vectors = e5.embed_passages(["релиз перенесли", "мониторинг в Grafana"])
    assert vectors.shape == (2, e5.dim) == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_paraphrase_is_closer_than_unrelated_text(e5):
    q = e5.embed_query("когда выйдет новая версия приложения?")
    near, far = e5.embed_passages(
        ["Релиз мобильного приложения перенесли на 14 декабря.", "На обед сегодня борщ."]
    )
    assert q @ near > q @ far


def test_retrieval_quality_meets_the_day_2_target(e5):
    report = run_eval(CORPUS, e5)
    hybrid = next(m for m in report.metrics if m.mode == "hybrid")
    assert hybrid.recall_at_5 >= RECALL_TARGET
    assert report.passed
