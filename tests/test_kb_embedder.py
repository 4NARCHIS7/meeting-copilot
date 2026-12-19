"""The e5 embedder's own logic, with the tokenizer and ONNX Runtime stood in for: batches
sorted by length (AUDIT P6) and the session's thread limits. The real model is covered by
tests/test_kb_models.py (``-m models``)."""

import sys
import types
from types import SimpleNamespace

import numpy as np

from meeting_copilot.kb.embeddings import INTRA_OP_THREADS, E5OnnxEmbedder


class FakeTokenizer:
    """One token per character (its code); a batch is padded to its longest text."""

    def __init__(self):
        self.batches: list[list[str]] = []

    def encode_batch(self, texts):
        self.batches.append(list(texts))
        width = max(len(t) for t in texts)
        return [
            SimpleNamespace(
                ids=[ord(c) for c in t] + [0] * (width - len(t)),
                attention_mask=[1] * len(t) + [0] * (width - len(t)),
            )
            for t in texts
        ]


class FakeSession:
    """Hidden state per token: (its code, 1). A text's mean-pooled vector then depends on
    the text alone, padded or not, so a vector in the wrong row shows."""

    def __init__(self):
        self.widths: list[int] = []

    def run(self, _outputs, feeds):
        ids = feeds["input_ids"]
        self.widths.append(ids.shape[1])
        return [np.stack([ids, np.ones_like(ids)], axis=-1).astype(np.float32)]


def embedder(batch_size: int = 4) -> tuple[E5OnnxEmbedder, FakeTokenizer, FakeSession]:
    e5 = E5OnnxEmbedder(batch_size=batch_size)
    tokenizer, session = FakeTokenizer(), FakeSession()
    e5._tokenizer, e5._session, e5._input_names, e5.dim = tokenizer, session, ["input_ids"], 2
    return e5, tokenizer, session


def one_by_one(texts: list[str]) -> np.ndarray:
    e5, _, _ = embedder(batch_size=1)
    return np.stack([e5._embed([t])[0] for t in texts])


TEXTS = ["длинный абзац " * 20, "да", "средняя фраза про релиз", "ок", "x" * 300, "нет", "a b c"]


def test_more_texts_than_a_batch_are_embedded_shortest_first():
    e5, tokenizer, session = embedder(batch_size=3)
    vectors = e5._embed(TEXTS)
    lengths = [[len(t) for t in batch] for batch in tokenizer.batches]
    assert lengths == [[2, 2, 3], [5, 23, 280], [300]]  # short ones are not padded to 300
    assert session.widths == [3, 280, 300]
    # Every vector is back in the row of its text.
    np.testing.assert_allclose(vectors, one_by_one(TEXTS), rtol=1e-6)


def test_a_single_batch_keeps_its_order():
    e5, tokenizer, _ = embedder(batch_size=16)
    vectors = e5._embed(TEXTS)
    assert tokenizer.batches == [TEXTS]
    np.testing.assert_allclose(vectors, one_by_one(TEXTS), rtol=1e-6)


def test_no_texts_no_batches():
    e5, tokenizer, _ = embedder()
    assert e5._embed([]).shape == (0, 2)
    assert tokenizer.batches == []


def test_the_session_gets_few_threads(monkeypatch, tmp_path):
    """Indexing a folder must leave cores for a call being transcribed."""
    seen = {}

    class Options:
        pass

    def session(path, sess_options, providers):
        seen["options"] = sess_options
        output = SimpleNamespace(shape=[None, None, 384])
        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="input_ids")], get_outputs=lambda: [output]
        )

    tokenizer = SimpleNamespace(
        enable_truncation=lambda **_: None,
        enable_padding=lambda **_: None,
        token_to_id=lambda _: 1,
    )
    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = Options
    ort.InferenceSession = session
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo, name, revision: str(tmp_path / name)
    tokenizers = types.ModuleType("tokenizers")
    tokenizers.Tokenizer = SimpleNamespace(from_file=lambda _: tokenizer)
    modules = {"onnxruntime": ort, "huggingface_hub": hub, "tokenizers": tokenizers}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    e5 = E5OnnxEmbedder()
    e5.load()
    assert e5.dim == 384
    assert seen["options"].intra_op_num_threads == INTRA_OP_THREADS == 4
    assert seen["options"].inter_op_num_threads == 1
