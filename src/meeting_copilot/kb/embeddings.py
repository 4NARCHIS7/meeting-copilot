"""Text embeddings: multilingual-e5 through ONNX Runtime on the CPU.

Why this model and runtime:
* the same vectors on the Mac and on the GPU-less Linux demo server, so a knowledge base
  built locally can be shipped to the demo as is;
* ONNX Runtime + the ``tokenizers`` package instead of PyTorch: a few dozen MB of
  dependencies instead of a gigabyte, and no GPU assumptions;
* e5 is trained for Russian and English; MIT licence.

e5 expects "query: " in front of questions and "passage: " in front of indexed text.
Vectors are mean-pooled over real tokens and L2-normalised, so a dot product is the cosine.
"""

from __future__ import annotations

import hashlib
import threading
from typing import Any, Protocol

import httpx2
import numpy as np

from meeting_copilot.kb.text import stems


class EmbeddingModelError(RuntimeError):
    """The embedding model ``repo`` cannot be loaded, usually because its download failed."""

    def __init__(self, message: str, *, repo: str) -> None:
        super().__init__(message)
        self.repo = repo


class Embedder(Protocol):
    name: str  # stored in the database; vectors from different models are never mixed
    dim: int

    def load(self) -> None: ...  # fetch and open the model now, not on the first embed

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...  # (n, dim) float32

    def embed_query(self, text: str) -> np.ndarray: ...  # (dim,) float32


E5_SMALL_REPO = "intfloat/multilingual-e5-small"
# Pinned: a silently updated model would change every vector without anyone noticing.
E5_SMALL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
# The two files the ONNX embedder reads; the Docker image bakes in exactly these.
E5_MODEL_FILE = "onnx/model.onnx"
E5_TOKENIZER_FILE = "onnx/tokenizer.json"
# ONNX Runtime threads per embedding call. Four, like GigaAM's PyTorch limit: connected
# folders wait for the end of a call, so indexing rarely shares the CPU with one, and on an
# M1 Pro 170 chunks took 9.8 s with 4 threads, 8.1 s with all cores and 2.3x longer with 2.
INTRA_OP_THREADS = 4


class E5OnnxEmbedder:
    def __init__(
        self,
        repo: str = E5_SMALL_REPO,
        revision: str = E5_SMALL_REVISION,
        *,
        max_tokens: int = 512,
        batch_size: int = 16,
    ):
        self.repo = repo
        self.revision = revision
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.name = f"{repo}@{revision[:10]}"
        self.dim = 0
        # Set by load(): onnxruntime's session and the tokenizer.
        self._session: Any = None
        self._tokenizer: Any = None
        self._load_lock = threading.Lock()
        self._input_names: list[str] = []

    def load(self) -> None:
        """Load once, even when several request threads ask at the same moment."""
        if self._session is not None:
            return
        with self._load_lock:
            if self._session is None:
                self._load()

    def _load(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        try:
            model_path = hf_hub_download(self.repo, E5_MODEL_FILE, revision=self.revision)
            tokenizer_path = hf_hub_download(self.repo, E5_TOKENIZER_FILE, revision=self.revision)
        except (httpx2.HTTPError, OSError) as exc:
            raise EmbeddingModelError(
                f"cannot get the search model {self.repo} from Hugging Face:"
                f" {type(exc).__name__}. It is downloaded once (about 470 MB) and then cached;"
                " check the network connection, or set MC_EMBEDDING_MODEL=fake to try the"
                " rest of the app.",
                repo=self.repo,
            ) from exc
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=self.max_tokens)
        pad_id = tokenizer.token_to_id("<pad>")
        tokenizer.enable_padding(
            pad_id=pad_id if pad_id is not None else 0,
            pad_token="<pad>",  # noqa: S106 - the tokenizer's padding symbol, not a password
        )
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only
        # Indexing a folder must not take every core from a call being transcribed;
        # a query is one short text and does not need more.
        options.intra_op_num_threads = INTRA_OP_THREADS
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = tokenizer
        self._input_names = [i.name for i in session.get_inputs()]
        self.dim = int(session.get_outputs()[0].shape[-1])
        self._session = session  # last: other threads treat a session as "fully loaded"

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Vectors in the order of ``texts``. A batch is padded to its longest text, so
        more texts than one batch are embedded shortest first (AUDIT P6): short chunks
        are not padded to a long one's length, and the rows go back in their order."""
        self.load()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        order = list(range(len(texts)))
        if len(texts) > self.batch_size:
            order.sort(key=lambda i: len(texts[i]))
        out = []
        for start in range(0, len(order), self.batch_size):
            batch = self._tokenizer.encode_batch(
                [texts[i] for i in order[start : start + self.batch_size]]
            )
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feeds)[0]  # (batch, tokens, dim)
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            out.append(pooled)
        vectors = np.empty((len(texts), self.dim), dtype=np.float32)
        vectors[order] = np.concatenate(out)
        return _normalize(vectors)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"query: {text}"])[0]


class FakeEmbedder:
    """Deterministic bag-of-stems hashing embedder for tests: no model, no network.

    Texts that share word stems get similar vectors, which is enough to test the plumbing
    (storage, ranking, fusion) without pretending to understand meaning.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"fake-hash-{dim}"

    def load(self) -> None:
        pass

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for s in stems(text):
            h = int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vector(text)[None, :])[0]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.clip(norms, 1e-12, None)).astype(np.float32)


# Best cosine below which a question has nothing relevant, per model. A threshold means
# nothing outside the model it was measured on (e5 cosines sit in a narrow 0.75-0.9 band),
# so unknown models get no threshold unless MC_RAG_MIN_COSINE sets one.
# e5-small: unanswerable questions 0.77-0.82, answerable from 0.80 (docs/decisions/0002).
CALIBRATED_MIN_COSINE: dict[str, float] = {
    f"{E5_SMALL_REPO}@{E5_SMALL_REVISION[:10]}": 0.79,
}


def min_cosine_for(embedder_name: str, override: float | None) -> float | None:
    return override if override is not None else CALIBRATED_MIN_COSINE.get(embedder_name)


def create_embedder(name: str) -> Embedder:
    if name == "e5-small":
        return E5OnnxEmbedder()
    if name == "fake":
        return FakeEmbedder()
    raise ValueError(f"Unknown embedding model: {name}")
