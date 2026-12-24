"""Local E5 embeddings, loaded on first use."""

import time
from collections.abc import Sequence
from threading import Lock
from typing import Protocol

import numpy as np

from app.config import ROOT, get_settings

DIMENSIONS = 768
BATCH_SIZE = 16


class Embedder(Protocol):
    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class E5Embedder:
    """Unit-length vectors. Input past 512 tokens is truncated by the model."""

    def __init__(self, model: str | None = None):
        self.model_name = model or get_settings().embedding_model
        self._model = None
        # Requests run in threads; the tokenizer is not safe to share.
        self._lock = Lock()

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                local = ROOT / self.model_name
                self._model = SentenceTransformer(
                    str(local) if local.is_dir() else self.model_name,
                    cache_folder=str(ROOT / "models"),
                    local_files_only=True,  # never start a 1 GB download mid-request
                )
            return self._model.encode(
                [prefix + t for t in texts],
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        batches = []
        for start in range(0, len(texts), BATCH_SIZE):
            if start:
                # The lock is not fair: without a pause this loop would take it
                # straight back and a waiting question would stall for the whole file.
                time.sleep(0.01)
            batches.append(self._encode(list(texts[start : start + BATCH_SIZE]), "passage: "))
        return np.concatenate(batches)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], "query: ")[0]


_default = E5Embedder()


def get_embedder() -> Embedder:
    return _default
