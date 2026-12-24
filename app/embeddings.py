"""Local E5 embeddings from an ONNX model, loaded on first use.

The folder holds model.onnx, which returns unit-length vectors, and tokenizer.json.
scripts/fetch_model.py downloads it; scripts/export_onnx.py makes it.
"""

import json
import logging
import os
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from typing import Protocol

import numpy as np

from app.config import ROOT, get_settings

log = logging.getLogger(__name__)

DIMENSIONS = 768
MAX_MODEL_TOKENS = 512
RELEASE_FILE = ROOT / "app" / "model_release.json"


class Embedder(Protocol):
    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def model_folder(name: str | None = None) -> Path:
    return ROOT / (name or get_settings().embedding_model)


def model_version() -> str:
    """Names the vectors in the database: other weights need every document re-embedded."""
    release = json.loads(RELEASE_FILE.read_text())
    name = get_settings().embedding_model
    return f"{name}@{release['sha256'][:16]}" if name == release["folder"] else name


@lru_cache(maxsize=1)
def _load_tokenizer(path: str):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()  # truncated below: the chunker needs the full count
    return tokenizer


def _tokenizer(folder: Path):
    # encode() does not change the tokenizer, so threads can share it.
    return _load_tokenizer(str(folder / "tokenizer.json"))


def count_tokens(text: str) -> int:
    return len(_tokenizer(model_folder()).encode(text, add_special_tokens=False).ids)


class E5Embedder:
    """Unit-length vectors. Input past 512 tokens is truncated."""

    def __init__(self, model: str | None = None):
        self._name = model
        self._session = None
        self._load_lock = Lock()
        self._run_lock = Lock()  # one at a time: each run already uses every core

    def _load(self):
        with self._load_lock:
            if self._session is None:
                import onnxruntime

                options = onnxruntime.SessionOptions()
                options.intra_op_num_threads = os.cpu_count() or 1
                # Keeps memory flat: the arena would hold on to its largest size.
                options.enable_cpu_mem_arena = False
                started = time.monotonic()
                self._session = onnxruntime.InferenceSession(
                    str(model_folder(self._name) / "model.onnx"),
                    options,
                    providers=["CPUExecutionProvider"],
                )
                log.info("Embedding model loaded in %.1fs", time.monotonic() - started)
            return self._session

    def warm_up(self) -> None:
        """Start loading in the background, so that the first question waits less."""
        if self._session is None and not self._load_lock.locked():
            Thread(target=self._try_load, daemon=True).start()

    def _try_load(self) -> None:
        try:
            self._load()
        except Exception:
            log.exception("The embedding model could not be loaded")

    def encode_one(self, text: str) -> np.ndarray:
        """Embed text that already has its "query: " or "passage: " prefix.

        One at a time: the int8 model scales its numbers per batch, so in a batch
        a vector would depend on its neighbours.
        """
        session = self._load()
        ids = _tokenizer(model_folder(self._name)).encode(text).ids
        if len(ids) > MAX_MODEL_TOKENS:
            ids = [*ids[: MAX_MODEL_TOKENS - 1], ids[-1]]  # keep the end marker
        tokens = np.array([ids], dtype=np.int64)
        with self._run_lock:
            return session.run(
                None, {"input_ids": tokens, "attention_mask": np.ones_like(tokens)}
            )[0][0]

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        vectors = []
        for text in texts:
            vectors.append(self.encode_one("passage: " + text))
            # The lock is not fair: without a pause this loop would take it
            # straight back and a waiting question would stall for the whole file.
            time.sleep(0.001)
        return np.stack(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        return self.encode_one("query: " + text)


_default = E5Embedder()


def get_embedder() -> E5Embedder:
    return _default
