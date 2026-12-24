"""The real ONNX model, without a database."""

import numpy as np
import pytest

from app.config import get_settings
from app.embeddings import DIMENSIONS, E5Embedder, count_tokens, model_folder

pytestmark = pytest.mark.skipif(
    not (model_folder() / "model.onnx").is_file(), reason="run scripts/fetch_model.py first"
)


@pytest.fixture(scope="module")
def embedder():
    return E5Embedder()


def test_vectors_are_unit_length_and_do_not_depend_on_neighbours(embedder):
    texts = ["Refunds take 5 days.", "We ship within India. " * 20, "x"]
    vectors = embedder.embed_passages(texts)
    assert vectors.shape == (3, DIMENSIONS)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    assert np.allclose(embedder.embed_passages(texts[1:2])[0], vectors[1], atol=1e-6)
    assert embedder.embed_passages([]).shape == (0, DIMENSIONS)


def test_hinglish_question_finds_its_passage(embedder):
    passages = embedder.embed_passages(
        ["You can cancel an order before it ships.", "Refunds take 5 to 7 days."]
    )
    scores = passages @ embedder.embed_query("Order cancel kaise karu?")
    assert scores[0] > scores[1] and scores[0] >= get_settings().min_similarity


def test_long_text_is_cut_for_the_model_but_counted_in_full(embedder):
    text = "word " * 2000
    assert count_tokens(text) >= 2000
    assert embedder.embed_query(text).shape == (DIMENSIONS,)
