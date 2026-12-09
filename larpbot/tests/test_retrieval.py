"""These tests use tiny hand-made vectors, so they run without Ollama."""

import numpy as np
import pytest
import math

from larpbot.chunking import Chunk
from larpbot.retrieval import VectorIndex


@pytest.fixture
def index():
    chunks = [Chunk("python"), Chunk("sql"), Chunk("sales"), Chunk("python+sql")]
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
    )
    return VectorIndex(chunks, vectors)


def test_exact_match_ranks_first(index):
    results = index.search(np.array([0.0, 1.0, 0.0]), k=2)
    assert results[0][0].text == "sql"
    assert results[0][1] == pytest.approx(1.0)


def test_sorted_best_first(index):
    scores = [s for _, s in index.search(np.array([1.0, 0.2, 0.0]), k=4)]
    assert scores == sorted(scores, reverse=True)


def test_scores_are_cosine(index):
    for _, score in index.search(np.array([3.0, -1.0, 2.0]), k=4):
        assert -1.0 - 1e-6 <= score <= 1.0 + 1e-6


def test_length_of_query_does_not_matter(index):
    q = np.array([1.0, 0.9, 0.1])
    a = [c.text for c, _ in index.search(q, k=4)]
    b = [c.text for c, _ in index.search(q * 50, k=4)]
    assert a == b


def test_length_of_stored_vectors_does_not_matter():
    # "long" points the wrong way but is huge. Raw dot product would pick it.
    chunks = [Chunk("short"), Chunk("long")]
    vectors = np.array([[1.0, 0.1], [100.0, 90.0]])
    best = VectorIndex(chunks, vectors).search(np.array([1.0, 0.0]), k=1)
    assert best[0][0].text == "short"


def test_k_larger_than_index(index):
    assert len(index.search(np.array([1.0, 0.0, 0.0]), k=99)) == 4

def test_zero_vector_chunk_does_not_rank_first():
    chunks = [Chunk("zero"), Chunk("sql"), Chunk("sales"), Chunk("python+sql")]
    vectors = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
    )
    results = VectorIndex(chunks, vectors).search(np.array([1.0, 0.0, 0.0]), k=4)

    assert results[0][0].text != "zero"
    assert all(not math.isnan(score) for _, score in results)

def test_k_zero_returns_nothing():
    chunks = [Chunk("python"), Chunk("sql")]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    results = VectorIndex(chunks, vectors).search(np.array([1.0, 0.0]), k=0)
    assert results == []