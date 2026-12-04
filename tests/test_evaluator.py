"""Test evaluation metrics — pure functions, no mocks needed."""
from dataclasses import dataclass

import pytest

from evaluator import (
    compute_faithfulness,
    compute_hit,
    compute_relevance,
    is_refusal,
    tokenize,
)


@dataclass
class FakeChunk:
    text: str
    score: float


def test_tokenize_strips_stopwords():
    words = tokenize("The cat is on the mat")
    assert "the" not in words
    assert "is" not in words
    assert "cat" in words
    assert "mat" in words


def test_compute_relevance_average():
    chunks = [FakeChunk("a", 0.8), FakeChunk("b", 0.6)]
    assert compute_relevance(chunks) == pytest.approx(0.7)


def test_compute_relevance_empty():
    assert compute_relevance([]) == 0.0


def test_faithfulness_full_overlap():
    answer = "Guido van Rossum created Python"
    context = "Python was created by Guido van Rossum in 1991."
    assert compute_faithfulness(answer, context) == pytest.approx(1.0)


def test_faithfulness_hallucination():
    """A clearly wrong answer should score very low."""
    answer = "Linus Torvalds created Linux"
    context = "Python was created by Guido van Rossum."
    score = compute_faithfulness(answer, context)
    # 'linus', 'torvalds', 'linux' not in context → only 'created' matches
    # 1/4 = 0.25
    assert score < 0.5


def test_faithfulness_refusal_is_1():
    assert compute_faithfulness(
        "I don't have enough information.",
        "some unrelated context",
    ) == 1.0


def test_is_refusal():
    assert is_refusal("I don't have enough information.") is True
    assert is_refusal("The answer is 42.") is False


def test_hit_all_keywords_in_one_chunk():
    chunks = [
        FakeChunk("no keywords here", 0.9),
        FakeChunk("Guido van Rossum created it", 0.8),
    ]
    assert compute_hit(chunks, ["guido", "rossum"]) is True


def test_hit_missing_keyword():
    chunks = [FakeChunk("Guido created it", 0.8)]
    assert compute_hit(chunks, ["guido", "rossum"]) is False


def test_hit_empty_keywords():
    assert compute_hit([FakeChunk("anything", 0.5)], []) is True