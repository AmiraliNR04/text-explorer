"""Test RAG pipeline with a deterministic mock embedder and provider."""
import hashlib

import pytest

from embedder import Embedding
from llm import LLMResponse


class MockEmbedder:
    """Deterministic hash-based embedder — same text → same vector."""
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.calls = 0

    def embed(self, text: str) -> Embedding:
        self.calls += 1
        h = hashlib.md5(text.encode()).digest()
        vector = [b / 255.0 for b in h[:self.dim]]
        return Embedding(vector=vector, model="mock", tokens_in=0)


class MockProvider:
    def __init__(self, answer: str = "mocked answer"):
        self.answer = answer
        self.calls = 0
        self.model = "mock"
        self.last_prompt = None

    def complete(self, prompt, system=None, timeout=60.0):
        self.calls += 1
        self.last_prompt = prompt
        return LLMResponse(
            text=self.answer, model="mock", tokens_in=10, tokens_out=5,
        )


def make_rag(monkeypatch, answer="mocked answer"):
    """Build a RAG with mocked embedder and provider."""
    from rag import RAG

    rag = RAG(chunk_size=100, overlap=10)
    rag.embedder = MockEmbedder()
    rag.llm = MockProvider(answer=answer)
    return rag


def test_rag_ingest_creates_chunks(monkeypatch):
    rag = make_rag(monkeypatch)
    n = rag.ingest("A. B. C. D. E. F. G.")
    assert n > 0
    assert len(rag.store) == n
    assert rag._ingested is True


def test_rag_ingest_empty_raises(monkeypatch):
    rag = make_rag(monkeypatch)
    with pytest.raises(ValueError):
        rag.ingest("")


def test_rag_retrieve_before_ingest_raises(monkeypatch):
    rag = make_rag(monkeypatch)
    with pytest.raises(RuntimeError, match="ingest"):
        rag.retrieve("q")


def test_rag_ask_calls_llm_with_context(monkeypatch):
    rag = make_rag(monkeypatch, answer="the answer")
    rag.ingest("Python was created by Guido van Rossum.")
    result = rag.ask("Who created Python?")

    assert result["answer"] == "the answer"
    assert result["sources"]              # non-empty
    assert rag.llm.calls == 1
    # Context must be embedded in the prompt
    assert "Python" in rag.llm.last_prompt
    assert "Who created Python?" in rag.llm.last_prompt


def test_rag_ask_empty_store(monkeypatch):
    """ask() on empty store → returns 'I don't have enough information'."""
    rag = make_rag(monkeypatch)
    # Manually set _ingested without adding docs
    rag._ingested = True
    result = rag.ask("anything")
    assert "I don't have enough information" in result["answer"]
    assert rag.llm.calls == 0  # LLM never called