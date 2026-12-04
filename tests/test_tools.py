"""Test the three concrete tools with mocks."""

import pytest

from tools import AnalyzeTool, SummarizeTool, SearchTool
from llm import LLMResponse


@pytest.fixture
def sample_file(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Python was created by Guido van Rossum in 1991.\n")
    return f


class MockProvider:
    model = "mock"
    def complete(self, prompt, system=None, timeout=60.0):
        return LLMResponse(
            text='{"summary":"test","key_points":["a"],"sentiment":"neutral"}',
            model="mock", tokens_in=1, tokens_out=1,
        )


class MockRAG:
    def ask(self, question, top_k=3):
        return {
            "answer": "mocked answer",
            "sources": [{"chunk": 1, "score": 0.9, "start": 0, "end": 10,
                         "preview": "mocked"}],
        }


def test_analyze_tool_success(sample_file):
    r = AnalyzeTool().execute(str(sample_file), top_n=3)
    assert r.success
    assert "lines: 1" in r.output
    assert "Python" in r.output


def test_analyze_tool_missing_file():
    r = AnalyzeTool().execute("nope.txt")
    assert not r.success
    assert "file not found" in r.error


def test_summarize_tool_success(sample_file):
    r = SummarizeTool(provider=MockProvider()).execute(str(sample_file))
    assert r.success
    assert "test" in r.output
    assert "Sentiment: neutral" in r.output


def test_summarize_tool_missing_file():
    r = SummarizeTool(provider=MockProvider()).execute("nope.txt")
    assert not r.success
    assert "file not found" in r.error


def test_search_tool_success():
    r = SearchTool(rag=MockRAG()).execute("Who?")
    assert r.success
    assert "mocked answer" in r.output
    assert "Sources:" in r.output


def test_search_tool_requires_rag_or_path():
    with pytest.raises(ValueError, match="either rag or path"):
        SearchTool()