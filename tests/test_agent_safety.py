"""Test agent safety: timeout, coercion, validation."""
import time

import pytest

from agent import BaseTool, ToolRegistry, ToolResult
from agent_loop import Agent, AgentResult
from llm import LLMResponse
from tools import AnalyzeTool, SearchTool


class ScriptedProvider:
    model = "mock"
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
    def complete(self, prompt, system=None, timeout=60.0):
        self.calls += 1
        if not self.responses:
            raise RuntimeError("no more responses")
        return LLMResponse(text=self.responses.pop(0), model="mock",
                           tokens_in=1, tokens_out=1)


class SlowTool(BaseTool):
    name = "slow"
    description = "A slow tool"
    parameters = {}
    def execute(self, **kwargs) -> ToolResult:
        time.sleep(0.5)  # simulate slow work
        return ToolResult(success=True, output="done")


def test_agent_timeout():
    """Agent stops when timeout_seconds is exceeded."""
    registry = ToolRegistry()
    registry.register(SlowTool())

    # LLM keeps calling slow tool forever
    responses = ['{"action": "slow", "params": {}}'] * 10
    provider = ScriptedProvider(responses)

    agent = Agent(registry, provider=provider, max_iterations=10,
                  timeout_seconds=0.3)
    result = agent.run("go")

    # Should stop due to timeout, not max_iterations
    assert "Timeout" in result.answer
    assert result.iterations < 10


def test_analyze_tool_coerces_string_top_n(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("hello world hello")
    # top_n passed as string (LLM does this)
    r = AnalyzeTool().execute(str(f), top_n="3")
    assert r.success
    assert "hello" in r.output


def test_analyze_tool_rejects_invalid_top_n(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("x")
    r = AnalyzeTool().execute(str(f), top_n="abc")
    assert not r.success
    assert "top_n" in r.error


def test_analyze_tool_rejects_out_of_range_top_n(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("x")
    r = AnalyzeTool().execute(str(f), top_n=1000)
    assert not r.success
    assert "between" in r.error


def test_search_tool_rejects_empty_question():
    class FakeRAG:
        def ask(self, q, top_k=3):
            return {"answer": "x", "sources": []}

    r = SearchTool(rag=FakeRAG()).execute("")
    assert not r.success
    assert "empty" in r.error.lower()


def test_search_tool_rejects_long_question():
    class FakeRAG:
        def ask(self, q, top_k=3):
            return {"answer": "x", "sources": []}

    r = SearchTool(rag=FakeRAG()).execute("a" * 2000)
    assert not r.success
    assert "too long" in r.error.lower()