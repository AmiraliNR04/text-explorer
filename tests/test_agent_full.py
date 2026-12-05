"""Full agent pipeline tests with mocked LLM and real tools."""

import json

import pytest

from agent_loop import Agent, AgentError
from llm import LLMResponse
from tools import build_registry


class ScriptedProvider:
    """Returns scripted responses; records prompts."""
    model = "mock"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.prompts = []

    def complete(self, prompt, system=None, timeout=60.0):
        self.calls += 1
        self.prompts.append(prompt)
        if not self.responses:
            raise AgentError("no more scripted responses")
        return LLMResponse(
            text=self.responses.pop(0),
            model="mock",
            tokens_in=10,
            tokens_out=5,
        )


class MockSummarizeProvider:
    """Mock provider for the summarize tool (separate from agent LLM)."""
    model = "mock-summarizer"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, system=None, timeout=60.0):
        self.calls += 1
        return LLMResponse(
            text=json.dumps({
                "summary": "Python is a programming language.",
                "key_points": ["created 1991", "used for AI"],
                "sentiment": "neutral",
            }),
            model="mock-summarizer",
            tokens_in=10,
            tokens_out=5,
        )


class MockRAG:
    """Mock RAG — no embedder, no network."""
    def ask(self, question, top_k=3):
        return {
            "answer": "Guido van Rossum created Python.",
            "sources": [
                {"chunk": 1, "score": 0.9, "start": 0, "end": 20,
                 "preview": "Python was created by..."}
            ],
        }


@pytest.fixture
def sample_file(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text(
        "Python was created by Guido van Rossum in 1991.\n"
        "It is used for AI and data science.\n"
    )
    return f


def make_registry(path):
    """Helper: build registry with all mocks so no network is used."""
    return build_registry(
        str(path),
        provider=MockSummarizeProvider(),
        rag=MockRAG(),
    )


def test_agent_calls_multiple_tools_in_sequence(sample_file):
    """Agent calls analyze, then summarize, then answers."""
    provider = ScriptedProvider([
        json.dumps({"action": "analyze",
                    "params": {"path": str(sample_file), "top_n": 3}}),
        json.dumps({"action": "summarize",
                    "params": {"path": str(sample_file)}}),
        json.dumps({"action": "final_answer",
                    "answer": "Python was created in 1991 by Guido."}),
    ])

    registry = make_registry(sample_file)
    agent = Agent(registry, provider=provider, max_iterations=5,
                  file_path=str(sample_file))
    result = agent.run("Tell me about this file")

    assert result.answer == "Python was created in 1991 by Guido."
    assert result.iterations == 3
    assert len(result.steps) == 2
    assert result.steps[0].action == "analyze"
    assert result.steps[0].result.success is True
    assert result.steps[1].action == "summarize"
    assert result.steps[1].result.success is True


def test_agent_file_path_in_prompt(sample_file):
    """The file path must appear in the prompt so LLM doesn't invent paths."""
    provider = ScriptedProvider([
        json.dumps({"action": "final_answer", "answer": "done"}),
    ])
    registry = make_registry(sample_file)
    agent = Agent(registry, provider=provider, max_iterations=3,
                  file_path=str(sample_file))
    agent.run("anything")

    assert str(sample_file) in provider.prompts[0]
    assert "Do NOT invent" in provider.prompts[0]


def test_agent_recovers_from_invalid_json(sample_file):
    """Invalid JSON → __parse_error__ step, then recovers on next iteration."""
    provider = ScriptedProvider([
        "this is not JSON",   # invalid
        json.dumps({"action": "final_answer", "answer": "recovered"}),
    ])
    registry = make_registry(sample_file)
    agent = Agent(registry, provider=provider, max_iterations=5,
                  file_path=str(sample_file))
    result = agent.run("test")

    assert result.answer == "recovered"
    assert len(result.steps) == 1
    assert result.steps[0].action == "__parse_error__"
    assert result.steps[0].result.success is False
    assert "invalid JSON" in result.steps[0].result.error


def test_agent_with_all_three_tools(sample_file):
    """Agent uses analyze, summarize, and search (mocked)."""
    provider = ScriptedProvider([
        json.dumps({"action": "analyze",
                    "params": {"path": str(sample_file), "top_n": 5}}),
        json.dumps({"action": "summarize",
                    "params": {"path": str(sample_file)}}),
        json.dumps({"action": "search",
                    "params": {"question": "Who created Python?"}}),
        json.dumps({"action": "final_answer",
                    "answer": "Complete answer."}),
    ])

    registry = make_registry(sample_file)
    agent = Agent(registry, provider=provider, max_iterations=5,
                  file_path=str(sample_file))
    result = agent.run("Tell me everything")

    assert result.answer == "Complete answer."
    assert len(result.steps) == 3
    actions = [s.action for s in result.steps]
    assert actions == ["analyze", "summarize", "search"]
    assert all(s.result.success for s in result.steps)


def test_agent_registry_format_includes_all_tools(sample_file):
    """format_for_prompt must list every registered tool."""
    registry = make_registry(sample_file)
    text = registry.format_for_prompt()
    assert "analyze" in text
    assert "summarize" in text
    assert "search" in text


def test_agent_tool_error_then_retry(sample_file):
    """Tool error (bad path) → agent sees error, tries correct path."""
    provider = ScriptedProvider([
        json.dumps({"action": "analyze",
                    "params": {"path": "wrong.txt"}}),
        json.dumps({"action": "analyze",
                    "params": {"path": str(sample_file)}}),
        json.dumps({"action": "final_answer", "answer": "fixed"}),
    ])
    registry = make_registry(sample_file)
    agent = Agent(registry, provider=provider, max_iterations=5,
                  file_path=str(sample_file))
    result = agent.run("analyze the file")

    assert result.answer == "fixed"
    assert len(result.steps) == 2
    assert result.steps[0].result.success is False
    assert "file not found" in result.steps[0].result.error
    assert result.steps[1].result.success is True