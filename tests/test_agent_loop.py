"""Test agent loop with a scripted mock provider."""
import pytest

from agent import BaseTool, ToolRegistry, ToolResult
from agent_loop import Agent, AgentError, parse_action
from llm import LLMResponse


class ScriptedProvider:
    """Returns a sequence of canned responses, one per call."""
    model = "mock"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.last_prompt = None

    def complete(self, prompt, system=None, timeout=60.0):
        self.calls += 1
        self.last_prompt = prompt
        if not self.responses:
            raise AgentError("no more scripted responses")
        text = self.responses.pop(0)
        return LLMResponse(text=text, model="mock", tokens_in=10, tokens_out=5)


class EchoTool(BaseTool):
    name = "echo"
    description = "Echo back"
    parameters = {"text": "text to echo"}

    def execute(self, text: str = "") -> ToolResult:
        return ToolResult(success=True, output=f"Echo: {text}")


def test_parse_action_simple_json():
    action = parse_action('{"action": "echo", "params": {"text": "hi"}}')
    assert action["action"] == "echo"
    assert action["params"]["text"] == "hi"


def test_parse_action_with_fence():
    text = '```json\n{"action": "echo"}\n```'
    action = parse_action(text)
    assert action["action"] == "echo"


def test_parse_action_invalid():
    with pytest.raises(AgentError, match="could not parse"):
        parse_action("this is not json at all")


def test_agent_single_tool_then_answer():
    registry = ToolRegistry()
    registry.register(EchoTool())

    provider = ScriptedProvider([
        '{"action": "echo", "params": {"text": "hello"}}',
        '{"action": "final_answer", "answer": "I echoed hello"}',
    ])

    agent = Agent(registry, provider=provider, max_iterations=5)
    result = agent.run("Say hello")

    assert result.answer == "I echoed hello"
    assert len(result.steps) == 1
    assert result.steps[0].action == "echo"
    assert result.iterations == 2


def test_agent_direct_answer():
    registry = ToolRegistry()
    registry.register(EchoTool())

    provider = ScriptedProvider([
        '{"action": "final_answer", "answer": "42"}',
    ])

    agent = Agent(registry, provider=provider, max_iterations=5)
    result = agent.run("What is the answer?")

    assert result.answer == "42"
    assert len(result.steps) == 0
    assert result.iterations == 1


def test_agent_max_iterations_reached():
    registry = ToolRegistry()
    registry.register(EchoTool())

    responses = [
        '{"action": "echo", "params": {"text": "again"}}'
        for _ in range(10)
    ]
    provider = ScriptedProvider(responses)

    agent = Agent(registry, provider=provider, max_iterations=3)
    result = agent.run("Loop forever")

    assert result.iterations == 3
    assert "Stopped after 3" in result.answer
    assert len(result.steps) == 3


def test_agent_tool_failure_continues():
    registry = ToolRegistry()
    registry.register(EchoTool())

    provider = ScriptedProvider([
        '{"action": "nonexistent_tool", "params": {}}',
        '{"action": "final_answer", "answer": "I gave up"}',
    ])

    agent = Agent(registry, provider=provider, max_iterations=5)
    result = agent.run("Try bad tool")

    assert result.answer == "I gave up"
    assert len(result.steps) == 1
    assert result.steps[0].result.success is False