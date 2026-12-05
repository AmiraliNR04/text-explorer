"""Agent loop: LLM decides which tool to call, iteratively."""

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from agent import ToolRegistry, ToolResult
from llm import get_provider, LLMError


AGENT_SYSTEM = """You are a helpful assistant that uses tools to answer questions.

Available tools are listed below. You can call ONE tool at a time.

When you want to call a tool, respond with EXACTLY this JSON format:
{"action": "tool_name", "params": {"param1": "value1"}}

When you have the final answer, respond with EXACTLY this JSON format:
{"action": "final_answer", "answer": "your answer here"}

Rules:
- Call ONE tool at a time, then wait for the result.
- Only call tools from the available list.
- Use the EXACT file path given to you — do not invent other paths.
- If a tool fails, either try another tool or give a final answer explaining.
- Give a final answer when you have enough information.
- Be concise in your final answer.
"""


class AgentError(Exception):
    """Base error for agent failures."""


@dataclass
class AgentStep:
    """One step in the agent's reasoning trace."""
    iteration: int
    action: str
    params: dict = field(default_factory=dict)
    result: Optional[ToolResult] = None


@dataclass
class AgentResult:
    """Final result of an agent run."""
    answer: str
    steps: list = field(default_factory=list)
    iterations: int = 0


def parse_action(text: str) -> dict:
    """Extract JSON action from LLM response. Handles ```json fences."""
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    raise AgentError(f"could not parse action from: {text[:200]!r}")


import time

class Agent:
    def __init__(self, registry: ToolRegistry, provider=None,
                 max_iterations: int = 5, file_path: str = None,
                 timeout_seconds: float = 120.0):
        self.registry = registry
        self.provider = provider or get_provider()
        self.max_iterations = max_iterations
        self.file_path = file_path
        self.timeout_seconds = timeout_seconds

    def run(self, question: str) -> AgentResult:
        """Run the agent loop until final answer or max iterations/timeout."""
        tools_desc = self.registry.format_for_prompt()
        history: list[AgentStep] = []
        start_time = time.time()

        for iteration in range(1, self.max_iterations + 1):
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > self.timeout_seconds:
                return AgentResult(
                    answer=(
                        f"Timeout after {elapsed:.1f}s "
                        f"(limit: {self.timeout_seconds}s). "
                        f"Tools used: {[s.action for s in history]}"
                    ),
                    steps=history,
                    iterations=iteration - 1,
                )

            prompt = self._build_prompt(question, tools_desc, history)
            try:
                response = self.provider.complete(prompt, system=AGENT_SYSTEM)
            except LLMError as e:
                raise AgentError(f"LLM failed at iteration {iteration}: {e}") from e

            try:
                action = parse_action(response.text)
            except AgentError as e:
                history.append(AgentStep(
                    iteration=iteration,
                    action="__parse_error__",
                    params={"raw": response.text[:200]},
                    result=ToolResult(
                        success=False, output="",
                        error=f"invalid JSON ({e}). Respond with valid JSON only.",
                    ),
                ))
                continue

            action_name = action.get("action", "")

            if action_name in ("final_answer", "answer"):
                return AgentResult(
                    answer=action.get("answer", ""),
                    steps=history,
                    iterations=iteration,
                )

            params = action.get("params", {})
            result = self.registry.execute(action_name, **params)
            history.append(AgentStep(
                iteration=iteration,
                action=action_name,
                params=params,
                result=result,
            ))

        return self._force_final(history)

    def _build_prompt(self, question, tools_desc, history) -> str:
        parts = [f"Available tools:\n\n{tools_desc}"]
        if self.file_path:
            parts.append(
                f"\nThe document being analyzed is at this EXACT path: '{self.file_path}'\n"
                f"Use this path when calling tools that need a 'path' parameter. "
                f"Do NOT invent other paths.\n"
            )
        parts.append(f"Question: {question}\n")
        if history:
            parts.append("Previous steps:")
            for step in history:
                parts.append(f"\nStep {step.iteration}:")
                parts.append(f"  Action: {step.action}")
                parts.append(f"  Params: {step.params}")
                if step.result:
                    if step.result.success:
                        parts.append(f"  Result: {step.result.output}")
                    else:
                        parts.append(f"  Error: {step.result.error}")
            parts.append("\nWhat is your next action?")
        else:
            parts.append("What is your first action?")
        return "\n".join(parts)

    def _force_final(self, history) -> AgentResult:
        used = [s.action for s in history]
        return AgentResult(
            answer=(
                f"Stopped after {self.max_iterations} iterations without a "
                f"final answer. Tools used: {used}"
            ),
            steps=history,
            iterations=self.max_iterations,
        )