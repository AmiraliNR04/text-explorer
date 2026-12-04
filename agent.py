"""Agent with tool calling. Tools are LLM-selectable actions."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ToolResult:
    """Result of running a tool."""
    success: bool
    output: str
    error: str = ""

    def __repr__(self) -> str:
        if self.success:
            return f"ToolResult(ok, {len(self.output)} chars)"
        return f"ToolResult(error={self.error!r})"


class ToolError(Exception):
    """Raised when a tool execution fails."""


class BaseTool:
    """Base class for all tools.

    Subclasses must define:
    - name: unique identifier (snake_case)
    - description: one-sentence description for the LLM
    - parameters: dict of param name → description
    - execute(**kwargs) → ToolResult
    """

    name: str = ""
    description: str = ""
    parameters: dict = {}

    def execute(self, **kwargs) -> ToolResult:
        raise NotImplementedError

    def schema(self) -> dict:
        """JSON-schema-like description for the LLM."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """A collection of tools that an Agent can use."""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if not tool.name:
            raise ToolError(f"tool {tool!r} has no name")
        if tool.name in self._tools:
            raise ToolError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def execute(self, name: str, **kwargs) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                success=False, output="",
                error=f"unknown tool: {name!r}",
            )
        try:
            return tool.execute(**kwargs)
        except ToolError as e:
            return ToolResult(success=False, output="", error=str(e))
        except Exception as e:
            return ToolResult(
                success=False, output="",
                error=f"unexpected error: {type(e).__name__}: {e}",
            )

    def list_tools(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def format_for_prompt(self) -> str:
        """Human-readable tool list for the agent prompt."""
        lines = []
        for tool in self._tools.values():
            lines.append(f"### {tool.name}")
            lines.append(f"  {tool.description}")
            if tool.parameters:
                lines.append("  Parameters:")
                for param, desc in tool.parameters.items():
                    lines.append(f"    - {param}: {desc}")
            lines.append("")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools