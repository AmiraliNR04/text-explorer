"""Concrete tools for the agent: analyze, summarize, search."""

from analyzer import Analyzer
from agent import BaseTool, ToolRegistry, ToolResult
from rag import RAG
from reader import FileReader
from summarizer import summarize


class AnalyzeTool(BaseTool):
    name = "analyze"
    description = "Analyze a text file and return statistics (lines, words, chars, top words). Fast, no LLM."
    parameters = {
        "path": "path to the text file to analyze",
        "top_n": "number of top words to return (default: 10)",
    }

    def execute(self, path: str, top_n=10) -> ToolResult:
        try:
            # Coerce top_n to int (LLM sometimes sends strings)
            try:
                top_n = int(top_n)
            except (ValueError, TypeError):
                return ToolResult(
                    success=False, output="",
                    error=f"top_n must be an integer, got {top_n!r}",
                )
            if top_n < 1 or top_n > 100:
                return ToolResult(
                    success=False, output="",
                    error=f"top_n must be between 1 and 100, got {top_n}",
                )

            stats = Analyzer(FileReader(path), top_n=top_n).analyze()
        except FileNotFoundError:
            return ToolResult(success=False, output="", error=f"file not found: {path}")
        except Exception as e:
            return ToolResult(success=False, output="", error=f"{type(e).__name__}: {e}")

        lines = [
            f"lines: {stats.line_count}",
            f"words: {stats.word_count}",
            f"chars: {stats.char_count}",
            "top words:",
        ]
        for word, count in stats.top_words:
            lines.append(f"  {count}  {word}")
        return ToolResult(success=True, output="\n".join(lines))


class SummarizeTool(BaseTool):
    name = "summarize"
    description = "Summarize a text file using an LLM. Returns summary, key points, and sentiment."
    parameters = {
        "path": "path to the text file to summarize",
    }

    def __init__(self, provider=None):
        self.provider = provider

    def execute(self, path: str) -> ToolResult:
        try:
            text = "\n".join(FileReader(path))
            if not text.strip():
                return ToolResult(success=False, output="", error="file is empty")
            result = summarize(text, provider=self.provider, max_chars=4000)
        except FileNotFoundError:
            return ToolResult(success=False, output="", error=f"file not found: {path}")
        except Exception as e:
            return ToolResult(success=False, output="", error=f"{type(e).__name__}: {e}")

        lines = [f"Summary: {result['summary']}", "", "Key points:"]
        for point in result["key_points"]:
            lines.append(f"  - {point}")
        lines.append(f"\nSentiment: {result['sentiment']}")
        return ToolResult(success=True, output="\n".join(lines))


class SearchTool(BaseTool):
    name = "search"
    description = "Search the document for information to answer a question. Returns an answer with source citations. Use for specific factual questions."
    parameters = {
        "question": "the question to search for in the document",
    }

    def __init__(self, rag: RAG = None, path: str = None):
        if rag is None:
            if path is None:
                raise ValueError("either rag or path must be provided")
            rag = RAG()
            rag.ingest("\n".join(FileReader(path)))
        self.rag = rag

    def execute(self, question: str) -> ToolResult:
        if not question or not question.strip():
            return ToolResult(
                success=False, output="",
                error="question cannot be empty",
            )
        if len(question) > 1000:
            return ToolResult(
                success=False, output="",
                error=f"question too long ({len(question)} chars, max 1000)",
            )
        try:
            result = self.rag.ask(question.strip(), top_k=3)
        except Exception as e:
            return ToolResult(success=False, output="", error=f"{type(e).__name__}: {e}")

        if not result.get("sources"):
            return ToolResult(success=True, output=result["answer"])

        lines = [f"Answer: {result['answer']}", "", "Sources:"]
        for src in result["sources"]:
            lines.append(f"  [chunk {src['chunk']}] score={src['score']}")
            lines.append(f"    {src['preview']!r}")
        return ToolResult(success=True, output="\n".join(lines))


def build_registry(path: str, provider=None, rag: RAG = None) -> ToolRegistry:
    """Build a registry with all three tools for a given file.

    - AnalyzeTool: stateless, no deps
    - SummarizeTool: uses the given provider (or default)
    - SearchTool: needs a RAG instance; creates one from path if not given
    """
    registry = ToolRegistry()
    registry.register(AnalyzeTool())
    registry.register(SummarizeTool(provider=provider))
    registry.register(SearchTool(rag=rag, path=path))
    return registry