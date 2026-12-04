import json

import pytest

from llm import LLMError, LLMResponse, RetryableLLMError
from summarizer import summarize


class MockProvider:
    """A fake provider that returns a canned response."""

    def __init__(self, text: str, model: str = "mock-model",
                 tokens_in: int = 10, tokens_out: int = 5):
        self.text = text
        self.model = model
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.calls = 0

    def complete(self, prompt, system=None, timeout=60.0):
        self.calls += 1
        return LLMResponse(
            text=self.text,
            model=self.model,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
        )


def test_summarize_happy_path():
    """Valid JSON → parsed correctly."""
    mock = MockProvider(
        text='{"summary": "a summary", "key_points": ["p1", "p2"], "sentiment": "positive"}'
    )
    result = summarize("some text", provider=mock)
    assert result["summary"] == "a summary"
    assert result["key_points"] == ["p1", "p2"]
    assert result["sentiment"] == "positive"
    assert mock.calls == 1


def test_summarize_strips_markdown_fences():
    """LLM wraps JSON in ```json ... ``` → still parsed."""
    mock = MockProvider(
        text='```json\n{"summary": "x", "key_points": [], "sentiment": "neutral"}\n```'
    )
    result = summarize("text", provider=mock)
    assert result["summary"] == "x"


def test_summarize_invalid_json_raises():
    """LLM returns garbage → LLMError, not silent failure."""
    mock = MockProvider(text="this is not JSON at all")
    with pytest.raises(LLMError, match="invalid JSON"):
        summarize("text", provider=mock)


def test_summarize_empty_input_raises():
    """Empty text → ValueError before calling LLM."""
    mock = MockProvider(text="unused")
    with pytest.raises(ValueError, match="empty"):
        summarize("", provider=mock)
    assert mock.calls == 0  # never called the LLM


def test_summarize_truncates_long_text():
    """Long input → max_chars enforced before LLM call."""
    captured = {}

    class CapturingProvider:
        model = "m"
        def complete(self, prompt, system=None, timeout=60.0):
            captured["prompt"] = prompt
            return LLMResponse(
                text='{"summary":"x","key_points":[],"sentiment":"neutral"}',
                model="m", tokens_in=1, tokens_out=1,
            )

    long_text = "a" * 10_000
    summarize(long_text, provider=CapturingProvider(), max_chars=100)
    # prompt should NOT contain 10,000 'a's
    assert len(captured["prompt"]) < 500


def test_summarize_usage_accumulates():
    """usage passed in → updated once per call."""
    from usage import Usage

    mock = MockProvider(
        text='{"summary":"x","key_points":[],"sentiment":"neutral"}',
        tokens_in=100, tokens_out=50,
    )
    usage = Usage()
    summarize("text", provider=mock, usage=usage)
    assert usage.calls == 1
    assert usage.tokens_in == 100
    assert usage.tokens_out == 50