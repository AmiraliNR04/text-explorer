"""End-to-end test with a mock LLM provider — no real API call."""
import json
import subprocess
import sys


def test_full_pipeline_with_mock(tmp_path, monkeypatch):
    """Run the whole pipeline with a fake provider, verify JSON shape."""
    # Create input file
    f = tmp_path / "input.txt"
    f.write_text("hello world\nhello again\n")

    # Build a fake provider
    class FakeProvider:
        model = "fake"
        def complete(self, prompt, system=None, timeout=60.0):
            from llm import LLMResponse
            return LLMResponse(
                text='{"summary":"mock summary","key_points":["a"],"sentiment":"neutral"}',
                model="fake", tokens_in=10, tokens_out=5,
            )

    # Patch get_provider to return the fake
    import llm
    monkeypatch.setattr(llm, "get_provider", lambda *a, **kw: FakeProvider())
    # Re-import summarizer AFTER patch so it sees the new get_provider
    import importlib
    import summarizer
    importlib.reload(summarizer)

    # Run summarize directly (not subprocess — we want the patched version)
    from summarizer import summarize
    from usage import Usage

    usage = Usage()
    result = summarize("hello world", usage=usage)

    assert result["summary"] == "mock summary"
    assert usage.calls == 1
    assert usage.tokens_in == 10
    assert usage.tokens_out == 5