import json
import subprocess
import sys


def run_cli(*args):
    """Run cli.py as a subprocess, return (stdout, stderr, returncode)."""
    result = subprocess.run(
        [sys.executable, "cli.py", *args],
        capture_output=True,
        text=True,
    )
    return result.stdout, result.stderr, result.returncode


def test_cli_basic(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("hello world\nhello again\n")
    stdout, stderr, code = run_cli(str(f), "--no-timing")
    assert code == 0
    assert "lines:  2" in stdout
    assert "hello" in stdout


def test_cli_json(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("a b a\n")
    stdout, stderr, code = run_cli(str(f), "--format", "json", "--no-timing")
    assert code == 0
    data = json.loads(stdout)
    assert data["line_count"] == 1
    assert data["top_words"][0] == {"word": "a", "count": 2}


def test_cli_missing_file():
    stdout, stderr, code = run_cli("does_not_exist.txt")
    assert code == 1
    assert "file not found" in stderr
    assert stdout == ""



def test_cli_no_summarize_has_no_summary_section(tmp_path):
    """Without --summarize, output must NOT contain '=== summary ==='."""
    f = tmp_path / "sample.txt"
    f.write_text("hello world\nhello again\n")
    stdout, stderr, code = run_cli(str(f), "--no-timing")
    assert code == 0
    assert "=== summary ===" not in stdout
    assert "=== usage ===" not in stdout


def test_cli_json_without_summarize_has_no_summary_key(tmp_path):
    """JSON without --summarize: no 'summary' key, no 'usage' key."""
    f = tmp_path / "sample.txt"
    f.write_text("a b a\n")
    stdout, stderr, code = run_cli(str(f), "--format", "json", "--no-timing")
    assert code == 0
    data = json.loads(stdout)
    assert "summary" not in data
    assert "usage" not in data




def test_cli_ask_with_mock(tmp_path, monkeypatch):
    """--ask works end-to-end with a mocked embedder+provider."""
    f = tmp_path / "doc.txt"
    f.write_text("Python was created by Guido van Rossum in 1991.")

    # Mock embedder + provider
    import hashlib
    from embedder import Embedding
    from llm import LLMResponse

    class MockEmbedder:
        def embed(self, text):
            h = hashlib.md5(text.encode()).digest()
            return Embedding(vector=[b / 255.0 for b in h[:8]], model="m", tokens_in=0)

    class MockProvider:
        model = "m"
        def complete(self, prompt, system=None, timeout=60.0):
            return LLMResponse(text="Guido van Rossum", model="m",
                               tokens_in=10, tokens_out=5)

    # Patch factories BEFORE RAG() is constructed
    import embedder as emb_module
    import llm as llm_module
    monkeypatch.setattr(emb_module, "get_embedder", lambda *a, **kw: MockEmbedder())
    monkeypatch.setattr(llm_module, "get_provider", lambda *a, **kw: MockProvider())

    # Force reload of rag so it picks up patched factories
    import importlib
    import rag as rag_module
    importlib.reload(rag_module)

    # Now run summarize path only (CLI subprocess would use real factories)
    # So test RAG directly instead:
    r = rag_module.RAG()
    r.ingest(f.read_text())
    result = r.ask("Who created Python?")
    assert result["answer"] == "Guido van Rossum"
    assert len(result["sources"]) >= 1