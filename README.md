# Text Explorer

A single-pass CLI text analyzer with **LLM summarization** and
**RAG-powered Q&A**. Reads files lazily, computes stats in one pass,
summarizes and answers questions about documents — with cost tracking.

## Why

Most text tools either:

- **waste memory** (`readlines()` on a 5GB file), or
- **waste time** (four passes: stats + words + top + summary), or
- **hide LLM costs** (no token accounting), or
- **hallucinate** (no grounding in the source)

`text-explorer` does all of this in **one pass**, with **O(1) memory**,
**per-call cost tracking**, and **RAG with citations** — so every answer
points back to its source.

## Features

- **Lazy reading** — a 10GB file uses ~8KB of RAM
- **Single-pass stats** — line count, word count, top words, all at once
- **LLM summarization** — structured JSON (summary, key_points, sentiment)
- **RAG Q&A** — ask questions, get answers with source citations
- **Retry with backoff** — resilient to transient API errors
- **Usage tracking** — token count + cost per call
- **Offline tests** — 42 tests, mocked, run in <3 seconds

## Install

```bash
git clone https://github.com/AmiraliNR04/text-explorer.git
cd text-explorer
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Currently supported: **Cloudflare Workers AI** (OpenAI-compatible).
See `llm.py` → `get_provider()` and `embedder.py` → `get_embedder()` for
adding other providers.

## Usage

```bash
# Basic stats
python cli.py data.txt --no-timing

# Top 5 words
python cli.py data.txt --top 5 --no-timing

# JSON output
python cli.py data.txt --format json --no-timing

# Only lines containing "error"
python cli.py data.txt --filter error --no-timing

# LLM summarization
python cli.py data.txt --summarize --no-timing

# RAG: ask a question about the document
python cli.py data.txt --ask "What is this document about?" --no-timing

# Combine: stats + summary + Q&A
python cli.py data.txt --summarize --ask "Who is the author?" --no-timing

# Full JSON with everything
python cli.py data.txt --summarize --ask "Who?" --format json --no-timing

# Help
python cli.py --help
```

### Sample output

```text
file:   sample.txt
lines:  2
words:  17
chars:  84

top 2 words:
         1  Python
         1  created

=== summary ===
Python was created by Guido van Rossum in 1991 and is used for AI.

key points:
  - Python was created in 1991
  - Guido van Rossum is the creator
  - Used for AI and data science

sentiment: neutral

=== usage ===
calls:      1
tokens in:  182
tokens out: 63
cost:       $0.000103

=== answer ===
Guido van Rossum created Python in 1991.

=== sources ===
  [chunk 1] score=0.85 (0-84)
    'Python was created by Guido van Rossum in 1991. It is used for AI.'
```

## Architecture

| Module | Responsibility |
|---|---|
| `reader.py` | Lazy line-by-line file reader (generator) |
| `analyzer.py` | Single-pass analyzer (counts + top words) |
| `timing.py` | `@timed` decorator |
| `context.py` | Context managers (`@contextmanager` + class) |
| `retry.py` | `@retry` with exponential backoff |
| `llm.py` | LLM provider abstraction (OpenAI-compatible) |
| `summarizer.py` | Structured JSON summarizer with retry |
| `usage.py` | Token + cost accumulator |
| `embedder.py` | Embedding provider abstraction |
| `vector_store.py` | In-memory vector store with cosine similarity |
| `chunker.py` | Paragraph-first chunker with word-aware overlap |
| `rag.py` | RAG pipeline (chunk → embed → retrieve → LLM) |
| `evaluator.py` | RAG quality metrics (relevance, faithfulness, hit) |
| `cli.py` | CLI (argparse, JSON output, exit codes) |

**Key principles:**

- `Analyzer` is a library — it never prints. The CLI decides output.
- `llm.py` and `embedder.py` are provider-agnostic. Switch providers by changing `base_url` + `api_key_env`.
- `@retry` retries only **transient** errors (429, 5xx, timeout) — never 401/400.
- RAG returns **citations** — every answer points to its source chunks.
- Chunker uses **word-aware overlap** — no mid-word cuts.

## Tests

```bash
python -m pytest -v
```

**42 tests**, all mocked — **no real LLM or embedding calls** in tests.
Runs in **<3 seconds**.

Covers:

- Lazy reading (`test_is_lazy`)
- Single-pass aggregation (`test_is_single_pass`)
- Retry with backoff (`test_timed_block_logs_on_error`)
- LLM JSON parsing (`test_summarize_happy_path`)
- Markdown fence stripping (`test_summarize_strips_markdown_fences`)
- Invalid JSON handling (`test_summarize_invalid_json_raises`)
- Usage accumulation (`test_summarize_usage_accumulates`)
- RAG pipeline (`test_rag_ask_calls_llm_with_context`)
- RAG empty store (`test_rag_ask_empty_store`)
- Evaluation metrics (`test_faithfulness_hallucination`, `test_hit_*`)
- Refusal detection (`test_faithfulness_refusal_is_1`)
- CLI exit codes (`test_cli_missing_file`)
- JSON shape (`test_cli_json_without_summarize_has_no_summary_key`)

## RAG Evaluation

The `evaluator.py` module provides three offline metrics:

- **relevance** — average cosine similarity of top-k retrieved chunks
- **faithfulness** — fraction of answer words that appear in the context
- **hit** — did top-k contain the expected keywords?

These are **approximate** (not LLM-as-judge), but they catch regressions
and blatant hallucinations. Refusals ("I don't know") are treated as
faithful by definition.

## Design notes

- **Single-pass**: all stats computed in one loop. A 10GB file is read once.
- **Lazy**: nothing is read until the first line is requested.
- **`--filter`** changes the meaning of stats: `line_count` counts matching lines.
- **`--summarize` / `--ask`** re-read the file (LLM needs full text — trade-off documented).
- **Exit codes**: `0` = success, `1` = error. Errors → `stderr`, output → `stdout`.
- **Timing → stderr** so `| jq` and pipelines stay clean.
- **Word-aware chunking** — no mid-word cuts, overlap preserves context.

## Roadmap

- [x] Week 1: core pipeline (reader, analyzer, CLI, tests, v0.1.0)
- [x] Week 2: LLM integration (summarizer, retry, usage, v0.2.0)
- [x] Day 1 (W3): embedding + vector store
- [x] Day 2 (W3): word-aware chunker
- [x] Day 3 (W3): RAG pipeline
- [x] Day 4 (W3): `--ask` flag
- [x] Day 5 (W3): RAG evaluation
- [x] Day 6 (W3): tests with mocks
- [x] Day 7 (W3): v0.3.0

## License

MIT