# Text Explorer

A single-pass CLI text analyzer with **LLM summarization**,
**RAG-powered Q&A**, and a **multi-step Agent** — all with cost tracking.

> **🔗 Live Demo:** [https://text-explorer-f46ccfa96272.sam.apps.haiocloud.com/docs](https://text-explorer-f46ccfa96272.sam.apps.haiocloud.com/docs)

## Why

Most text tools either:

- **waste memory** (`readlines()` on a 5GB file), or
- **waste time** (four passes: stats + words + top + summary), or
- **hide LLM costs** (no token accounting), or
- **hallucinate** (no grounding in the source), or
- **need a human** to decide which tool to use

`text-explorer` does all of this in **one pass**, with **O(1) memory**,
**per-call cost tracking**, **RAG with citations**, and a **multi-step Agent**
that picks its own tools.

## Features

- **Lazy reading** — a 10GB file uses ~8KB of RAM
- **Single-pass stats** — line count, word count, top words, all at once
- **LLM summarization** — structured JSON (summary, key_points, sentiment)
- **RAG Q&A** — ask questions, get answers with source citations
- **Multi-step Agent** — the LLM picks which tools to call, iteratively
- **Retry with backoff** — resilient to transient API errors
- **Usage tracking** — token count + cost per call
- **Offline tests** — 68 tests, mocked, run in <3 seconds

## Live Demo

A live deployment of the API is running on Haio:

**https://text-explorer-f46ccfa96272.sam.apps.haiocloud.com/docs**

Try these endpoints directly from the Swagger UI:

- `GET /health` — health check
- `POST /analyze` — upload a text file, get stats
- `POST /summarize` — upload a text file, get LLM summary
- `POST /ask` — upload a file + question, get RAG answer with citations
- `POST /agent` — upload a file + question, let the agent pick its own tools

> **Note:** The demo uses a free-tier deployment. The first request after
> a period of inactivity may take ~30 seconds to wake the container.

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
See `llm.py` → `get_provider()` and `embedder.py` → `get_embedder()`.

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

# RAG: ask a question
python cli.py data.txt --ask "What is this about?" --no-timing

# Agent: multi-step, self-directed tool use
python cli.py data.txt --agent "Summarize and analyze this file" --no-timing

# See the agent's reasoning
python cli.py data.txt --agent "What's important?" --verbose-agent --no-timing

# Everything, as JSON
python cli.py data.txt --summarize --ask "Who?" --agent "Explain" \
    --format json --no-timing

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

=== agent answer ===
The file is about Python, its creator Guido van Rossum (1991),
and its use in AI and data science.

(iterations: 4)

=== agent reasoning ===

[1] action: summarize
    params: {'path': 'sample.txt'}
    result: Summary: Python was created by Guido van Rossum...

[2] action: analyze
    params: {'path': 'sample.txt', 'top_n': 10}
    result: lines: 2 words: 17 chars: 84...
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
| `agent.py` | Tool abstraction (`BaseTool`, `ToolRegistry`) |
| `tools.py` | Three concrete tools (analyze, summarize, search) |
| `agent_loop.py` | Multi-step Agent (`Agent`, `AgentStep`, `AgentResult`) |
| `cli.py` | CLI (argparse, JSON output, exit codes) |

**Key principles:**

- `Analyzer` is a library — it never prints. The CLI decides output.
- `llm.py` and `embedder.py` are provider-agnostic. Switch providers by changing `base_url` + `api_key_env`.
- `@retry` retries only **transient** errors (429, 5xx, timeout) — never 401/400.
- RAG returns **citations** — every answer points to its source chunks.
- Agent uses **`max_iterations`** + **`timeout_seconds`** to prevent runaway loops.
- Tools validate and coerce params — `'10'` becomes `10`, `top_n=1000` is rejected.

## Agent design

The Agent loop:

1. Build a prompt with **all tool schemas** + the file path
2. LLM responds with **JSON**: `{"action": "...", "params": {...}}`
3. If action is a tool → execute, add result to history, loop
4. If action is `final_answer` → return
5. **Safety**: `max_iterations` (default 5) + `timeout_seconds` (default 120)

The Agent **never** invents file paths — the prompt shows the exact path.

## Tests

```bash
python -m pytest -v
```

**68 tests**, all mocked — **no real LLM or embedding calls** in tests.
Runs in **<3 seconds**.

Covers:

- Lazy reading, single-pass aggregation (`test_is_lazy`, `test_is_single_pass`)
- Retry with backoff (`test_timed_block_logs_on_error`)
- LLM JSON parsing + markdown fence stripping
- Usage accumulation
- RAG pipeline + empty store
- Evaluation metrics (relevance, faithfulness, hit)
- Refusal detection
- Agent: multi-tool sequences, JSON recovery, path injection, error retry
- Agent safety: timeout, coercion, validation
- CLI: exit codes, JSON shape, `--ask`, `--agent` (all with mocks)

## RAG Evaluation

The `evaluator.py` module provides three offline metrics:

- **relevance** — average cosine similarity of top-k retrieved chunks
- **faithfulness** — fraction of answer words that appear in the context
- **hit** — did top-k contain the expected keywords?

Refusals ("I don't know") are treated as faithful by definition.

## Design notes

- **Single-pass**: all stats computed in one loop. A 10GB file is read once.
- **Lazy**: nothing is read until the first line is requested.
- **`--filter`** changes the meaning of stats: `line_count` counts matching lines.
- **`--summarize` / `--ask` / `--agent`** re-read the file (LLM needs full text — trade-off documented).
- **Exit codes**: `0` = success, `1` = error. Errors → `stderr`, output → `stdout`.
- **Timing → stderr** so `| jq` and pipelines stay clean.
- **Word-aware chunking** — no mid-word cuts, overlap preserves context.

## Roadmap

- [x] Week 1: core pipeline (reader, analyzer, CLI, tests, v0.1.0)
- [x] Week 2: LLM integration (summarizer, retry, usage, v0.2.0)
- [x] Week 3: RAG (embedding, chunker, RAG, evaluator, v0.3.0)
- [x] Day 1 (W4): tool abstraction
- [x] Day 2 (W4): three concrete tools
- [x] Day 3 (W4): agent loop
- [x] Day 4 (W4): `--agent` flag
- [x] Day 5 (W4): agent safety (timeout, coercion, validation)
- [x] Day 6 (W4): full agent tests
- [x] Day 7 (W4): v0.4.0

## License

MIT