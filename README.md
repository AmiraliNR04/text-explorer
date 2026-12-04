# Text Explorer

A single-pass CLI text analyzer with **LLM-powered summarization**.
Reads files lazily, computes stats in one pass, and (optionally)
summarizes with an LLM — all with cost tracking.

## Why

Most text tools either:

- **waste memory** (`readlines()` on a 5GB file), or
- **waste time** (four passes: stats + words + top + summary), or
- **hide LLM costs** (no token accounting)

`text-explorer` does all three in **one pass**, with **O(1) memory**, and
**per-call cost tracking** — so you know exactly what each run costs.

## Install

```bash
git clone https://github.com/AmiraliNR04/text-explorer.git
cd text-explorer
pip install -r requirements.txt
```

## Usage

```bash
# Basic stats
python cli.py data.txt --no-timing

# Top 5 words, no timing
python cli.py data.txt --top 5 --no-timing

# JSON output
python cli.py data.txt --format json --no-timing

# Only lines containing "error"
python cli.py data.txt --filter error --no-timing

# With LLM summarization (requires API key — see .env.example)
python cli.py data.txt --summarize --no-timing

# Full JSON with summary + usage
python cli.py data.txt --summarize --format json --no-timing

# Help
python cli.py --help
```

### Sample output

```text
file:   sample.txt
lines:  2
words:  4
chars:  24

top 2 words:
         2  hello
         1  world

=== summary ===
The text is a simple greeting repeated twice.

key points:
  - The greeting is 'hello world'
  - It is followed by 'hello again'
  - The tone is casual

sentiment: neutral

=== usage ===
calls:      1
tokens in:  163
tokens out: 48
cost:       $0.000085
```

## Architecture

| Module | Responsibility |
|---|---|
| `reader.py` | Lazy line-by-line file reader (generator) |
| `analyzer.py` | Single-pass analyzer (counts + top words) |
| `timing.py` | `@timed` decorator (function-level) |
| `context.py` | Context managers (`@contextmanager` + class) |
| `retry.py` | `@retry` with exponential backoff |
| `llm.py` | LLM provider abstraction (OpenAI-compatible) |
| `summarizer.py` | Structured JSON summarizer with retry |
| `usage.py` | Token + cost accumulator |
| `cli.py` | CLI (argparse, JSON output, exit codes) |

**Key principles:**

- `Analyzer` is a library — it never prints. The CLI decides output.
- `llm.py` is provider-agnostic. Switch from Cloudflare to any OpenAI-compatible gateway by changing `base_url` + `api_key_env`.
- `@retry` retries only **transient** errors (429, 5xx, timeout) — never 401/400.

## Tests

```bash
python -m pytest -v
```

**26 tests**, all mocked — **no real LLM calls** in tests. Runs in <3 seconds.
Covers:

- Lazy reading (`test_is_lazy`)
- Single-pass aggregation (`test_is_single_pass`)
- Retry with backoff (`test_timed_block_logs_on_error`, `test_session_failure`)
- LLM JSON parsing (`test_summarize_happy_path`)
- Markdown fence stripping (`test_summarize_strips_markdown_fences`)
- Invalid JSON handling (`test_summarize_invalid_json_raises`)
- Usage accumulation (`test_summarize_usage_accumulates`)
- CLI exit codes (`test_cli_missing_file`)
- JSON shape (`test_cli_json`, `test_cli_json_without_summarize_has_no_summary_key`)

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Currently supported: **Cloudflare Workers AI** (OpenAI-compatible).
See `llm.py` → `get_provider()` for other providers.

## Design notes

- **Single-pass**: all stats computed in one loop. A 10GB file is read once.
- **Lazy**: nothing is read until the first line is requested.
- **`--filter`** changes the meaning of stats: `line_count` counts matching lines.
- **`--no-timing`** disables all timing output.
- **`--summarize`** opts into LLM (re-reads file — trade-off documented).
- **Exit codes**: `0` = success, `1` = error. Errors → `stderr`, output → `stdout`.
- **Timing → stderr** so `| jq` and pipelines stay clean.

## Roadmap

- [x] Week 1: core pipeline (reader, analyzer, CLI, tests, v0.1.0)
- [x] Day 1 (W2): LLM provider abstraction (Cloudflare Workers AI)
- [x] Day 2 (W2): structured JSON summarizer
- [x] Day 3 (W2): `--summarize` flag
- [x] Day 4 (W2): `@retry` with exponential backoff
- [x] Day 5 (W2): usage tracking + cost estimation
- [x] Day 6 (W2): LLM tests with mocks
- [x] Day 7 (W2): v0.2.0

## License

MIT