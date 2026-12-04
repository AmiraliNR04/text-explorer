import argparse
import json
import sys
from contextlib import nullcontext

from reader import FileReader
from analyzer import Analyzer
from context import timed_block


def filtered_reader(path, keyword):
    """Yield only lines containing keyword. Still lazy."""
    for line in FileReader(path):
        if keyword in line:
            yield line


def run_analysis(args):
    """Build the pipeline and run it once.

    Returns (stats, summary_or_None, usage_or_None).
    """
    if args.filter:
        lines = filtered_reader(args.path, args.filter)
    else:
        lines = FileReader(args.path)

    summary = None
    usage = None
    if args.summarize:
        from summarizer import summarize
        from usage import Usage
        usage = Usage()
        text_for_summary = "\n".join(
            filtered_reader(args.path, args.filter) if args.filter
            else FileReader(args.path)
        )
        summary = summarize(text_for_summary, max_chars=4000, usage=usage)

    analyzer = Analyzer(lines, top_n=args.top)
    stats = analyzer.analyze()
    return stats, summary, usage


def format_text(stats, args):
    out = []
    out.append(f"file:   {args.path}")
    out.append(f"lines:  {stats.line_count:,}")
    out.append(f"words:  {stats.word_count:,}")
    out.append(f"chars:  {stats.char_count:,}")
    out.append("")
    out.append(f"top {args.top} words:")
    for word, count in stats.top_words:
        out.append(f"  {count:>8}  {word}")
    return "\n".join(out)


def format_json(stats, args, summary=None, usage=None):
    data = {
        "path": args.path,
        "line_count": stats.line_count,
        "word_count": stats.word_count,
        "char_count": stats.char_count,
        "top_words": [{"word": w, "count": c} for w, c in stats.top_words],
    }
    if summary:
        data["summary"] = summary
    if usage:
        data["usage"] = {
            "calls": usage.calls,
            "tokens_in": usage.tokens_in,
            "tokens_out": usage.tokens_out,
            "cost_usd": round(usage.cost_usd, 6),
        }
    return json.dumps(data, indent=2, ensure_ascii=False)


def format_summary_text(summary):
    out = []
    out.append("\n=== summary ===")
    out.append(summary["summary"])
    out.append("\nkey points:")
    for point in summary["key_points"]:
        out.append(f"  - {point}")
    out.append(f"\nsentiment: {summary['sentiment']}")
    return "\n".join(out)


def format_summary_json(summary):
    return json.dumps({"summary": summary}, indent=2, ensure_ascii=False)




def format_usage_text(usage):
    out = []
    out.append("\n=== usage ===")
    out.append(f"calls:      {usage.calls}")
    out.append(f"tokens in:  {usage.tokens_in:,}")
    out.append(f"tokens out: {usage.tokens_out:,}")
    out.append(f"cost:       ${usage.cost_usd:.6f}")
    return "\n".join(out)



def main():
    parser = argparse.ArgumentParser(
        description="Analyze text files in a single pass, lazily.",
    )
    parser.add_argument("path", help="path to the text file")
    parser.add_argument("--top", type=int, default=10,
                        help="show top N words (default: 10)")
    parser.add_argument("--filter", type=str, default=None,
                        help="only analyze lines containing this keyword")
    parser.add_argument("--format", choices=["text", "json"], default="text",
                        help="output format (default: text)")
    parser.add_argument("--no-timing", action="store_true",
                        help="disable timing output")
    parser.add_argument("--summarize", action="store_true",
                        help="summarize the file content with an LLM")
    args = parser.parse_args()

    timer = nullcontext() if args.no_timing else timed_block("total")

    try:
        with timer:
            stats, summary, usage = run_analysis(args)
    except FileNotFoundError:
        print(f"error: file not found: {args.path}", file=sys.stderr)
        return 1
    except PermissionError:
        print(f"error: permission denied: {args.path}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if summary:
        if args.format == "json":
            print(format_summary_json(summary))
        else:
            print(format_summary_text(summary))
    
    
    if args.format == "json":
        print(format_json(stats, args, summary))
    else:
        print(format_text(stats, args))
        if summary:
            print(format_summary_text(summary))
        if usage:
            print(format_usage_text(usage))
    return 0


if __name__ == "__main__":
    sys.exit(main())