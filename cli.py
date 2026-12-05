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

    Returns (stats, summary, usage, rag_result, agent_result).
    """
    if args.filter:
        lines = filtered_reader(args.path, args.filter)
    else:
        lines = FileReader(args.path)

    summary = None
    usage = None
    rag_result = None
    agent_result = None

    if args.summarize:
        from summarizer import summarize
        from usage import Usage
        usage = Usage()
        text_for_summary = "\n".join(
            filtered_reader(args.path, args.filter) if args.filter
            else FileReader(args.path)
        )
        summary = summarize(text_for_summary, max_chars=4000, usage=usage)

    if args.ask:
        from rag import RAG
        text_for_rag = "\n".join(
            filtered_reader(args.path, args.filter) if args.filter
            else FileReader(args.path)
        )
        rag = RAG()
        rag.ingest(text_for_rag)
        rag_result = rag.ask(args.ask)

    if args.agent:
        from agent_loop import Agent
        from tools import build_registry
        registry = build_registry(args.path)
        agent = Agent(
            registry,
            max_iterations=5,
            file_path=args.path,
            timeout_seconds=60.0,   
        )
        agent_result = agent.run(args.agent)

    analyzer = Analyzer(lines, top_n=args.top)
    stats = analyzer.analyze()
    return stats, summary, usage, rag_result, agent_result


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


def format_json(stats, args, summary=None, usage=None, rag_result=None, agent_result=None):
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
    if rag_result:
        data["rag"] = {
            "question": args.ask,
            "answer": rag_result["answer"],
            "sources": rag_result["sources"],
        }
    if agent_result:
        data["agent"] = {
            "question": args.agent,
            "answer": agent_result.answer,
            "iterations": agent_result.iterations,
            "steps": [
                {
                    "iteration": s.iteration,
                    "action": s.action,
                    "params": s.params,
                    "success": s.result.success if s.result else None,
                    "error": s.result.error if s.result and not s.result.success else None,
                }
                for s in agent_result.steps
            ],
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



def format_rag_text(rag_result):
    out = []
    out.append("\n=== answer ===")
    out.append(rag_result["answer"])
    if rag_result.get("sources"):
        out.append("\n=== sources ===")
        for src in rag_result["sources"]:
            out.append(
                f"  [chunk {src['chunk']}] score={src['score']} "
                f"({src['start']}-{src['end']})"
            )
            out.append(f"    {src['preview']!r}")
    return "\n".join(out)



def format_agent_text(agent_result, verbose=False):
    out = []
    out.append("\n=== agent answer ===")
    out.append(agent_result.answer)
    out.append(f"\n(iterations: {agent_result.iterations})")

    if verbose and agent_result.steps:
        out.append("\n=== agent reasoning ===")
        for step in agent_result.steps:
            out.append(f"\n[{step.iteration}] action: {step.action}")
            if step.params:
                out.append(f"    params: {step.params}")
            if step.result:
                if step.result.success:
                    preview = step.result.output[:200].replace("\n", " ")
                    out.append(f"    result: {preview}")
                else:
                    out.append(f"    error: {step.result.error}")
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
    parser.add_argument("--ask", type=str, default=None,
                        help="ask a question about the file content")
    parser.add_argument("--agent", type=str, default=None,
                        help="use a multi-step agent to answer the question")
    parser.add_argument("--verbose-agent", action="store_true",
                        help="show the agent's reasoning steps")
    args = parser.parse_args()

    timer = nullcontext() if args.no_timing else timed_block("total")

    try:
        with timer:
            stats, summary, usage, rag_result, agent_result = run_analysis(args)
    except FileNotFoundError:
        print(f"error: file not found: {args.path}", file=sys.stderr)
        return 1
    except PermissionError:
        print(f"error: permission denied: {args.path}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    
    
    
    if args.format == "json":
        print(format_json(stats, args, summary, usage, rag_result, agent_result))
    else:
        print(format_text(stats, args))
        if summary:
            print(format_summary_text(summary))
        if usage:
            print(format_usage_text(usage))
        if rag_result:
            print(format_rag_text(rag_result))
        if agent_result:
            print(format_agent_text(agent_result, args.verbose_agent))
    return 0


if __name__ == "__main__":
    sys.exit(main())