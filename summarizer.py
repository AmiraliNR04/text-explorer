"""Summarize text using an LLM. Returns structured output."""

import json

from llm import get_provider, LLMError


SYSTEM_PROMPT = """You are a precise text summarizer.
Rules:
- Always answer in the SAME language as the input text.
  If input is Persian, answer in Persian.
- Return ONLY valid JSON. No markdown, no code fences, no explanations.
- Be concise: summary in 3 sentences max, key_points in 3 bullets max.
- sentiment must be exactly one of: positive, negative, neutral."""


def summarize(text: str, provider=None, max_chars: int = 4000) -> dict:
    """Summarize text in a single LLM call.

    Returns a dict with keys: summary, key_points, sentiment.
    """
    if not text or not text.strip():
        raise ValueError("cannot summarize empty text")

    # truncate to avoid token limits
    if len(text) > max_chars:
        text = text[:max_chars] + "..."

    provider = provider or get_provider()

    prompt = f"""Summarize the following text. Return ONLY valid JSON in this exact format:
{{"summary": "...", "key_points": ["...", "..."], "sentiment": "positive|negative|neutral"}}

Text:
{text}"""

    try:
        response = provider.complete(prompt=prompt, system=SYSTEM_PROMPT)
    except LLMError as e:
        raise LLMError(f"summarization failed: {e}") from e

    # LLM might wrap JSON in ```json ... ``` even when told not to
    raw = response.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LLMError(f"LLM returned invalid JSON: {raw[:200]}") from e

    return {
        "summary": data.get("summary", ""),
        "key_points": data.get("key_points", []),
        "sentiment": data.get("sentiment", "neutral"),
    }