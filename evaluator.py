"""Evaluate RAG quality with simple, offline metrics.

Metrics:
- relevance: average cosine similarity of top-k retrieved chunks.
- faithfulness: fraction of answer words that appear in the context.
- retrieval_hit: did top-k contain the expected keywords?
"""

import re
from dataclasses import dataclass, field


@dataclass
class EvalResult:
    question: str
    answer: str
    relevance: float
    faithfulness: float
    hit: bool
    sources: list = field(default_factory=list)


# Common English stopwords — ignore when checking faithfulness.
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as", "and",
    "or", "but", "it", "its", "this", "that", "these", "those", "he", "she",
    "they", "we", "i", "you", "do", "does", "did", "so", "if", "then",
    "not", "no", "yes", "than", "very", "can", "will", "would", "should",
    "could", "may", "might", "must", "have", "has", "had",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-word chars, drop stopwords and short tokens."""
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def compute_relevance(retrieved: list) -> float:
    """Average cosine similarity of top-k chunks. 0.0 if empty."""
    if not retrieved:
        return 0.0
    return sum(r.score for r in retrieved) / len(retrieved)



REFUSAL_PHRASES = [
    "don't have enough information",
    "do not have enough information",
    "not enough information",
    "i don't know",
    "cannot answer",
    "can't answer",
]


def is_refusal(answer: str) -> bool:
    """True if the answer is a refusal ('I don't know')."""
    lower = answer.lower()
    return any(phrase in lower for phrase in REFUSAL_PHRASES)





def compute_faithfulness(answer: str, context: str) -> float:
    """Fraction of answer content-words that appear in the context.

    Refusals ("I don't know") are faithful by definition — they can't hallucinate.
    """
    if is_refusal(answer):
        return 1.0

    answer_words = set(tokenize(answer))
    if not answer_words:
        return 1.0
    context_words = set(tokenize(context))
    overlap = answer_words & context_words
    return len(overlap) / len(answer_words)

def compute_hit(retrieved: list, expected_keywords: list[str]) -> bool:
    """True if ANY retrieved chunk contains ALL expected keywords (case-insensitive)."""
    if not expected_keywords:
        return True  # nothing to check
    for r in retrieved:
        text = r.text.lower()
        if all(kw.lower() in text for kw in expected_keywords):
            return True
    return False


def evaluate_one(question: str, rag, expected_keywords: list[str],
                 top_k: int = 3) -> EvalResult:
    """Run RAG on one question and compute metrics."""
    result = rag.ask(question, top_k=top_k)

    # We need the retrieved chunks to compute relevance + hit
    retrieved = rag.retrieve(question, top_k=top_k)
    context = "\n\n".join(r.text for r in retrieved)

    return EvalResult(
        question=question,
        answer=result["answer"],
        relevance=compute_relevance(retrieved),
        faithfulness=compute_faithfulness(result["answer"], context),
        hit=compute_hit(retrieved, expected_keywords),
        sources=result["sources"],
    )


def evaluate_set(golden: list[dict], rag, top_k: int = 3) -> dict:
    """Run all questions in a golden set. Returns aggregate stats."""
    results = []
    for item in golden:
        r = evaluate_one(
            question=item["question"],
            rag=rag,
            expected_keywords=item.get("expected_keywords", []),
            top_k=top_k,
        )
        results.append(r)

    if not results:
        return {"count": 0}

    return {
        "count": len(results),
        "avg_relevance": sum(r.relevance for r in results) / len(results),
        "avg_faithfulness": sum(r.faithfulness for r in results) / len(results),
        "hit_rate": sum(1 for r in results if r.hit) / len(results),
        "results": results,
    }