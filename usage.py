"""Track LLM token usage and estimate cost. Accumulator pattern."""

from dataclasses import dataclass, field


@dataclass
class Usage:
    """Cumulative usage across many LLM calls."""
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0

    def add(self, tokens_in: int, tokens_out: int, cost: float):
        """Accumulate one call's usage. This is the single-pass pattern."""
        self.calls += 1
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.cost_usd += cost

    def __repr__(self) -> str:
        return (
            f"Usage(calls={self.calls}, "
            f"tokens_in={self.tokens_in}, "
            f"tokens_out={self.tokens_out}, "
            f"cost=${self.cost_usd:.6f})"
        )


# Approximate pricing per 1M tokens (USD).
# Source: Cloudflare Workers AI pricing (Nov 2024).
# Note: Cloudflare charges per "neuron", not token — these are approximations
# for teaching. Real prices vary by model and change over time.
PRICING_PER_MILLION = {
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast": {
        "input": 0.27,
        "output": 0.85,
    },
    "@cf/meta/llama-3.1-8b-instruct": {
        "input": 0.05,
        "output": 0.15,
    },
}


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate cost in USD for a single call. Returns 0.0 if model unknown."""
    prices = PRICING_PER_MILLION.get(model)
    if not prices:
        return 0.0
    cost_in = (tokens_in / 1_000_000) * prices["input"]
    cost_out = (tokens_out / 1_000_000) * prices["output"]
    return cost_in + cost_out