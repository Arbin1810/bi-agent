"""
Token pricing table (Phase B4).

Hardcoded — update here when prices change. Local Ollama models are
$0.00; unknown models default to $0.00 so a missing entry never
inflates an estimate. Phase D's cloud switch adds rows here.
"""

from __future__ import annotations

# USD per 1,000 tokens.
PRICING_USD_PER_1K_TOKENS: dict[str, dict[str, float]] = {
    # Local (Ollama) — free
    "llama3.1":          {"prompt": 0.0,    "completion": 0.0},
    "llama3.1:8b":       {"prompt": 0.0,    "completion": 0.0},
    "qwen2.5:7b":        {"prompt": 0.0,    "completion": 0.0},
    "nomic-embed-text":  {"prompt": 0.0,    "completion": 0.0},
    # Phase D cloud candidates (update when you switch)
    "gpt-4o-mini":       {"prompt": 0.00015, "completion": 0.0006},
    "gpt-4o":            {"prompt": 0.0025,  "completion": 0.01},
    "claude-haiku-3.5":  {"prompt": 0.0008,  "completion": 0.004},
    "claude-sonnet-4":   {"prompt": 0.003,   "completion": 0.015},
}

_DEFAULT_PRICING = {"prompt": 0.0, "completion": 0.0}


def pricing_for(model: str) -> dict[str, float]:
    return PRICING_USD_PER_1K_TOKENS.get(model, _DEFAULT_PRICING)


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return estimated cost in USD. Never raises; unknown model → 0.0."""
    p = pricing_for(model)
    return round(
        (prompt_tokens / 1000.0) * p["prompt"]
        + (completion_tokens / 1000.0) * p["completion"],
        8,
    )