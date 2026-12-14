"""Token cost of a run, from its usage and a price table.

The price table is a YAML file with one entry per model, in US dollars per million tokens:

    models:
      <model id>: {input: ..., output: ..., cache_read: ..., cache_write: ...}

A kind of token may be left out. A run that used tokens of that kind then has no cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from agentic_benchmarks.record import NOT_AVAILABLE, Usage

TOKENS_PER_PRICE_UNIT = 1_000_000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens. NOT_AVAILABLE for a kind of token the price table does not list."""

    input: float
    output: float
    cache_read: float
    cache_write: float = NOT_AVAILABLE


def load_prices(path: Path) -> dict[str, Price]:
    table = yaml.safe_load(path.read_text())
    return {model: Price(**price) for model, price in table["models"].items()}


def cost_usd(usage: Usage, price: Price) -> float:
    """What the tokens of a run cost at `price`, NOT_AVAILABLE when tokens of a kind without a price were used."""
    used = (
        (usage.input_tokens, price.input),
        (usage.output_tokens, price.output),
        (usage.cache_read_tokens, price.cache_read),
        (usage.cache_write_tokens, price.cache_write),
    )
    if any(tokens > 0 and rate == NOT_AVAILABLE for tokens, rate in used):
        return NOT_AVAILABLE
    dollars = sum(tokens * rate for tokens, rate in used if tokens > 0)
    return dollars / TOKENS_PER_PRICE_UNIT
