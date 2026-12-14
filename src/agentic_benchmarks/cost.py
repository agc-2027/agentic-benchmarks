"""Token cost of a run, from its usage and a price table.

The price table is a YAML file with one entry per model, in US dollars per million tokens:

    models:
      <model id>: {input: ..., output: ..., cache_read: ..., cache_write: ...}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from agentic_benchmarks.record import Usage

TOKENS_PER_PRICE_UNIT = 1_000_000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


def load_prices(path: Path) -> dict[str, Price]:
    table = yaml.safe_load(path.read_text())
    return {model: Price(**price) for model, price in table["models"].items()}


def cost_usd(usage: Usage, price: Price) -> float:
    dollars = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    )
    return dollars / TOKENS_PER_PRICE_UNIT
