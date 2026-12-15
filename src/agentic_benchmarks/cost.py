"""Token cost of a run, from the tokens of each of its requests and a price table.

A run is many requests to the model, and the price per token depends on the request:
a provider can charge more for a request above a context size, and more for a cache
write that is kept for a long time. So each request is priced by itself, and the costs
are added. Pricing the totals of the run at one rate gives too little.

The price table is a YAML file with one entry per model, in US dollars per million tokens:

    as_of: <the day the rates last changed>
    models:
      <model>:
        catalogue: <provider>/<model>    optional: its entry in the model catalogue, for `bench prices`
        input: ...
        output: ...
        cache_read: ...
        cache_write: ...             optional: a cache write kept for a short time
        long_cache_write: ...        optional: a cache write kept for a long time
        large_request:               optional: the rates of a request above a context size
          above_context_tokens: ...
          input: ...
          output: ...
          cache_read: ...
          cache_write: ...
          long_cache_write: ...

A kind of token may be left out. A run that used tokens of that kind then has no cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from agentic_benchmarks.record import NAME_NOT_AVAILABLE, NOT_AVAILABLE, RequestUsage

TOKENS_PER_PRICE_UNIT = 1_000_000
# What a model's entry holds besides its base rates.
NOT_RATES = ("large_request", "catalogue")


@dataclass(frozen=True)
class Rates:
    """US dollars per million tokens. NOT_AVAILABLE for a kind of token the price table does not list."""

    input: float
    output: float
    cache_read: float
    cache_write: float = NOT_AVAILABLE
    long_cache_write: float = NOT_AVAILABLE


@dataclass(frozen=True)
class Price:
    """The rates of a model, and the rates of its requests above a context size if they differ."""

    rates: Rates
    large_request_above_tokens: int | None = None  # None when the model has one set of rates
    large_request_rates: Rates | None = None


def load_prices(path: Path) -> dict[str, Price]:
    table = yaml.safe_load(path.read_text())
    prices = {}
    for model, listed in table["models"].items():
        large = dict(listed.get("large_request") or {})
        above = large.pop("above_context_tokens", None)
        base = {kind: rate for kind, rate in listed.items() if kind not in NOT_RATES}
        prices[model] = Price(Rates(**base), above, Rates(**large) if large else None)
    return prices


def prices_as_of(path: Path) -> str:
    """The day the rates of the price table last changed, NAME_NOT_AVAILABLE when the table does not say."""
    return str(yaml.safe_load(path.read_text()).get("as_of", NAME_NOT_AVAILABLE))


def cost_of_requests(requests: Sequence[RequestUsage], price: Price) -> float:
    """What the requests of a run cost at `price`, in US dollars.

    NOT_AVAILABLE when there are no requests to price, or when a request used tokens
    of a kind its rates do not list.
    """
    if not requests:
        return NOT_AVAILABLE
    dollars = 0.0
    for request in requests:
        context = (
            request.input_tokens + request.cache_read_tokens + request.cache_write_tokens + request.long_cache_write_tokens
        )
        large = price.large_request_above_tokens is not None and context > price.large_request_above_tokens
        rates = price.large_request_rates if large else price.rates
        used = (
            (request.input_tokens, rates.input),
            (request.output_tokens, rates.output),
            (request.cache_read_tokens, rates.cache_read),
            (request.cache_write_tokens, rates.cache_write),
            (request.long_cache_write_tokens, rates.long_cache_write),
        )
        if any(tokens > 0 and rate == NOT_AVAILABLE for tokens, rate in used):
            return NOT_AVAILABLE
        dollars += sum(tokens * rate for tokens, rate in used if tokens > 0) / TOKENS_PER_PRICE_UNIT
    return dollars
