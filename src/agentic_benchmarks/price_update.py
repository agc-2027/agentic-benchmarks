"""Bring the price table up to date with a public model catalogue.

A model in prices.yaml that names its entry in the catalogue, as `catalogue: <provider>/<model>`,
gets its rates from there: input, output, cache_read, cache_write, and the same four for
requests above a context size. Everything else in the table is left as it is: a model
without `catalogue`, and a rate the catalogue does not have, such as long_cache_write.

The date `as_of` moves only when a rate changes, so it says how old the rates are.
"""

from __future__ import annotations

import copy
import json
import urllib.error
import urllib.request
from pathlib import Path

import yaml

CATALOGUE = "https://models.dev/api.json"
CLIENT = "agentic-benchmarks"
KINDS = ("input", "output", "cache_read", "cache_write")
NOT_LISTED = "not listed"
HEADER = """\
# Token prices, in US dollars per million tokens, used to price each request of a run.
# A model is listed under the name the agent program reports for it.
# A model with no entry has no cost from this table; the tokens of its runs are still recorded.
#
# `as_of` is the day the rates last changed. `pixi run bench prices` brings the rates up to
# date with the model catalogue at https://models.dev/api.json, for every model that names
# its entry there with `catalogue: <provider>/<model>`.
#
# The catalogue has no rate for a cache write that is kept for a long time. A
# long_cache_write rate is set by hand and is not touched by the update: check it when the
# input rate of its model changes. For claude-haiku-5-5 it is twice the input rate, at each
# context size; with it, pricing the requests of real Claude Code runs gives the cost
# Claude Code reports for them.
#
# A kind of token may be left out. A run that used tokens of that kind then has no cost from this table.
#
#   models:
#     <model>:
#       catalogue: <provider>/<model>
#       input: ...
#       output: ...
#       cache_read: ...
#       cache_write: ...           a cache write kept for a short time
#       long_cache_write: ...      a cache write kept for a long time
#       large_request:             the rates of a request above a context size
#         above_context_tokens: ...
#         input: ...
"""


class CatalogueError(Exception):
    """The model catalogue could not be read."""


def updated_table(table: dict, catalogue: dict, today: str) -> tuple[dict, list[str], list[str]]:
    """The price table with the rates of `catalogue`, what changed, and the models the catalogue does not have.

    `table` is not changed. The date of the new table is `today` if a rate changed.
    """
    new = copy.deepcopy(table)
    changes: list[str] = []
    not_found: list[str] = []
    for model, listed in new["models"].items():
        if "catalogue" not in listed:
            continue
        provider, _, name = listed["catalogue"].partition("/")
        entry = catalogue.get(provider, {}).get("models", {}).get(name)
        if entry is None:
            not_found.append(model)
            continue
        for kind, rate in _catalogue_rates(entry).items():
            if kind == "large_request":
                ours = listed.setdefault("large_request", {})
                for large_kind, large_rate in rate.items():
                    changes += _take(ours, large_kind, large_rate, f"{model}: large_request.{large_kind}")
            else:
                changes += _take(listed, kind, rate, f"{model}: {kind}")
    if changes:
        new["as_of"] = today
    return new, changes, not_found


def update_price_file(path: Path, catalogue_address: str, today: str) -> tuple[list[str], list[str]]:
    """Update the price table in `path` from the catalogue at `catalogue_address`. Returns what `updated_table` reports."""
    # The catalogue's server refuses a request that does not name its client.
    request = urllib.request.Request(catalogue_address, headers={"User-Agent": CLIENT})
    try:
        with urllib.request.urlopen(request) as response:
            catalogue = json.load(response)
    except (urllib.error.URLError, json.JSONDecodeError) as error:
        raise CatalogueError(f"could not read the catalogue at {catalogue_address}: {error}") from error
    table, changes, not_found = updated_table(yaml.safe_load(path.read_text()), catalogue, today)
    path.write_text(HEADER + yaml.safe_dump(table, sort_keys=False))
    return changes, not_found


def _catalogue_rates(entry: dict) -> dict:
    """The rates of one model in the catalogue, in the shape of the price table."""
    cost = entry.get("cost", {})
    rates: dict = {kind: cost[kind] for kind in KINDS if kind in cost}
    context_tiers = [tier for tier in cost.get("tiers", []) if tier.get("tier", {}).get("type") == "context"]
    if context_tiers:
        first = context_tiers[0]
        rates["large_request"] = {
            "above_context_tokens": first["tier"]["size"],
            **{kind: first[kind] for kind in KINDS if kind in first},
        }
    return rates


def _take(ours: dict, kind: str, rate: float, name: str) -> list[str]:
    """Set `ours[kind]` to `rate`, and say so if that is a change."""
    before = ours.get(kind, NOT_LISTED)
    if before == rate:
        return []
    ours[kind] = rate
    return [f"{name} {before} -> {rate}"]
