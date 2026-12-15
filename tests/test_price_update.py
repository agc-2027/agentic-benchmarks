"""Unit and integration tests for updating the price table from the model catalogue."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from agentic_benchmarks.cli import main
from agentic_benchmarks.cost import Price, Rates, load_prices, prices_as_of
from agentic_benchmarks.price_update import update_price_file, updated_table

# Invented rates, in US dollars per million tokens.
TABLE = {
    "as_of": "2026-12-01",
    "models": {
        "model-a": {
            "catalogue": "provider/model-a",
            "input": 1.0,
            "output": 2.0,
            "cache_read": 0.1,
            "cache_write": 1.25,
            "long_cache_write": 2.0,
        },
        "other/model-b": {"catalogue": "other/model-b", "input": 0, "output": 0, "cache_read": 0},
        "set-by-hand": {"input": 5.0, "output": 6.0, "cache_read": 0.5},
    },
}


def catalogue(input_rate: float = 1.0, with_large_requests: bool = False) -> dict:
    cost = {"input": input_rate, "output": 2.0, "cache_read": 0.1, "cache_write": 1.25}
    if with_large_requests:
        cost["tiers"] = [{"input": 3.0, "output": 4.0, "cache_read": 0.2, "cache_write": 2.5, "tier": {"type": "context", "size": 200000}}]
    return {
        "provider": {"models": {"model-a": {"cost": cost}}},
        "other": {"models": {"model-b": {"cost": {"input": 0, "output": 0, "cache_read": 0}}}},
    }


class TestUpdatedTable:
    def test_same_rates_change_nothing(self):
        table, changes, not_found = updated_table(TABLE, catalogue(), "2026-12-15")
        assert (table, changes, not_found) == (TABLE, [], [])

    def test_changed_rate_is_taken_and_the_date_moves(self):
        table, changes, not_found = updated_table(TABLE, catalogue(input_rate=1.5), "2026-12-15")
        assert table["models"]["model-a"]["input"] == 1.5
        assert table["as_of"] == "2026-12-15"
        assert changes == ["model-a: input 1.0 -> 1.5"]
        assert not_found == []

    def test_rate_the_catalogue_does_not_have_is_kept(self):
        table, _, _ = updated_table(TABLE, catalogue(input_rate=1.5), "2026-12-15")
        assert table["models"]["model-a"]["long_cache_write"] == 2.0

    def test_rates_of_large_requests_are_taken_from_the_first_context_tier(self):
        table, changes, _ = updated_table(TABLE, catalogue(with_large_requests=True), "2026-12-15")
        assert table["models"]["model-a"]["large_request"] == {
            "above_context_tokens": 200000,
            "input": 3.0,
            "output": 4.0,
            "cache_read": 0.2,
            "cache_write": 2.5,
        }
        assert changes == [
            "model-a: large_request.above_context_tokens not listed -> 200000",
            "model-a: large_request.input not listed -> 3.0",
            "model-a: large_request.output not listed -> 4.0",
            "model-a: large_request.cache_read not listed -> 0.2",
            "model-a: large_request.cache_write not listed -> 2.5",
        ]

    def test_model_set_by_hand_is_left_alone(self):
        table, _, _ = updated_table(TABLE, catalogue(input_rate=1.5), "2026-12-15")
        assert table["models"]["set-by-hand"] == {"input": 5.0, "output": 6.0, "cache_read": 0.5}

    def test_model_the_catalogue_does_not_have_is_kept_and_named(self):
        without_b = {"provider": catalogue()["provider"]}
        table, changes, not_found = updated_table(TABLE, without_b, "2026-12-15")
        assert table == TABLE
        assert (changes, not_found) == ([], ["other/model-b"])

    def test_the_table_given_is_not_changed(self):
        before = json.dumps(TABLE, sort_keys=True)
        updated_table(TABLE, catalogue(input_rate=1.5, with_large_requests=True), "2026-12-15")
        assert json.dumps(TABLE, sort_keys=True) == before


class TestUpdatePriceFile:
    def files(self, tmp_path: Path, input_rate: float) -> tuple[Path, str]:
        prices = tmp_path / "prices.yaml"
        prices.write_text(yaml.safe_dump(TABLE, sort_keys=False))
        catalogue_file = tmp_path / "catalogue.json"
        catalogue_file.write_text(json.dumps(catalogue(input_rate=input_rate)))
        return prices, catalogue_file.as_uri()

    def test_file_is_rewritten_with_the_new_rate_and_can_still_be_loaded(self, tmp_path):
        prices, address = self.files(tmp_path, input_rate=1.5)
        changes, not_found = update_price_file(prices, address, "2026-12-15")
        assert (changes, not_found) == (["model-a: input 1.0 -> 1.5"], [])
        assert prices_as_of(prices) == "2026-12-15"
        assert load_prices(prices)["model-a"] == Price(Rates(input=1.5, output=2.0, cache_read=0.1, cache_write=1.25, long_cache_write=2.0))
        assert prices.read_text().startswith("# Token prices, in US dollars per million tokens")

    def test_unchanged_rates_leave_the_date_alone(self, tmp_path):
        prices, address = self.files(tmp_path, input_rate=1.0)
        assert update_price_file(prices, address, "2026-12-15") == ([], [])
        assert prices_as_of(prices) == "2026-12-01"

    def test_catalogue_that_cannot_be_read_ends_with_a_message_and_leaves_the_file(self, tmp_path):
        prices, _ = self.files(tmp_path, input_rate=1.5)
        before = prices.read_text()
        missing = (tmp_path / "no-such-catalogue.json").as_uri()
        with pytest.raises(SystemExit, match="could not read the catalogue at file://.*no-such-catalogue.json"):
            main(["--root", str(tmp_path), "prices", "--catalogue", missing, "--today", "2026-12-15"])
        assert prices.read_text() == before

    def test_command_prints_what_changed(self, tmp_path, capsys):
        prices, address = self.files(tmp_path, input_rate=1.5)
        assert main(["--root", str(tmp_path), "prices", "--catalogue", address, "--today", "2026-12-15"]) == 0
        assert capsys.readouterr().out.splitlines() == ["model-a: input 1.0 -> 1.5", "1 rate changed, prices.yaml is as of 2026-12-15"]

    def test_command_says_when_nothing_changed_and_names_models_it_could_not_find(self, tmp_path, capsys):
        prices = tmp_path / "prices.yaml"
        prices.write_text(yaml.safe_dump(TABLE, sort_keys=False))
        only_a = tmp_path / "catalogue.json"
        only_a.write_text(json.dumps({"provider": catalogue()["provider"]}))
        assert main(["--root", str(tmp_path), "prices", "--catalogue", only_a.as_uri(), "--today", "2026-12-15"]) == 0
        assert capsys.readouterr().out.splitlines() == [
            "not in the catalogue, left as it is: other/model-b",
            "no rate changed, prices.yaml is as of 2026-12-01",
        ]
