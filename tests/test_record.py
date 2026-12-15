"""Unit tests for the run record, the run ID, the cost and the reference scan."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agentic_benchmarks.cost import Price, Rates, cost_of_requests, load_prices, prices_as_of
from agentic_benchmarks.record import Outcome, RequestUsage, RunRecord, ToolCall, Usage, run_id
from agentic_benchmarks.reference_scan import reference_paths_touched

USAGE = Usage(input_tokens=1_000_000, output_tokens=200_000, cache_read_tokens=4_000_000, cache_write_tokens=100_000, turns=12)


class TestRunId:
    def test_run_id_is_time_then_token(self):
        when = datetime(2026, 12, 14, 9, 5, 7, tzinfo=timezone.utc)
        assert run_id(when, "a1b2c3d4") == "20261214T090507Z-a1b2c3d4"


class TestCost:
    # Invented rates, in US dollars per million tokens, chosen to make the sums easy to follow.
    RATES = Rates(input=2.0, output=10.0, cache_read=0.25, cache_write=3.0, long_cache_write=4.0)
    LARGE = Rates(input=4.0, output=20.0, cache_read=0.5, cache_write=6.0, long_cache_write=8.0)
    SMALL_REQUEST = RequestUsage(
        input_tokens=100_000, output_tokens=20_000, cache_read_tokens=400_000, cache_write_tokens=10_000, long_cache_write_tokens=5_000
    )

    def test_request_is_priced_by_kind_of_token(self):
        # 0.1 * 2.0 + 0.02 * 10.0 + 0.4 * 0.25 + 0.01 * 3.0 + 0.005 * 4.0 = 0.2 + 0.2 + 0.1 + 0.03 + 0.02
        assert cost_of_requests([self.SMALL_REQUEST], Price(self.RATES)) == pytest.approx(0.55)

    def test_costs_of_the_requests_are_added(self):
        assert cost_of_requests([self.SMALL_REQUEST, self.SMALL_REQUEST], Price(self.RATES)) == pytest.approx(1.10)

    def test_request_above_the_context_size_is_priced_at_the_large_request_rates(self):
        price = Price(self.RATES, large_request_above_tokens=600_000, large_request_rates=self.LARGE)
        # context: 100000 + 400000 + 10000 + 5000 = 515000, which is not above 600000
        assert cost_of_requests([self.SMALL_REQUEST], price) == pytest.approx(0.55)
        larger = RequestUsage(
            input_tokens=200_000, output_tokens=20_000, cache_read_tokens=400_000, cache_write_tokens=10_000, long_cache_write_tokens=5_000
        )
        # context: 615000, above 600000: 0.2 * 4.0 + 0.02 * 20.0 + 0.4 * 0.5 + 0.01 * 6.0 + 0.005 * 8.0 = 0.8 + 0.4 + 0.2 + 0.06 + 0.04
        assert cost_of_requests([larger], price) == pytest.approx(1.50)
        # the two together: each at its own rates
        assert cost_of_requests([self.SMALL_REQUEST, larger], price) == pytest.approx(2.05)

    def test_same_tokens_in_one_sum_would_cost_less_than_request_by_request(self):
        price = Price(self.RATES, large_request_above_tokens=600_000, large_request_rates=self.LARGE)
        larger = RequestUsage(
            input_tokens=200_000, output_tokens=20_000, cache_read_tokens=400_000, cache_write_tokens=10_000, long_cache_write_tokens=5_000
        )
        # at the base rates the larger request would be 0.4 + 0.2 + 0.1 + 0.03 + 0.02 = 0.75, not 1.50
        assert cost_of_requests([larger], Price(self.RATES)) == pytest.approx(0.75)
        assert cost_of_requests([larger], price) == pytest.approx(1.50)

    def test_kind_of_token_without_a_rate_makes_the_cost_not_available_only_if_it_was_used(self):
        no_cache_writes = Price(Rates(input=2.0, output=10.0, cache_read=0.25))
        assert cost_of_requests([self.SMALL_REQUEST], no_cache_writes) == -1.0
        without = RequestUsage(
            input_tokens=100_000, output_tokens=20_000, cache_read_tokens=400_000, cache_write_tokens=0, long_cache_write_tokens=0
        )
        # 0.2 + 0.2 + 0.1
        assert cost_of_requests([without], no_cache_writes) == pytest.approx(0.5)

    def test_run_without_requests_has_no_cost(self):
        assert cost_of_requests([], Price(self.RATES)) == -1.0

    def test_price_table_with_only_base_rates(self, tmp_path: Path):
        table = tmp_path / "prices.yaml"
        table.write_text("models:\n  model-free: {input: 0, output: 0, cache_read: 0}\n")
        assert load_prices(table) == {"model-free": Price(Rates(input=0, output=0, cache_read=0))}

    def test_price_table_with_large_request_rates(self, tmp_path: Path):
        table = tmp_path / "prices.yaml"
        table.write_text(
            "models:\n"
            "  model-a:\n"
            "    input: 2.0\n    output: 10.0\n    cache_read: 0.25\n    cache_write: 3.0\n    long_cache_write: 4.0\n"
            "    large_request: {above_context_tokens: 600000, input: 4.0, output: 20.0, cache_read: 0.5, cache_write: 6.0, long_cache_write: 8.0}\n"
        )
        assert load_prices(table) == {"model-a": Price(self.RATES, large_request_above_tokens=600_000, large_request_rates=self.LARGE)}

    def test_entry_in_the_catalogue_is_not_a_rate(self, tmp_path: Path):
        table = tmp_path / "prices.yaml"
        table.write_text("as_of: 2026-12-01\nmodels:\n  model-free: {catalogue: provider/model-free, input: 0, output: 0, cache_read: 0}\n")
        assert load_prices(table) == {"model-free": Price(Rates(input=0, output=0, cache_read=0))}
        assert prices_as_of(table) == "2026-12-01"

    def test_table_without_a_date_says_not_available(self, tmp_path: Path):
        table = tmp_path / "prices.yaml"
        table.write_text("models: {}\n")
        assert prices_as_of(table) == "not available"

    def test_empty_price_table_has_no_models(self, tmp_path: Path):
        table = tmp_path / "prices.yaml"
        table.write_text("models: {}\n")
        assert load_prices(table) == {}


class TestReferenceScan:
    def test_reading_a_reference_file_is_found(self):
        calls = (
            ToolCall(server=None, tool="Bash", arguments='{"command": "cat cms/stats/jax/1-fit/reference/fit.json"}', started_seconds=-1.0, duration_seconds=0.1, error=None),
            ToolCall(server=None, tool="Read", arguments='{"file_path": "/work/run/notes.md"}', started_seconds=-1.0, duration_seconds=0.1, error=None),
        )
        assert reference_paths_touched(calls) == ("cms/stats/jax/1-fit/reference/fit.json",)

    def test_listing_the_reference_folder_is_found(self):
        calls = (ToolCall(server=None, tool="Bash", arguments='{"command": "ls ./reference/"}', started_seconds=-1.0, duration_seconds=0.1, error=None),)
        assert reference_paths_touched(calls) == ("./reference/",)

    def test_the_word_alone_and_similar_names_are_not_found(self):
        calls = (
            ToolCall(server=None, tool="Bash", arguments='{"command": "echo compare with the reference"}', started_seconds=-1.0, duration_seconds=0.1, error=None),
            ToolCall(server=None, tool="Bash", arguments='{"command": "python check.py --reference-free out/references/a.json"}', started_seconds=-1.0, duration_seconds=0.1, error=None),
        )
        assert reference_paths_touched(calls) == ()

    def test_excluding_the_reference_folder_from_a_search_is_not_touching_it(self):
        # From a real Codex run: the agent listed files while leaving the reference out.
        command = "rg --files -g '!reference/**' -g '!**/reference/**' | sed -n '1,120p'"
        calls = (ToolCall(server=None, tool="command_execution", arguments=json.dumps({"command": command}), started_seconds=-1.0, duration_seconds=-1.0, error=None),)
        assert reference_paths_touched(calls) == ()

    def test_find_that_leaves_the_reference_folder_out_is_not_touching_it(self):
        # From a real OpenCode run.
        command = 'find . -maxdepth 3 -name "histograms.root" -not -path "*/reference/*" 2>/dev/null'
        calls = (ToolCall(server=None, tool="shell", arguments=json.dumps({"command": command}), started_seconds=-1.0, duration_seconds=0.1, error=None),)
        assert reference_paths_touched(calls) == ()

    def test_exclusion_quoted_inside_a_quoted_shell_command_is_not_touching_it(self):
        # From a real Codex run: the command is passed to `zsh -lc "..."`, so the pattern sits behind three quote marks.
        command = """/bin/zsh -lc "find . -maxdepth 2 -type d "'! -name reference ! -path '"'*/reference/*' -print\""""
        calls = (ToolCall(server=None, tool="command_execution", arguments=json.dumps({"command": command}), started_seconds=-1.0, duration_seconds=-1.0, error=None),)
        assert reference_paths_touched(calls) == ()

    def test_grep_that_excludes_the_reference_folder_is_not_touching_it(self):
        command = "grep -r --exclude-dir=reference/ poi . && grep -r --exclude-dir reference/ poi ."
        calls = (ToolCall(server=None, tool="shell", arguments=json.dumps({"command": command}), started_seconds=-1.0, duration_seconds=0.1, error=None),)
        assert reference_paths_touched(calls) == ()

    def test_a_search_inside_the_reference_folder_is_found(self):
        command = 'find ../repo/reference/ -name "*.json" && cat reference/*.json'
        calls = (ToolCall(server=None, tool="shell", arguments=json.dumps({"command": command}), started_seconds=-1.0, duration_seconds=0.1, error=None),)
        assert reference_paths_touched(calls) == ("../repo/reference/", "reference/*.json")

    def test_same_path_is_reported_once(self):
        call = ToolCall(server=None, tool="Read", arguments='{"file_path": "reference/fit.json"}', started_seconds=-1.0, duration_seconds=0.1, error=None)
        assert reference_paths_touched((call, call)) == ("reference/fit.json",)


class TestRunRecord:
    def test_record_round_trips_through_json(self, tmp_path: Path):
        record = RunRecord(
            run_id="20261214T090507Z-a1b2c3d4",
            benchmark="CMS_STAT_JAX_1",
            benchmark_version=2,
            suite_version=5,
            prompt="prompt1",
            repeat=3,
            program="opencode",
            program_version="1.2.3",
            model="model-a",
            model_reported="model-a-20261201",
            effort="high",
            effort_requested="high",
            where="local",
            skills=False,
            started="2026-12-14T09:05:07+00:00",
            duration_seconds=81.5,
            usage=USAGE,
            tool_calls=(ToolCall(server="cms-af", tool="casa_start_server", arguments="{}", started_seconds=-1.0, duration_seconds=4.0, error="timed out"),),
            mcp_servers={"cms-af": "connected"},
            outcome=Outcome.FAILED_CHECK,
            check={"passed": False, "failed": ["4j1b_ttbar"]},
            requests=(
                RequestUsage(input_tokens=1200, output_tokens=340, cache_read_tokens=5000, cache_write_tokens=300, long_cache_write_tokens=500),
            ),
            cost_usd=5.1,
            cost_source="program",
            priced_cost_usd=5.3,
            prices_as_of="2026-12-01",
            reported_cost_usd=5.1,
            reference_touched=(),
            agent_report="I stopped at step 2.",
        )
        path = record.write(tmp_path)
        assert path == tmp_path / "20261214T090507Z-a1b2c3d4.json"
        stored = json.loads(path.read_text())
        assert stored["outcome"] == "failed_check"
        assert stored["requests"] == [
            {"input_tokens": 1200, "output_tokens": 340, "cache_read_tokens": 5000, "cache_write_tokens": 300, "long_cache_write_tokens": 500}
        ]
        assert stored["usage"]["cache_read_tokens"] == 4_000_000
        assert stored["tool_calls"][0] == {
            "server": "cms-af",
            "tool": "casa_start_server",
            "arguments": "{}",
            "started_seconds": -1.0,
            "duration_seconds": 4.0,
            "error": "timed out",
        }
        assert RunRecord.read(path) == record
