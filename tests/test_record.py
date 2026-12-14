"""Unit tests for the run record, the run ID, the cost and the reference scan."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agentic_benchmarks.cost import Price, cost_usd, load_prices
from agentic_benchmarks.record import Outcome, RunRecord, ToolCall, Usage, run_id
from agentic_benchmarks.reference_scan import reference_paths_touched

USAGE = Usage(input_tokens=1_000_000, output_tokens=200_000, cache_read_tokens=4_000_000, cache_write_tokens=100_000, turns=12)


class TestRunId:
    def test_run_id_is_time_then_token(self):
        when = datetime(2026, 12, 14, 9, 5, 7, tzinfo=timezone.utc)
        assert run_id(when, "a1b2c3d4") == "20261214T090507Z-a1b2c3d4"


class TestCost:
    # Invented prices, in US dollars per million tokens, chosen to make the sums easy to follow.
    PRICE = Price(input=2.0, output=10.0, cache_read=0.25, cache_write=3.0)

    def test_cost_adds_the_four_token_kinds(self):
        # 1.0 * 2.0 + 0.2 * 10.0 + 4.0 * 0.25 + 0.1 * 3.0 = 2.0 + 2.0 + 1.0 + 0.3
        assert cost_usd(USAGE, self.PRICE) == pytest.approx(5.3)

    def test_no_tokens_cost_nothing(self):
        assert cost_usd(Usage(0, 0, 0, 0, 0), self.PRICE) == 0.0

    def test_kind_of_token_without_a_price_makes_the_cost_not_available_only_if_it_was_used(self):
        no_cache_write = Price(input=2.0, output=10.0, cache_read=0.25)
        assert cost_usd(USAGE, no_cache_write) == -1.0
        without = Usage(input_tokens=1_000_000, output_tokens=200_000, cache_read_tokens=4_000_000, cache_write_tokens=0, turns=12)
        # 1.0 * 2.0 + 0.2 * 10.0 + 4.0 * 0.25 = 5.0
        assert cost_usd(without, no_cache_write) == pytest.approx(5.0)

    def test_price_table_may_leave_a_kind_of_token_out(self, tmp_path: Path):
        table = tmp_path / "prices.yaml"
        table.write_text("models:\n  model-free: {input: 0, output: 0, cache_read: 0}\n")
        assert load_prices(table) == {"model-free": Price(input=0, output=0, cache_read=0, cache_write=-1.0)}

    def test_prices_are_read_per_model(self, tmp_path: Path):
        table = tmp_path / "prices.yaml"
        table.write_text("models:\n  model-a: {input: 2.0, output: 10.0, cache_read: 0.25, cache_write: 3.0}\n")
        assert load_prices(table) == {"model-a": self.PRICE}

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
            cost_usd=5.3,
            reported_cost_usd=5.1,
            reference_touched=(),
            agent_report="I stopped at step 2.",
        )
        path = record.write(tmp_path)
        assert path == tmp_path / "20261214T090507Z-a1b2c3d4.json"
        stored = json.loads(path.read_text())
        assert stored["outcome"] == "failed_check"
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
