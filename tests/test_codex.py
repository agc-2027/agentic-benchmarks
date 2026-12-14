"""Unit tests for the Codex translator.

tests/data/codex_exec.jsonl is the captured output of one `codex exec --json` run with
codex-cli 0.177.4, with the user name replaced. The prompt asked for a folder listing and
for reading a file that does not exist.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_benchmarks.programs.base import PrintedLine, RunRequest, UnreadableOutput, untimed
from agentic_benchmarks.programs.codex import Codex
from agentic_benchmarks.record import ToolCall, Usage

CAPTURED = (Path(__file__).parent / "data" / "codex_exec.jsonl").read_text()


class TestCodexCommand:
    def test_local_run(self):
        request = RunRequest(prompt="Fit the model.", model="model-a", skills=True, effort=None, mcp_servers={})
        assert Codex().command(request) == [
            "codex", "exec", "--json", "--skip-git-repo-check", "--sandbox", "workspace-write",
            "--config", "sandbox_workspace_write.network_access=true",
            "--model", "model-a", "Fit the model.",
        ]  # fmt: skip

    def test_run_with_mcp_servers_is_not_supported(self):
        request = RunRequest(prompt="x", model="model-a", skills=True, effort=None, mcp_servers={"cms-af": "https://gateway.example.org/mcp/"})
        with pytest.raises(NotImplementedError, match="MCP servers"):
            Codex().command(request)


    def test_effort_is_passed_on(self):
        request = RunRequest(prompt="Fit the model.", model="model-a", skills=True, effort="high", mcp_servers={})
        assert Codex().command(request) == [
            "codex", "exec", "--json", "--skip-git-repo-check", "--sandbox", "workspace-write",
            "--config", "sandbox_workspace_write.network_access=true",
            "--config", "model_reasoning_effort=high",
            "--model", "model-a", "Fit the model.",
        ]  # fmt: skip


class TestCodexReadOutput:
    def test_captured_run(self):
        output = Codex().read_output(untimed(CAPTURED))
        assert output.finished is True
        assert output.final_message.startswith("Files in the folder:")
        assert output.final_message.endswith("(`No such file or directory`).")
        assert output.model is None
        assert output.reported_cost_usd == -1.0
        assert output.mcp_servers == {}
        # 34942 input tokens of which 22784 were read from the cache
        assert output.usage == Usage(input_tokens=12158, output_tokens=292, cache_read_tokens=22784, cache_write_tokens=0, turns=1)
        assert output.tool_calls == (
            ToolCall(server=None, tool="command_execution", arguments='{"command": "/bin/zsh -lc \'ls -la\'"}', started_seconds=-1.0, duration_seconds=-1.0, error=None),
            ToolCall(
                server=None,
                tool="command_execution",
                arguments='{"command": "/bin/zsh -lc \'cat missing.txt\'"}',
                started_seconds=-1.0, duration_seconds=-1.0,
                error="exit code 1: cat: missing.txt: No such file or directory\n",
            ),
        )

    def test_run_cut_off_before_the_turn_ends(self):
        cut_off = "\n".join(CAPTURED.splitlines()[:5])
        output = Codex().read_output(untimed(cut_off))
        assert output.finished is False
        assert output.usage == Usage(0, 0, 0, 0, 0)
        assert [call.error for call in output.tool_calls] == [None]

    def test_arrival_times_give_start_and_duration_of_each_call(self):
        # the nine lines arrive 2 seconds apart, the first at 1 second
        lines = tuple(PrintedLine(text, 1.0 + 2.0 * i) for i, text in enumerate(CAPTURED.splitlines()))
        listing, reading = Codex().read_output(lines).tool_calls
        # started on line 4 (7 s), completed on line 5 (9 s)
        assert (listing.started_seconds, listing.duration_seconds) == (7.0, 2.0)
        # started on line 6 (11 s), completed on line 7 (13 s)
        assert (reading.started_seconds, reading.duration_seconds) == (11.0, 2.0)

    def test_command_that_never_completed_is_kept_without_a_duration(self):
        lines = tuple(PrintedLine(text, 1.0 + 2.0 * i) for i, text in enumerate(CAPTURED.splitlines()[:4]))
        (listing,) = Codex().read_output(lines).tool_calls
        assert (listing.tool, listing.started_seconds, listing.duration_seconds, listing.error) == ("command_execution", 7.0, -1.0, None)

    def test_output_that_is_not_events_is_rejected(self):
        with pytest.raises(UnreadableOutput, match="no JSON events"):
            Codex().read_output(untimed("Not logged in\n"))
