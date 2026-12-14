"""Unit tests for the Codex translator.

tests/data/codex_exec.jsonl is the captured output of one `codex exec --json` run with
codex-cli 0.177.4, with the user name replaced. The prompt asked for a folder listing and
for reading a file that does not exist.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_benchmarks.programs.base import RunRequest, UnreadableOutput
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
        output = Codex().read_output(CAPTURED)
        assert output.finished is True
        assert output.final_message.startswith("Files in the folder:")
        assert output.final_message.endswith("(`No such file or directory`).")
        assert output.model is None
        assert output.reported_cost_usd is None
        assert output.mcp_servers == {}
        # 34942 input tokens of which 22784 were read from the cache
        assert output.usage == Usage(input_tokens=12158, output_tokens=292, cache_read_tokens=22784, cache_write_tokens=0, turns=1)
        assert output.tool_calls == (
            ToolCall(server=None, tool="command_execution", arguments='{"command": "/bin/zsh -lc \'ls -la\'"}', duration_seconds=None, error=None),
            ToolCall(
                server=None,
                tool="command_execution",
                arguments='{"command": "/bin/zsh -lc \'cat missing.txt\'"}',
                duration_seconds=None,
                error="exit code 1: cat: missing.txt: No such file or directory\n",
            ),
        )

    def test_run_cut_off_before_the_turn_ends(self):
        cut_off = "\n".join(CAPTURED.splitlines()[:5])
        output = Codex().read_output(cut_off)
        assert output.finished is False
        assert output.usage == Usage(0, 0, 0, 0, 0)
        assert [call.error for call in output.tool_calls] == [None]

    def test_output_that_is_not_events_is_rejected(self):
        with pytest.raises(UnreadableOutput, match="no JSON events"):
            Codex().read_output("Not logged in\n")
