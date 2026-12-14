"""Unit tests for the Claude Code translator.

tests/data/claude_code_stream.jsonl is written by hand from the event shapes of
`claude -p --output-format stream-json`. It is not a captured run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_benchmarks.programs.base import ProgramOutput, RunRequest, UnreadableOutput
from agentic_benchmarks.programs.claude_code import ClaudeCode
from agentic_benchmarks.record import ToolCall, Usage

STREAM = (Path(__file__).parent / "data" / "claude_code_stream.jsonl").read_text()


class TestClaudeCodeCommand:
    def test_local_run_with_skills(self):
        request = RunRequest(prompt="Fit the model.", model="model-a", skills=True, effort=None, mcp_servers={})
        assert ClaudeCode().command(request) == [
            "claude", "-p", "Fit the model.", "--output-format", "stream-json", "--verbose",
            "--model", "model-a",
            "--mcp-config", '{"mcpServers": {}}', "--strict-mcp-config",
            "--allowedTools", "Bash", "Read", "Edit", "Write", "Glob", "Grep", "Skill",
        ]  # fmt: skip

    def test_facility_run_without_skills(self):
        request = RunRequest(
            prompt="Start a session.", model="model-b", skills=False, effort=None, mcp_servers={"cms-af": "https://gateway.example.org/mcp/"}
        )
        assert ClaudeCode().command(request) == [
            "claude", "-p", "Start a session.", "--output-format", "stream-json", "--verbose",
            "--model", "model-b",
            "--mcp-config", '{"mcpServers": {"cms-af": {"type": "http", "url": "https://gateway.example.org/mcp/"}}}',
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--allowedTools", "Bash", "Read", "Edit", "Write", "Glob", "Grep", "mcp__cms-af",
        ]  # fmt: skip


    def test_effort_is_passed_on(self):
        request = RunRequest(prompt="Fit the model.", model="model-a", skills=True, effort="high", mcp_servers={})
        command = ClaudeCode().command(request)
        assert command[command.index("--model") : command.index("--mcp-config")] == ["--model", "model-a", "--effort", "high"]


class TestClaudeCodeReadOutput:
    def test_complete_stream(self):
        assert ClaudeCode().read_output(STREAM) == ProgramOutput(
            finished=True,
            final_message="The session did not start.",
            model="model-a",
            usage=Usage(input_tokens=1200, output_tokens=340, cache_read_tokens=5000, cache_write_tokens=800, turns=3),
            tool_calls=(
                ToolCall(server=None, tool="Bash", arguments='{"command": "ls"}', duration_seconds=None, error=None),
                ToolCall(
                    server="cms-af",
                    tool="casa_start_server",
                    arguments='{"image": "test"}',
                    duration_seconds=None,
                    error="spawn timed out",
                ),
            ),
            reported_cost_usd=0.0125,
            mcp_servers={"cms-af": "connected", "other": "needs-auth"},
        )

    def test_stream_cut_off_before_the_result_keeps_what_was_seen(self):
        cut_off = "\n".join(STREAM.splitlines()[:3])
        output = ClaudeCode().read_output(cut_off)
        assert output.finished is False
        assert output.final_message == "I will list the folder."
        assert output.usage == Usage(0, 0, 0, 0, 0)
        assert [call.tool for call in output.tool_calls] == ["Bash"]
        assert output.reported_cost_usd is None

    def test_output_that_is_not_a_stream_is_rejected(self):
        with pytest.raises(UnreadableOutput, match="no stream-json events"):
            ClaudeCode().read_output("Error: not logged in\n")
