"""Unit tests for the Claude Code translator.

tests/data/claude_code_stream.jsonl is written by hand from the event shapes of
`claude -p --output-format stream-json`. It is not a captured run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_benchmarks.programs.base import PrintedLine, ProgramOutput, RunRequest, UnreadableOutput, untimed
from agentic_benchmarks.programs.claude_code import ClaudeCode
from agentic_benchmarks.record import RequestUsage, ToolCall, Usage

STREAM = (Path(__file__).parent / "data" / "claude_code_stream.jsonl").read_text()


class TestClaudeCodeCommand:
    def test_local_run_with_skills(self):
        request = RunRequest(prompt="Fit the model.", model="model-a", skills=True, effort=None, mcp_servers={})
        assert ClaudeCode().command(request) == [
            "claude", "-p", "Fit the model.", "--output-format", "stream-json", "--verbose",
            "--setting-sources", "",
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
            "--setting-sources", "",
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


class TestClaudeCodeEnvironment:
    def test_nothing_is_added_to_the_environment(self):
        request = RunRequest(prompt="Fit the model.", model="model-a", skills=True, effort=None, mcp_servers={})
        assert ClaudeCode().environment(request) == {}


class TestClaudeCodeEffortUsed:
    INIT = '{"type":"system","subtype":"init","model":"model-a","session_id":"abc-123","mcp_servers":[]}'

    def transcript(self, tmp_path: Path, *entries: str) -> Path:
        projects = tmp_path / "projects"
        (projects / "-some-run-folder").mkdir(parents=True)
        (projects / "-some-run-folder" / "abc-123.jsonl").write_text("\n".join(entries) + "\n")
        return projects

    def test_it_is_the_effort_of_the_assistant_turns_in_the_transcript(self, tmp_path):
        projects = self.transcript(
            tmp_path,
            '{"type":"user","message":{}}',
            '{"type":"assistant","effort":"medium","perTurnEffort":"medium"}',
            '{"type":"assistant","effort":"medium"}',
        )
        assert ClaudeCode(projects=projects).effort_used(untimed(self.INIT)) == "medium"

    def test_model_used_is_the_one_named_at_the_start_of_the_output(self):
        assert ClaudeCode().model_used(untimed(STREAM)) == "model-a"
        assert ClaudeCode().model_used(untimed("Error: not logged in")) == "not available"

    def test_requests_are_the_assistant_messages_of_the_transcript_with_their_final_counts(self, tmp_path):
        first = '"usage":{"input_tokens":2,"output_tokens":8,"cache_read_input_tokens":900,"cache_creation_input_tokens":60,"cache_creation":{"ephemeral_5m_input_tokens":10,"ephemeral_1h_input_tokens":50}}'
        final = '"usage":{"input_tokens":2,"output_tokens":120,"cache_read_input_tokens":900,"cache_creation_input_tokens":60,"cache_creation":{"ephemeral_5m_input_tokens":10,"ephemeral_1h_input_tokens":50}}'
        other = '"usage":{"input_tokens":3,"output_tokens":40,"cache_read_input_tokens":960,"cache_creation_input_tokens":0}'
        projects = self.transcript(
            tmp_path,
            '{"type":"assistant","effort":"medium","message":{"id":"msg_1",' + first + "}}",
            '{"type":"assistant","effort":"medium","message":{"id":"msg_1",' + final + "}}",
            '{"type":"user","message":{}}',
            '{"type":"assistant","effort":"medium","message":{"id":"msg_2",' + other + "}}",
        )
        assert ClaudeCode(projects=projects).requests_used(untimed(self.INIT)) == (
            RequestUsage(input_tokens=2, output_tokens=120, cache_read_tokens=900, cache_write_tokens=10, long_cache_write_tokens=50),
            RequestUsage(input_tokens=3, output_tokens=40, cache_read_tokens=960, cache_write_tokens=0, long_cache_write_tokens=0),
        )

    def test_no_transcript_gives_no_requests(self, tmp_path):
        assert ClaudeCode(projects=tmp_path / "projects").requests_used(untimed(self.INIT)) == ()

    def test_no_transcript_gives_not_available(self, tmp_path):
        assert ClaudeCode(projects=tmp_path / "projects").effort_used(untimed(self.INIT)) == "not available"

    def test_output_without_a_session_gives_not_available(self, tmp_path):
        projects = self.transcript(tmp_path, '{"type":"assistant","effort":"medium"}')
        assert ClaudeCode(projects=projects).effort_used(untimed("Error: not logged in")) == "not available"


class TestClaudeCodeReadOutput:
    def test_complete_stream(self):
        assert ClaudeCode().read_output(untimed(STREAM)) == ProgramOutput(
            finished=True,
            final_message="The session did not start.",
            usage=Usage(input_tokens=1200, output_tokens=340, cache_read_tokens=5000, cache_write_tokens=800, turns=3),
            tool_calls=(
                ToolCall(server=None, tool="Bash", arguments='{"command": "ls"}', started_seconds=-1.0, duration_seconds=-1.0, error=None),
                ToolCall(
                    server="cms-af",
                    tool="casa_start_server",
                    arguments='{"image": "test"}',
                    started_seconds=-1.0, duration_seconds=-1.0,
                    error="spawn timed out",
                ),
            ),
            reported_cost_usd=0.0125,
            mcp_servers={"cms-af": "connected", "other": "needs-auth"},
        )

    def test_stream_cut_off_before_the_result_keeps_what_was_seen(self):
        cut_off = "\n".join(STREAM.splitlines()[:3])
        output = ClaudeCode().read_output(untimed(cut_off))
        assert output.finished is False
        assert output.final_message == "I will list the folder."
        assert output.usage == Usage(0, 0, 0, 0, 0)
        assert [call.tool for call in output.tool_calls] == ["Bash"]
        assert output.reported_cost_usd == -1.0

    def test_arrival_times_give_start_and_duration_of_each_call(self):
        # the seven lines of the stream arrive 2 seconds apart, the first at 1 second
        lines = tuple(PrintedLine(text, 1.0 + 2.0 * i) for i, text in enumerate(STREAM.splitlines()))
        bash, start_server = ClaudeCode().read_output(lines).tool_calls
        # asked for on line 2 (3 s), answered on line 3 (5 s)
        assert (bash.started_seconds, bash.duration_seconds) == (3.0, 2.0)
        # asked for on line 4 (7 s), answered on line 5 (9 s)
        assert (start_server.started_seconds, start_server.duration_seconds) == (7.0, 2.0)

    def test_call_without_an_answer_has_no_duration(self):
        lines = tuple(PrintedLine(text, 1.0 + 2.0 * i) for i, text in enumerate(STREAM.splitlines()[:2]))
        (bash,) = ClaudeCode().read_output(lines).tool_calls
        assert (bash.started_seconds, bash.duration_seconds) == (3.0, -1.0)

    def test_output_that_is_not_a_stream_is_rejected(self):
        with pytest.raises(UnreadableOutput, match="no stream-json events"):
            ClaudeCode().read_output(untimed("Error: not logged in\n"))
