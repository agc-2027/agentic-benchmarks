"""Unit tests for the OpenCode translator.

tests/data/opencode_run.jsonl is the captured output of one `opencode run --format json`
run with OpenCode v2.3.2 and a free model, with the user name and folder replaced.
The prompt asked for a folder listing and for reading a file that does not exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agentic_benchmarks.programs.base import PrintedLine, RunRequest, UnreadableOutput, untimed
from agentic_benchmarks.programs.opencode import OpenCode
from agentic_benchmarks.record import RequestUsage, Usage

CAPTURED = (Path(__file__).parent / "data" / "opencode_run.jsonl").read_text()


class TestOpenCodeCommand:
    def test_local_run(self):
        request = RunRequest(prompt="Fit the model.", model="provider/model-a", skills=True, effort=None, mcp_servers={})
        assert OpenCode().command(request) == [
            "opencode", "run", "--format", "json", "--auto", "--archived",
            "--model", "provider/model-a", "Fit the model.",
        ]  # fmt: skip

    def test_instructions_and_skills_of_claude_code_are_switched_off(self):
        request = RunRequest(prompt="Fit the model.", model="provider/model-a", skills=True, effort=None, mcp_servers={})
        assert OpenCode().environment(request) == {"OPENCODE_DISABLE_CLAUDE_CODE": "1"}

    def test_run_with_mcp_servers_is_not_supported(self):
        request = RunRequest(prompt="x", model="provider/model-a", skills=True, effort=None, mcp_servers={"cms-af": "https://gateway.example.org/mcp/"})
        with pytest.raises(NotImplementedError, match="MCP servers"):
            OpenCode().command(request)


    def test_effort_is_the_variant_of_the_model(self):
        request = RunRequest(prompt="Fit the model.", model="provider/model-a", skills=True, effort="high", mcp_servers={})
        assert OpenCode().command(request) == [
            "opencode", "run", "--format", "json", "--auto", "--archived",
            "--model", "provider/model-a#high", "Fit the model.",
        ]  # fmt: skip


class TestOpenCodeEffortUsed:
    def exporter(self, tmp_path: Path, printed: str) -> tuple[str, ...]:
        """A command that prints `printed` for the session it is asked about, in place of `opencode session export`."""
        script = tmp_path / "export.py"
        script.write_text(f"import sys\nassert sys.argv[1] == 'ses_d8a72429bffeusyh549KNfE4ui'\nprint({printed!r})\n")
        return (sys.executable, str(script))

    def test_it_is_the_variant_of_the_model_in_the_exported_session(self, tmp_path):
        export = self.exporter(tmp_path, '{"info": {"model": {"id": "model-a", "providerID": "provider", "variant": "high"}}, "messages": []}')
        assert OpenCode(export=export).effort_used(untimed(CAPTURED)) == "high"
        assert OpenCode(export=export).model_used(untimed(CAPTURED)) == "provider/model-a"

    def test_export_that_fails_gives_not_available(self, tmp_path):
        failing = OpenCode(export=(sys.executable, "-c", "import sys; sys.exit(1)"))
        assert failing.effort_used(untimed(CAPTURED)) == "not available"
        assert failing.model_used(untimed(CAPTURED)) == "not available"

    def test_output_without_a_session_gives_not_available(self, tmp_path):
        export = self.exporter(tmp_path, '{"info": {"model": {"variant": "high"}}}')
        assert OpenCode(export=export).effort_used(untimed("Error: no provider")) == "not available"


class TestOpenCodeRequestsUsed:
    def test_each_finished_step_of_the_output_is_a_request(self):
        assert OpenCode().requests_used(untimed(CAPTURED)) == (
            RequestUsage(input_tokens=11077, output_tokens=69, cache_read_tokens=1792, cache_write_tokens=0, long_cache_write_tokens=0),
            RequestUsage(input_tokens=199, output_tokens=182, cache_read_tokens=12928, cache_write_tokens=0, long_cache_write_tokens=0),
        )

    def test_output_without_steps_gives_no_requests(self):
        assert OpenCode().requests_used(untimed("Error: no provider")) == ()


class TestOpenCodeReadOutput:
    def test_captured_run(self):
        output = OpenCode().read_output(untimed(CAPTURED))
        assert output.finished is True
        assert output.final_message.startswith("Here's what happened.")
        assert output.final_message.endswith("look for it by name elsewhere?")
        assert output.reported_cost_usd == 0.0
        assert output.mcp_servers == {}
        # two steps: 11077 + 199 input, 69 + 182 output, 1792 + 12928 read from the cache
        assert output.usage == Usage(input_tokens=11276, output_tokens=251, cache_read_tokens=14720, cache_write_tokens=0, turns=2)

        failed, listed = output.tool_calls
        assert (failed.server, failed.tool, failed.arguments) == (None, "shell", '{"command": "cat missing.txt"}')
        assert failed.error == "exit code 1: cat: missing.txt: No such file or directory\n"
        assert failed.duration_seconds == pytest.approx(0.091)
        assert failed.started_seconds == -1.0
        assert (listed.tool, listed.arguments, listed.error) == ("shell", '{"command": "ls -la"}', None)

    def test_arrival_time_and_reported_duration_give_the_start_of_a_call(self):
        # the seven lines arrive 2 seconds apart, the first at 1 second; a call is printed when it ends
        lines = tuple(PrintedLine(text, 1.0 + 2.0 * i) for i, text in enumerate(CAPTURED.splitlines()))
        failed, listed = OpenCode().read_output(lines).tool_calls
        # printed on line 2 (3 s) after running for 0.091 s
        assert failed.started_seconds == pytest.approx(2.909)
        # printed on line 3 (5 s) after running for 0.098 s
        assert listed.started_seconds == pytest.approx(4.902)

    def test_run_cut_off_after_the_first_step(self):
        cut_off = "\n".join(CAPTURED.splitlines()[:4])
        output = OpenCode().read_output(untimed(cut_off))
        assert output.finished is False
        assert output.final_message == ""
        assert output.reported_cost_usd == 0.0
        assert output.usage == Usage(input_tokens=11077, output_tokens=69, cache_read_tokens=1792, cache_write_tokens=0, turns=1)
        assert len(output.tool_calls) == 2

    def test_output_that_is_not_events_is_rejected(self):
        with pytest.raises(UnreadableOutput, match="no JSON events"):
            OpenCode().read_output(untimed("Error: no provider\n"))
