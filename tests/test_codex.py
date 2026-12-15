"""Unit tests for the Codex translator.

tests/data/codex_exec.jsonl is the captured output of one `codex exec --json` run with
codex-cli 0.177.4, with the user name replaced. The prompt asked for a folder listing and
for reading a file that does not exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agentic_benchmarks.programs.base import PrintedLine, RunRequest, UnreadableOutput, untimed
from agentic_benchmarks.programs.codex import Codex
from agentic_benchmarks.record import RequestUsage, ToolCall, Usage

CAPTURED = (Path(__file__).parent / "data" / "codex_exec.jsonl").read_text()


class TestCodexCommand:
    def test_local_run(self):
        request = RunRequest(prompt="Fit the model.", model="model-a", skills=True, effort=None, mcp_servers={})
        assert Codex().command(request) == [
            "codex", "exec", "--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
            "--sandbox", "workspace-write",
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
            "codex", "exec", "--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
            "--sandbox", "workspace-write",
            "--config", "sandbox_workspace_write.network_access=true",
            "--config", "model_reasoning_effort=high",
            "--model", "model-a", "Fit the model.",
        ]  # fmt: skip


class TestCodexEffortUsed:
    STARTED = '{"type":"thread.started","thread_id":"01a2-thread"}'

    def test_it_is_the_effort_of_the_turns_in_the_session_file(self, tmp_path):
        day = tmp_path / "sessions" / "2026" / "12" / "14"
        day.mkdir(parents=True)
        (day / "rollout-2026-12-14T20-26-07-01a2-thread.jsonl").write_text(
            '{"type":"session_meta","payload":{}}\n{"type":"turn_context","payload":{"model":"model-a","effort":"medium"}}\n'
        )
        assert Codex(sessions=tmp_path / "sessions").effort_used(untimed(self.STARTED)) == "medium"
        assert Codex(sessions=tmp_path / "sessions").model_used(untimed(self.STARTED)) == "model-a"

    def test_requests_are_the_token_counts_of_the_session_file_with_cached_input_kept_apart(self, tmp_path):
        day = tmp_path / "sessions" / "2026" / "12" / "14"
        day.mkdir(parents=True)
        (day / "rollout-2026-12-14T20-26-07-01a2-thread.jsonl").write_text(
            '{"type":"event_msg","payload":{"type":"token_count","info":{"last_token_usage":{"input_tokens":1000,"cached_input_tokens":800,"cache_write_input_tokens":0,"output_tokens":50}}}}\n'
            '{"type":"event_msg","payload":{"type":"token_count","info":null}}\n'
            '{"type":"event_msg","payload":{"type":"token_count","info":{"last_token_usage":{"input_tokens":1500,"cached_input_tokens":1000,"cache_write_input_tokens":20,"output_tokens":70}}}}\n'
        )
        assert Codex(sessions=tmp_path / "sessions").requests_used(untimed(self.STARTED)) == (
            RequestUsage(input_tokens=200, output_tokens=50, cache_read_tokens=800, cache_write_tokens=0, long_cache_write_tokens=0),
            RequestUsage(input_tokens=500, output_tokens=70, cache_read_tokens=1000, cache_write_tokens=20, long_cache_write_tokens=0),
        )

    def test_no_session_file_gives_no_requests(self, tmp_path):
        assert Codex(sessions=tmp_path / "sessions").requests_used(untimed(self.STARTED)) == ()

    def models(self, tmp_path: Path, printed: str) -> tuple[str, ...]:
        """A command that prints `printed`, in place of `codex debug models`."""
        script = tmp_path / "models.py"
        script.write_text(f"print({printed!r})\n")
        return (sys.executable, str(script))

    def session_without_effort(self, tmp_path: Path) -> Path:
        day = tmp_path / "sessions" / "2026" / "12" / "14"
        day.mkdir(parents=True)
        (day / "rollout-2026-12-14T20-26-07-01a2-thread.jsonl").write_text('{"type":"turn_context","payload":{"model":"model-a"}}\n')
        return tmp_path / "sessions"

    def test_session_that_set_no_effort_used_the_default_of_its_model(self, tmp_path):
        catalogue = '{"models": [{"slug": "model-b", "default_reasoning_level": "high"}, {"slug": "model-a", "default_reasoning_level": "low"}]}'
        codex = Codex(sessions=self.session_without_effort(tmp_path), models=self.models(tmp_path, catalogue))
        assert codex.effort_used(untimed(self.STARTED)) == "low"

    def test_model_that_codex_does_not_list_gives_not_available(self, tmp_path):
        codex = Codex(sessions=self.session_without_effort(tmp_path), models=self.models(tmp_path, '{"models": []}'))
        assert codex.effort_used(untimed(self.STARTED)) == "not available"

    def test_list_of_models_that_cannot_be_had_gives_not_available(self, tmp_path):
        failing = (sys.executable, "-c", "import sys; sys.exit(1)")
        assert Codex(sessions=self.session_without_effort(tmp_path), models=failing).effort_used(untimed(self.STARTED)) == "not available"

    def test_session_files_are_looked_for_where_codex_keeps_them(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CODEX_HOME", raising=False)
        assert Codex().sessions == Path.home() / ".codex" / "sessions"
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "elsewhere"))
        assert Codex().sessions == tmp_path / "elsewhere" / "sessions"

    def test_no_session_file_gives_not_available(self, tmp_path):
        assert Codex(sessions=tmp_path / "sessions").effort_used(untimed(self.STARTED)) == "not available"
        assert Codex(sessions=tmp_path / "sessions").model_used(untimed(self.STARTED)) == "not available"

    def test_output_without_a_thread_gives_not_available(self, tmp_path):
        assert Codex(sessions=tmp_path / "sessions").effort_used(untimed("Not logged in")) == "not available"


class TestCodexReadOutput:
    def test_captured_run(self):
        output = Codex().read_output(untimed(CAPTURED))
        assert output.finished is True
        assert output.final_message.startswith("Files in the folder:")
        assert output.final_message.endswith("(`No such file or directory`).")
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
