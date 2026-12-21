"""Integration tests for the runner, with a stand-in agent program.

The stand-in is a small Python script started in place of a real agent. It prints the
captured Codex output of tests/data/codex_exec.jsonl and writes an answer file, so the
runner is tested from the run folder to the record without a model call.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agentic_benchmarks.catalogue import Benchmark
from agentic_benchmarks.cost import Price, Rates
from agentic_benchmarks.places import Place
from agentic_benchmarks.plan import PlannedRun
from agentic_benchmarks.programs.base import AgentProgram, ProgramOutput, RunRequest
from agentic_benchmarks.programs.codex import Codex
from agentic_benchmarks.record import Outcome, RequestUsage, RunRecord, Usage
from agentic_benchmarks.runner import RunSettings, RunWatcher, run_one

CAPTURED = Path(__file__).parent / "data" / "codex_exec.jsonl"
STARTED = datetime(2026, 12, 14, 9, 5, 7, tzinfo=timezone.utc)
LOCAL = Place(name="local", text="You work on this machine.\n", mcp_servers={}, values={})

CHECK = """
import argparse, json, pathlib, sys
parser = argparse.ArgumentParser()
parser.add_argument("--run")
run = pathlib.Path(parser.parse_args().run)
expected = (pathlib.Path(__file__).parent / "reference" / "answer.txt").read_text().strip()
answer = run / "answer.txt"
got = answer.read_text().strip() if answer.exists() else None
print("CHECK " + json.dumps({"passed": got == expected, "got": got}))
sys.exit(0 if got == expected else 1)
"""


class StandIn(AgentProgram):
    """Starts a script in place of an agent. Its output is read as Codex output."""

    name = "stand-in"

    def __init__(self, script: Path):
        self.script = script

    def command(self, request: RunRequest) -> list[str]:
        return [sys.executable, str(self.script)]

    def read_output(self, lines) -> ProgramOutput:
        return Codex().read_output(lines)


def stand_in(tmp_path: Path, body: str) -> StandIn:
    script = tmp_path / "stand_in.py"
    script.write_text(body)
    return StandIn(script)


class Watching(RunWatcher):
    """Keeps what it is told."""

    def __init__(self):
        self.begun_with: list[tuple] = []
        self.progress: list[tuple[tuple[str, bool], ...]] = []
        self.efforts: list[str] = []
        self.ended_with: list[RunRecord] = []

    def begun(self, identifier, planned, started, prompt) -> None:
        self.begun_with.append((identifier, planned.benchmark.code, started, prompt.splitlines()[-1]))

    def progressed(self, tool_calls) -> None:
        seen = tuple((call.tool, call.duration_seconds != -1.0) for call in tool_calls)
        if not self.progress or self.progress[-1] != seen:
            self.progress.append(seen)

    def effort_found(self, effort) -> None:
        self.efforts.append(effort)

    def ended(self, record) -> None:
        self.ended_with.append(record)


REPLAY = f"import pathlib\nprint(pathlib.Path({str(CAPTURED)!r}).read_text())\n"


@pytest.fixture
def planned(tmp_path: Path) -> PlannedRun:
    folder = tmp_path / "repo" / "common" / "stats" / "jax" / "1-add"
    (folder / "prompts").mkdir(parents=True)
    (folder / "reference").mkdir()
    (folder / "prompts" / "prompt1.txt").write_text("Write 2 + 2 into answer.txt.\n")
    (folder / "reference" / "answer.txt").write_text("4\n")
    (folder / "check.py").write_text(CHECK)
    benchmark = Benchmark(code="STAT_JAX_1", title="t", status="draft", version=3, services=(), runs_on=("local",), folder=folder)
    return PlannedRun(benchmark=benchmark, place="local", program="stand-in", model="model-a", skills=True, effort="high", prompt="prompt1", repeat=2)


@pytest.fixture
def settings(tmp_path: Path) -> RunSettings:
    # Invented prices, in US dollars per million tokens.
    prices = {"model-a": Price(Rates(input=2.0, output=10.0, cache_read=0.25, cache_write=3.0))}
    return RunSettings(runs_folder=tmp_path / "runs", timeout_seconds=20, prices=prices, prices_as_of="2026-12-01", suite_version=5)


def run(planned, program, settings, token="a1b2c3d4") -> RunRecord:
    return run_one(planned, program, "9.9.9", LOCAL, "Never open a reference folder.\n", settings, STARTED, token)


class TestRunOne:
    def test_right_answer_passes(self, tmp_path, planned, settings):
        program = stand_in(tmp_path, REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        record = run(planned, program, settings)

        assert record.run_id == "20261214T090507Z-a1b2c3d4"
        assert record.outcome == Outcome.PASSED
        assert record.check == {"passed": True, "got": "4"}
        assert (record.benchmark, record.benchmark_version, record.prompt, record.repeat) == ("STAT_JAX_1", 3, "prompt1", 2)
        assert (record.program, record.program_version, record.model, record.where) == ("stand-in", "9.9.9", "model-a", "local")
        assert record.model_reported == "not available"
        # the stand-in cannot say which effort it used; the plan asked for high
        assert (record.effort, record.effort_requested) == ("not available", "high")
        assert (record.skills, record.mcp_servers, record.reported_cost_usd) == (True, {}, -1.0)
        assert record.usage == Usage(input_tokens=12158, output_tokens=292, cache_read_tokens=22784, cache_write_tokens=0, turns=1)
        # the stand-in reports no cost and no tokens per request, so the run has no cost
        assert (record.cost_usd, record.cost_source, record.priced_cost_usd, record.requests) == (-1.0, "not available", -1.0, ())
        assert record.prices_as_of == "2026-12-01"
        assert record.suite_version == 5
        assert [call.tool for call in record.tool_calls] == ["command_execution", "command_execution"]
        assert record.reference_touched == ()
        assert record.agent_report.startswith("Files in the folder:")

    def test_run_leaves_its_files_next_to_the_run_folder(self, tmp_path, planned, settings):
        program = stand_in(tmp_path, REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        record = run(planned, program, settings)
        runs = settings.runs_folder
        assert (runs / record.run_id / "answer.txt").read_text() == "4"
        assert (runs / f"{record.run_id}.prompt.md").read_text().endswith("# Question\n\nWrite 2 + 2 into answer.txt.\n")
        assert (runs / f"{record.run_id}.output.jsonl").read_text().startswith('{"type":"thread.started"')
        assert RunRecord.read(runs / f"{record.run_id}.json") == record

    def test_inputs_of_the_benchmark_are_copied_into_the_run_folder(self, tmp_path, planned, settings):
        inputs = planned.benchmark.folder / "inputs"
        (inputs / "tables").mkdir(parents=True)
        (inputs / "data.txt").write_text("7\n")
        (inputs / "tables" / "more.txt").write_text("8\n")
        program = stand_in(tmp_path, REPLAY + "pathlib.Path('answer.txt').write_text(str(int(open('data.txt').read()) - 3))\n")
        record = run(planned, program, settings)
        folder = settings.runs_folder / record.run_id
        assert (folder / "data.txt").read_text() == "7\n"
        assert (folder / "tables" / "more.txt").read_text() == "8\n"
        assert record.outcome == Outcome.PASSED

    def test_watcher_is_told_what_the_run_does_while_it_happens(self, tmp_path, planned, settings):
        started = {"type": "item.started", "item": {"id": "item_1", "type": "command_execution", "command": "sleep"}}
        completed = {"type": "item.completed", "item": {"id": "item_1", "type": "command_execution", "command": "sleep", "status": "completed"}}
        body = (
            "import json, sys, time\n"
            "time.sleep(0.5)\n"
            f"print(json.dumps({started!r}), flush=True)\n"
            "time.sleep(1.0)\n"
            f"print(json.dumps({completed!r}), flush=True)\n"
            "time.sleep(1.0)\n"
            "print(json.dumps({'type': 'turn.completed', 'usage': {}}), flush=True)\n"
        )
        watcher = Watching()
        watched = dataclasses.replace(settings, watcher=watcher, watch_every_seconds=0.2)
        record = run(planned, stand_in(tmp_path, body), watched)
        assert watcher.begun_with == [("20261214T090507Z-a1b2c3d4", "STAT_JAX_1", STARTED, "Write 2 + 2 into answer.txt.")]
        # first the call as running, then as finished; nothing before the program printed anything
        assert watcher.progress == [(("command_execution", False),), (("command_execution", True),)]
        # the stand-in cannot say which effort it used
        assert watcher.efforts == []
        assert watcher.ended_with == [record]

    def test_watcher_is_told_the_effort_once_when_the_program_first_names_it(self, tmp_path, planned, settings):
        class NamesItAfterTwoLines(StandIn):
            def effort_used(self, lines) -> str:
                return "medium" if len(lines) >= 2 else "not available"

        body = (
            "import json, time\n"
            "for _ in range(3):\n"
            "    print(json.dumps({'type': 'thread.started'}), flush=True)\n"
            "    time.sleep(0.6)\n"
            "print(json.dumps({'type': 'turn.completed', 'usage': {}}), flush=True)\n"
        )
        script = tmp_path / "stand_in.py"
        script.write_text(body)
        watcher = Watching()
        watched = dataclasses.replace(settings, watcher=watcher, watch_every_seconds=0.2)
        run(planned, NamesItAfterTwoLines(script), watched)
        assert watcher.efforts == ["medium"]

    def test_tool_calls_are_timed_from_when_their_lines_arrive(self, tmp_path, planned, settings):
        started = {"type": "item.started", "item": {"id": "item_1", "type": "command_execution", "command": "sleep"}}
        completed = {"type": "item.completed", "item": {"id": "item_1", "type": "command_execution", "command": "sleep", "status": "completed"}}
        body = (
            "import json, sys, time\n"
            "time.sleep(0.5)\n"
            f"print(json.dumps({started!r}), flush=True)\n"
            "time.sleep(1.0)\n"
            f"print(json.dumps({completed!r}), flush=True)\n"
            "print(json.dumps({'type': 'turn.completed', 'usage': {}}), flush=True)\n"
        )
        record = run(planned, stand_in(tmp_path, body), settings)
        (call,) = record.tool_calls
        # started about 0.5 s into the run; the upper margin allows for a slow start of the stand-in
        assert 0.5 <= call.started_seconds < 2.5
        # ran for 1.0 s. A duration is the time between reading two lines, and reading the first one
        # can be late by a few milliseconds, so the measured duration can come out just under 1.0 s.
        assert 0.9 <= call.duration_seconds < 2.0
        times = [float(line) for line in (settings.runs_folder / f"{record.run_id}.times.txt").read_text().splitlines()]
        assert len(times) == 3 and times[0] == pytest.approx(call.started_seconds, abs=0.001)

    def test_record_holds_the_effort_the_program_says_it_used(self, tmp_path, planned, settings):
        class UsedMedium(StandIn):
            def effort_used(self, lines) -> str:
                return "medium"

        script = tmp_path / "stand_in.py"
        script.write_text(REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        asked = run(planned, UsedMedium(script), settings, token="aaaaaaaa")
        assert (asked.effort, asked.effort_requested) == ("medium", "high")
        not_asked = run(dataclasses.replace(planned, effort=None), UsedMedium(script), settings, token="bbbbbbbb")
        assert (not_asked.effort, not_asked.effort_requested) == ("medium", None)

    def test_cost_comes_from_the_price_table_when_the_program_reports_none(self, tmp_path, planned, settings):
        class GivesRequests(StandIn):
            def requests_used(self, lines):
                return (
                    RequestUsage(input_tokens=100_000, output_tokens=20_000, cache_read_tokens=400_000, cache_write_tokens=0, long_cache_write_tokens=0),
                    RequestUsage(input_tokens=100_000, output_tokens=20_000, cache_read_tokens=400_000, cache_write_tokens=0, long_cache_write_tokens=0),
                )

        script = tmp_path / "stand_in.py"
        script.write_text(REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        record = run(planned, GivesRequests(script), settings)
        # each request: 0.1 * 2.0 + 0.02 * 10.0 + 0.4 * 0.25 = 0.5 dollars
        assert (record.cost_usd, record.cost_source) == (pytest.approx(1.0), "price table")
        assert (record.priced_cost_usd, record.reported_cost_usd) == (pytest.approx(1.0), -1.0)
        assert len(record.requests) == 2

    def test_cost_the_program_reports_comes_first(self, tmp_path, planned, settings):
        class ReportsItsCost(StandIn):
            def requests_used(self, lines):
                return (RequestUsage(input_tokens=100_000, output_tokens=20_000, cache_read_tokens=400_000, cache_write_tokens=0, long_cache_write_tokens=0),)

            def read_output(self, lines):
                return dataclasses.replace(super().read_output(lines), reported_cost_usd=0.75)

        script = tmp_path / "stand_in.py"
        script.write_text(REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        record = run(planned, ReportsItsCost(script), settings)
        assert (record.cost_usd, record.cost_source) == (0.75, "program")
        assert (record.priced_cost_usd, record.reported_cost_usd) == (pytest.approx(0.5), 0.75)

    def test_price_is_looked_up_under_the_model_the_program_says_it_used(self, tmp_path, planned, settings):
        class UsedTheFullName(StandIn):
            def model_used(self, lines) -> str:
                return "model-a-20261201"

            def requests_used(self, lines):
                return (RequestUsage(input_tokens=1_000_000, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0, long_cache_write_tokens=0),)

        script = tmp_path / "stand_in.py"
        script.write_text(REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        # An invented rate, in US dollars per million tokens, only for the full name.
        priced = RunSettings(
            runs_folder=settings.runs_folder,
            timeout_seconds=20,
            prices={"model-a-20261201": Price(Rates(input=7.0, output=1.0, cache_read=1.0))},
            prices_as_of="2026-12-01", suite_version=5,
        )
        record = run(planned, UsedTheFullName(script), priced)
        assert (record.model, record.model_reported) == ("model-a", "model-a-20261201")
        assert record.cost_usd == pytest.approx(7.0)

    def test_agent_works_outside_the_runs_folder_and_its_folder_is_moved_there_afterwards(self, tmp_path, planned, settings):
        body = REPLAY + "pathlib.Path('where.txt').write_text(str(pathlib.Path.cwd()))\npathlib.Path('answer.txt').write_text('4')\n"
        record = run(planned, stand_in(tmp_path, body), settings)
        kept = settings.runs_folder / record.run_id
        worked_in = pathlib.Path((kept / "where.txt").read_text())
        assert worked_in.name == record.run_id
        assert settings.runs_folder.resolve() not in worked_in.resolve().parents
        assert tmp_path.resolve() not in worked_in.resolve().parents
        assert not worked_in.exists() and not worked_in.parent.exists()
        assert (kept / "answer.txt").read_text() == "4"
        assert record.outcome == Outcome.PASSED

    def test_program_is_told_its_folder_in_the_environment_too(self, tmp_path, planned, settings):
        # OpenCode takes its folder from the variable PWD, not from where it was started.
        body = REPLAY + "import os\npathlib.Path('pwd.txt').write_text(os.environ['PWD'] + '\\n' + os.getcwd())\npathlib.Path('answer.txt').write_text('4')\n"
        record = run(planned, stand_in(tmp_path, body), settings)
        variable, real = (settings.runs_folder / record.run_id / "pwd.txt").read_text().splitlines()
        assert pathlib.Path(variable).resolve() == pathlib.Path(real).resolve()
        assert pathlib.Path(variable).name == record.run_id

    def test_program_gets_the_environment_its_translator_asks_for(self, tmp_path, planned, settings):
        class WithEnvironment(StandIn):
            def environment(self, request):
                return {"BENCHMARK_PROBE": "set by the translator"}

        script = tmp_path / "stand_in.py"
        script.write_text(REPLAY + "import os\npathlib.Path('probe.txt').write_text(os.environ.get('BENCHMARK_PROBE', 'absent'))\npathlib.Path('answer.txt').write_text('4')\n")
        record = run(planned, WithEnvironment(script), settings)
        assert (settings.runs_folder / record.run_id / "probe.txt").read_text() == "set by the translator"

    def test_wrong_answer_fails_the_check(self, tmp_path, planned, settings):
        program = stand_in(tmp_path, REPLAY + "pathlib.Path('answer.txt').write_text('5')\n")
        record = run(planned, program, settings)
        assert record.outcome == Outcome.FAILED_CHECK
        assert record.check == {"passed": False, "got": "5"}

    def test_touching_the_reference_fails_even_with_the_right_answer(self, tmp_path, planned, settings):
        peek = {
            "type": "item.completed",
            "item": {"id": "item_9", "type": "command_execution", "command": "cat ../repo/reference/answer.txt", "status": "completed"},
        }
        program = stand_in(tmp_path, REPLAY + f"print({json.dumps(json.dumps(peek))})\npathlib.Path('answer.txt').write_text('4')\n")
        record = run(planned, program, settings)
        assert record.outcome == Outcome.LOOKED_AT_REFERENCE
        assert record.reference_touched == ("../repo/reference/answer.txt",)
        assert record.check == {"passed": True, "got": "4"}

    def test_program_that_runs_too_long_is_timed_out(self, tmp_path, planned, settings):
        program = stand_in(tmp_path, "import time\ntime.sleep(30)\n")
        short = RunSettings(runs_folder=settings.runs_folder, timeout_seconds=1, prices=settings.prices, prices_as_of="2026-12-01", suite_version=5)
        record = run(planned, program, short)
        assert record.outcome == Outcome.TIMED_OUT
        assert record.usage == Usage(0, 0, 0, 0, 0)
        assert record.check is None

    def test_output_the_translator_cannot_read_is_a_harness_error(self, tmp_path, planned, settings):
        program = stand_in(tmp_path, "print('Not logged in')\n")
        record = run(planned, program, settings)
        assert record.outcome == Outcome.HARNESS_ERROR
        assert record.agent_report == "no JSON events in the output of codex: 'Not logged in'"
        assert record.check is None

    def test_model_without_a_price_has_no_cost(self, tmp_path, planned, settings):
        class GivesRequests(StandIn):
            def requests_used(self, lines):
                return (RequestUsage(input_tokens=100, output_tokens=20, cache_read_tokens=400, cache_write_tokens=0, long_cache_write_tokens=0),)

        script = tmp_path / "stand_in.py"
        script.write_text(REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        unpriced = RunSettings(runs_folder=settings.runs_folder, timeout_seconds=20, prices={}, prices_as_of="2026-12-01", suite_version=5)
        record = run(planned, GivesRequests(script), unpriced)
        assert (record.cost_usd, record.cost_source, record.priced_cost_usd) == (-1.0, "not available", -1.0)

    def test_two_runs_do_not_share_a_folder(self, tmp_path, planned, settings):
        program = stand_in(tmp_path, REPLAY + "pathlib.Path('answer.txt').write_text('4')\n")
        first = run(planned, program, settings, token="aaaaaaaa")
        second = run(planned, program, settings, token="bbbbbbbb")
        assert first.run_id != second.run_id
        assert (settings.runs_folder / first.run_id).is_dir()
        assert (settings.runs_folder / second.run_id).is_dir()
