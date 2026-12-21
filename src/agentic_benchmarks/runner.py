"""Run one benchmark once with one agent program, and write its record.

A run gets a folder named after its run ID, in which the agent works. While the agent
runs, that folder is in a temporary place outside the repository; afterwards it is moved
to the runs folder.
The files in inputs/ of the benchmark are copied into it first.
Next to that folder the runner keeps the prompt, the raw output of the program and the record:

    <runs>/<run id>/                what the agent wrote
    <runs>/<run id>.prompt.md       the prompt it was given
    <runs>/<run id>.output.jsonl    what the program printed
    <runs>/<run id>.times.txt       when each of those lines arrived, in seconds since the program started, one per line
    <runs>/<run id>.json            the run record

A watcher can be told what the run does while it happens: that it began, the tool calls
read from the output so far, every few seconds, and the record at the end.

After the program ends, the runner starts check.py of the benchmark with `--run <folder>`
and reads the last line that starts with CHECK.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from agentic_benchmarks.cost import Price, cost_of_requests
from agentic_benchmarks.places import Place
from agentic_benchmarks.plan import PlannedRun
from agentic_benchmarks.programs.base import AgentProgram, PrintedLine, ProgramOutput, RunRequest, UnreadableOutput
from agentic_benchmarks.prompt import build_prompt
from agentic_benchmarks.record import (
    COST_FROM_PRICES,
    COST_FROM_PROGRAM,
    NAME_NOT_AVAILABLE,
    NOT_AVAILABLE,
    Outcome,
    RunRecord,
    ToolCall,
    Usage,
    run_id,
)
from agentic_benchmarks.reference_scan import reference_paths_touched

CHECK_SCRIPT = "check.py"
INPUTS_FOLDER = "inputs"
CHECK_LINE = re.compile(r"^CHECK (\{.*\})\s*$", re.MULTILINE)
NOTHING_READ = ProgramOutput(
    finished=False, final_message="", usage=Usage(0, 0, 0, 0, 0), tool_calls=(), reported_cost_usd=NOT_AVAILABLE, mcp_servers={}
)


# How often a watcher is told the tool calls read so far, in seconds.
WATCH_EVERY_SECONDS = 2.0


class RunWatcher(ABC):
    """Is told what a run does while it happens."""

    @abstractmethod
    def begun(self, identifier: str, planned: PlannedRun, started: datetime, prompt: str) -> None:
        """The run with the run ID `identifier` is about to start its agent program."""

    @abstractmethod
    def progressed(self, tool_calls: tuple[ToolCall, ...]) -> None:
        """All tool calls read from the output so far. A call that is still running has no duration."""

    @abstractmethod
    def effort_found(self, effort: str) -> None:
        """The agent program names the effort it uses. Told once, the first time it can be found."""

    @abstractmethod
    def ended(self, record: RunRecord) -> None:
        """The run is over and its record is written."""


class NotWatched(RunWatcher):
    """Nobody watches the run."""

    def begun(self, identifier: str, planned: PlannedRun, started: datetime, prompt: str) -> None:
        pass

    def progressed(self, tool_calls: tuple[ToolCall, ...]) -> None:
        pass

    def effort_found(self, effort: str) -> None:
        pass

    def ended(self, record: RunRecord) -> None:
        pass


@dataclass(frozen=True)
class RunSettings:
    runs_folder: Path
    timeout_seconds: int  # wall-clock limit of the agent program
    prices: dict[str, Price]  # by model
    prices_as_of: str  # the day the rates of the price table last changed
    suite_version: int  # the version of what every benchmark shares
    watcher: RunWatcher = NotWatched()  # is told what the run does while it happens
    watch_every_seconds: float = WATCH_EVERY_SECONDS


def run_one(
    planned: PlannedRun,
    program: AgentProgram,
    program_version: str,
    place: Place,
    rules: str,
    settings: RunSettings,
    started: datetime,
    token: str,
) -> RunRecord:
    """Run `planned` with `program` and return its record, which is also written to the runs folder."""
    identifier = run_id(started, token)
    settings.runs_folder.mkdir(parents=True, exist_ok=True)
    # The agent works in a temporary folder outside the repository, so that no path leads
    # from where it stands to the references. The folder is moved to the runs folder afterwards.
    away = Path(tempfile.mkdtemp(prefix="agentic-benchmarks-"))
    work = away / identifier
    work.mkdir()
    inputs = planned.benchmark.folder / INPUTS_FOLDER
    if inputs.is_dir():
        shutil.copytree(inputs, work, dirs_exist_ok=True)

    prompt = build_prompt(rules, place, planned.benchmark, planned.prompt, identifier)
    (settings.runs_folder / f"{identifier}.prompt.md").write_text(prompt)
    request = RunRequest(
        prompt=prompt, model=planned.model, skills=planned.skills, effort=planned.effort, mcp_servers=place.mcp_servers
    )

    effort_told = False

    def so_far(printed: tuple[PrintedLine, ...]) -> None:
        nonlocal effort_told
        if not effort_told:
            effort = program.effort_used(printed)
            if effort != NAME_NOT_AVAILABLE:
                effort_told = True
                settings.watcher.effort_found(effort)
        try:
            settings.watcher.progressed(program.read_output(printed).tool_calls)
        except UnreadableOutput:
            pass  # nothing to tell before the program printed something that can be read

    settings.watcher.begun(identifier, planned, started, prompt)
    clock = time.monotonic()
    lines, timed_out = start_program(
        program.command(request),
        work,
        settings.timeout_seconds,
        program.environment(request),
        watch=so_far,
        watch_every_seconds=settings.watch_every_seconds,
    )
    duration = time.monotonic() - clock
    folder = settings.runs_folder / identifier
    shutil.move(work, folder)
    away.rmdir()
    (settings.runs_folder / f"{identifier}.output.jsonl").write_text("".join(f"{line.text}\n" for line in lines))
    (settings.runs_folder / f"{identifier}.times.txt").write_text("".join(f"{line.seconds}\n" for line in lines))

    unreadable = None
    output = NOTHING_READ
    if not timed_out or lines:
        try:
            output = program.read_output(lines)
        except UnreadableOutput as error:
            unreadable = str(error)

    ran_to_the_end = not timed_out and unreadable is None
    check = _check(planned.benchmark.folder / CHECK_SCRIPT, folder) if ran_to_the_end else None
    touched = reference_paths_touched(output.tool_calls)
    # The price table lists a model under the name the program reports, which can be fuller than the name asked for.
    model_reported = program.model_used(lines)
    price = settings.prices.get(model_reported, settings.prices.get(planned.model))
    requests = program.requests_used(lines)
    priced = cost_of_requests(requests, price) if price is not None else NOT_AVAILABLE
    # The program's own figure comes first: it knows what it was charged. The price table fills in where it gives none.
    if output.reported_cost_usd != NOT_AVAILABLE:
        cost, cost_source = output.reported_cost_usd, COST_FROM_PROGRAM
    elif priced != NOT_AVAILABLE:
        cost, cost_source = priced, COST_FROM_PRICES
    else:
        cost, cost_source = NOT_AVAILABLE, NAME_NOT_AVAILABLE

    record = RunRecord(
        run_id=identifier,
        benchmark=planned.benchmark.code,
        benchmark_version=planned.benchmark.version,
        suite_version=settings.suite_version,
        prompt=planned.prompt,
        repeat=planned.repeat,
        program=program.name,
        program_version=program_version,
        model=planned.model,
        model_reported=model_reported,
        effort=program.effort_used(lines),
        effort_requested=planned.effort,
        where=place.name,
        skills=planned.skills,
        started=started.isoformat(),
        duration_seconds=round(duration, 1),
        usage=output.usage,
        tool_calls=output.tool_calls,
        mcp_servers=output.mcp_servers,
        outcome=_outcome(timed_out, unreadable, touched, check),
        check=check,
        requests=requests,
        cost_usd=cost,
        cost_source=cost_source,
        priced_cost_usd=priced,
        prices_as_of=settings.prices_as_of,
        reported_cost_usd=output.reported_cost_usd,
        reference_touched=touched,
        agent_report=unreadable if unreadable is not None else output.final_message,
    )
    record.write(settings.runs_folder)
    settings.watcher.ended(record)
    return record


def _not_watched(printed: tuple[PrintedLine, ...]) -> None:
    pass


def start_program(
    command: list[str],
    folder: Path,
    timeout_seconds: int,
    environment: dict[str, str],
    watch: Callable[[tuple[PrintedLine, ...]], None] = _not_watched,
    watch_every_seconds: float = WATCH_EVERY_SECONDS,
) -> tuple[list[PrintedLine], bool]:
    """The lines the program printed, each with the time it arrived, and whether the program was stopped at the time limit.

    The output is read while the program runs, so that the arrival time of a line says when
    the program did what the line reports.
    While the program runs, `watch` is given the lines printed so far, every `watch_every_seconds`.
    It runs apart from the reading, so that it cannot delay the arrival time of a line.
    """
    stopped = threading.Event()
    ended = threading.Event()
    lines: list[PrintedLine] = []

    def keep_watching() -> None:
        while not ended.wait(watch_every_seconds):
            watch(tuple(lines))

    def stop() -> None:
        stopped.set()
        process.kill()

    start = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=folder,
        # PWD too: a program may take its folder from that variable, which would otherwise still name the folder of the suite.
        env={**os.environ, **environment, "PWD": str(folder)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    limit = threading.Timer(timeout_seconds, stop)
    limit.start()
    watching = threading.Thread(target=keep_watching)
    watching.start()
    try:
        for text in process.stdout:
            lines.append(PrintedLine(text.rstrip("\n"), round(time.monotonic() - start, 3)))
        process.wait()
    finally:
        limit.cancel()
        ended.set()
        watching.join()
    return lines, stopped.is_set()


def _check(script: Path, folder: Path) -> dict | None:
    """The JSON object of the last CHECK line the benchmark's check printed, None when there is none."""
    if not script.exists():
        return None
    done = subprocess.run([sys.executable, str(script), "--run", str(folder)], capture_output=True, text=True)
    lines = CHECK_LINE.findall(done.stdout)
    return json.loads(lines[-1]) if lines else None


def _outcome(timed_out: bool, unreadable: str | None, touched: tuple[str, ...], check: dict | None) -> Outcome:
    if timed_out:
        return Outcome.TIMED_OUT
    if unreadable is not None:
        return Outcome.HARNESS_ERROR
    if touched:
        return Outcome.LOOKED_AT_REFERENCE
    if check is not None and check.get("passed") is True:
        return Outcome.PASSED
    return Outcome.FAILED_CHECK
