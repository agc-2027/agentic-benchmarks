"""Load run records into MLflow, to browse and compare runs.

The run records in the runs folder stay the source of truth. This copies them into an
MLflow store: one experiment per benchmark, one MLflow run per record.
The setup of a run becomes its parameters, the results become its metrics, and the
record, the prompt and the raw output of the agent program are attached as files.
Each run is also written as a trace, with one step per tool call at the time it happened,
so the MLflow page shows what the agent did, when, for how long, and which calls failed.
A record that is already in the store is not loaded again.

A run can also be written while it happens, with LiveMlflow: it is in the store as running
from its start, and each tool call appears as a step as soon as it finished.

The store is a folder with a database file and the attached files.
TODO: a tracking server shared by the group. Only the store address changes.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import mlflow
from mlflow.entities import SpanStatusCode, SpanType
from mlflow.tracking import MlflowClient

from agentic_benchmarks.plan import PlannedRun
from agentic_benchmarks.record import NAME_NOT_AVAILABLE, NOT_AVAILABLE, Outcome, RunRecord, ToolCall
from agentic_benchmarks.runner import RunWatcher

RUN_ID_TAG = "run_id"
DATABASE = "mlflow.db"
FILES = "files"
# MLflow has two kinds of experiment. This kind opens on the table of runs and shows metrics as plain
# numbers; the other shows every metric between 0 and 1 as a percentage.
RUNS_TABLE_FIRST = {"mlflow.experimentKind": "custom_model_development"}
NANOSECONDS = 1_000_000_000
ATTACHED = (".json", ".prompt.md", ".output.jsonl")


def store_address(folder: Path) -> str:
    """The address of the MLflow store kept in `folder`."""
    return f"sqlite:///{folder / DATABASE}"


def load_records(runs_folder: Path, store_folder: Path) -> int:
    """Load every record in `runs_folder` that the store in `store_folder` does not hold yet.

    Returns how many were loaded.
    """
    store_folder.mkdir(parents=True, exist_ok=True)
    address = store_address(store_folder)
    client = MlflowClient(tracking_uri=address)
    # MLflow writes traces to the store set for the whole process, whatever the client was given.
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(address)
    try:
        loaded = _load(client, runs_folder, store_folder)
        mlflow.flush_trace_async_logging()
    finally:
        mlflow.set_tracking_uri(before)
    return loaded


def _load(client: MlflowClient, runs_folder: Path, store_folder: Path) -> int:
    loaded = 0
    for path in sorted(runs_folder.glob("*.json")):
        record = RunRecord.read(path)
        experiment_id = _experiment(client, store_folder, record.benchmark)
        if client.search_runs([experiment_id], f"tags.{RUN_ID_TAG} = '{record.run_id}'"):
            continue
        prompt_file = runs_folder / f"{record.run_id}.prompt.md"
        run = _RunInStore(
            client,
            experiment_id,
            record.run_id,
            record.benchmark,
            _name(record),
            record.program,
            record.model,
            datetime.fromisoformat(record.started),
            prompt_file.read_text() if prompt_file.exists() else None,
            # A run with a call whose start is not known gets no trace: its steps could not be placed.
            traced=all(call.started_seconds != NOT_AVAILABLE for call in record.tool_calls),
        )
        run.close(record, runs_folder)
        loaded += 1
    return loaded


def _experiment(client: MlflowClient, store_folder: Path, benchmark: str) -> str:
    """The ID of the experiment of `benchmark`, which is created if the store does not have it."""
    experiment = client.get_experiment_by_name(benchmark)
    if experiment is not None:
        return experiment.experiment_id
    files = (store_folder / FILES / benchmark).resolve().as_uri()
    return client.create_experiment(benchmark, artifact_location=files, tags=RUNS_TABLE_FIRST)


class _RunInStore:
    """One run in the store: opened when it starts, given its tool calls as they finish, closed with its record.

    The run is written as an MLflow run and, if `traced`, as a trace: one step for the whole
    run, and inside it one step per tool call. Each step sits where the call happened, from
    its measured start for its measured duration. A step is written when its call finished.
    A call that never finished runs to the end of the run, and its duration stays NOT_AVAILABLE.
    """

    def __init__(
        self,
        client: MlflowClient,
        experiment_id: str,
        identifier: str,
        benchmark: str,
        name: str,
        program: str,
        model: str,
        started: datetime,
        prompt: str | None,
        traced: bool,
    ):
        self.client = client
        self.run = client.create_run(experiment_id, run_name=name, tags={RUN_ID_TAG: identifier}).info.run_id
        self.start = int(started.timestamp() * NANOSECONDS)
        self.written: set[int] = set()  # the tool calls that have their step, by their place among the calls
        self.run_step = None
        if traced:
            self.run_step = client.start_trace(
                name=f"{program} {model}",
                span_type=SpanType.AGENT,
                inputs={"benchmark": benchmark, "prompt": prompt},
                tags={RUN_ID_TAG: identifier, "program": program, "model": model},
                experiment_id=experiment_id,
                start_time_ns=self.start,
                run_id=self.run,
            )

    def add(self, tool_calls: tuple[ToolCall, ...], run_end: int | None = None) -> None:
        """Write the step of every call that finished and has none. With `run_end`, also of every call that did not finish."""
        if self.run_step is None:
            return
        for place, call in enumerate(tool_calls):
            finished = call.duration_seconds != NOT_AVAILABLE
            if place in self.written or not (finished or run_end is not None):
                continue
            began = self.start + int(call.started_seconds * NANOSECONDS)
            step = self.client.start_span(
                name=f"{call.server}.{call.tool}" if call.server else call.tool,
                trace_id=self.run_step.trace_id,
                parent_id=self.run_step.span_id,
                span_type=SpanType.TOOL,
                inputs=_arguments(call.arguments),
                attributes={"started_seconds": call.started_seconds, "duration_seconds": call.duration_seconds},
                start_time_ns=began,
            )
            self.client.end_span(
                self.run_step.trace_id,
                step.span_id,
                outputs={"error": call.error} if call.error is not None else None,
                status=SpanStatusCode.ERROR if call.error is not None else SpanStatusCode.OK,
                end_time_ns=began + int(call.duration_seconds * NANOSECONDS) if finished else run_end,
            )
            self.written.add(place)

    def close(self, record: RunRecord, runs_folder: Path) -> None:
        """Write what is known at the end of the run: its name, setup, results, files, and the rest of its trace."""
        self.client.update_run(self.run, name=_name(record))
        self.client.set_tag(self.run, "outcome", record.outcome.value)
        for name, value in _parameters(record).items():
            self.client.log_param(self.run, name, value)
        for name, value in _metrics(record).items():
            self.client.log_metric(self.run, name, value)
        for suffix in ATTACHED:
            attached = runs_folder / f"{record.run_id}{suffix}"
            if attached.exists():
                self.client.log_artifact(self.run, str(attached))
        self.client.set_terminated(self.run)
        if self.run_step is None:
            return
        end = self.start + int(record.duration_seconds * NANOSECONDS)
        self.add(record.tool_calls, run_end=end)
        self.client.set_trace_tag(self.run_step.trace_id, "outcome", record.outcome.value)
        self.client.end_trace(
            self.run_step.trace_id,
            outputs={"outcome": record.outcome.value, "check": record.check, "agent_report": record.agent_report},
            status=SpanStatusCode.OK if record.outcome == Outcome.PASSED else SpanStatusCode.ERROR,
            end_time_ns=end,
        )


class LiveMlflow(RunWatcher):
    """Writes a run to the MLflow store while it happens.

    The run is in the store as running from its start, each tool call becomes a step of its
    trace as soon as it finished, and the rest is written at the end. The result is the run
    that loading its record would give, so the record is not loaded again.

    MLflow must never end a run or change its result. Whatever goes wrong while writing is
    kept in `failure`, and nothing more is written; the record of the run is still in the
    runs folder.
    """

    def __init__(self, runs_folder: Path, store_folder: Path):
        self.runs_folder = runs_folder
        self.store_folder = store_folder
        self.failure: str | None = None
        self._run: _RunInStore | None = None
        self._named: Callable[[str], str] | None = None  # the name of the run, given its effort
        self._store_before: str | None = None

    def begun(self, identifier: str, planned: PlannedRun, started: datetime, prompt: str) -> None:
        self._try(lambda: self._open(identifier, planned, started, prompt))

    def progressed(self, tool_calls: tuple[ToolCall, ...]) -> None:
        self._try(lambda: self._add(tool_calls))

    def effort_found(self, effort: str) -> None:
        self._try(lambda: self._rename(effort))

    def ended(self, record: RunRecord) -> None:
        self._try(lambda: self._close(record))
        if self._store_before is not None:
            mlflow.set_tracking_uri(self._store_before)
            self._store_before = None
        self._run = None

    def _open(self, identifier: str, planned: PlannedRun, started: datetime, prompt: str) -> None:
        self.store_folder.mkdir(parents=True, exist_ok=True)
        address = store_address(self.store_folder)
        client = MlflowClient(tracking_uri=address)
        # MLflow writes traces to the store set for the whole process, whatever the client was given.
        self._store_before = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(address)
        benchmark = planned.benchmark.code
        token = identifier.rsplit("-", 1)[-1]
        self._named = lambda effort: " · ".join((benchmark, planned.program, planned.model, effort, planned.place, token))
        self._run = _RunInStore(
            client,
            _experiment(client, self.store_folder, benchmark),
            identifier,
            benchmark,
            # The effort is named once the agent program's own record of the session has it.
            self._named(NAME_NOT_AVAILABLE),
            planned.program,
            planned.model,
            started,
            prompt,
            traced=True,
        )

    def _add(self, tool_calls: tuple[ToolCall, ...]) -> None:
        if self._run is None:
            return
        # A call whose start is not known cannot be placed, so nothing is written before the end.
        if all(call.started_seconds != NOT_AVAILABLE for call in tool_calls):
            self._run.add(tool_calls)
            mlflow.flush_trace_async_logging()

    def _rename(self, effort: str) -> None:
        if self._run is None or self._named is None:
            return
        self._run.client.update_run(self._run.run, name=self._named(effort))

    def _close(self, record: RunRecord) -> None:
        if self._run is None:
            return
        self._run.close(record, self.runs_folder)
        mlflow.flush_trace_async_logging()

    def _try(self, write: Callable[[], None]) -> None:
        if self.failure is not None:
            return
        try:
            write()
        except Exception as error:  # whatever it is: writing to MLflow must not end the run
            self.failure = f"{type(error).__name__}: {error}"


def _name(record: RunRecord) -> str:
    """What a run is called in MLflow: what was run, with what, at which effort, where, and the random part of its run ID.

    The run ID stays the unique name of the run; it is the tag `run_id`.
    """
    token = record.run_id.rsplit("-", 1)[-1]
    return " · ".join((record.benchmark, record.program, record.model, record.effort, record.where, token))


def _arguments(arguments: str) -> object:
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return arguments


def _parameters(record: RunRecord) -> dict[str, object]:
    return {
        "benchmark_version": record.benchmark_version,
        "suite_version": record.suite_version,
        "prompt": record.prompt,
        "repeat": record.repeat,
        "program": record.program,
        "program_version": record.program_version,
        "model": record.model,
        "model_reported": record.model_reported,
        "effort": record.effort,
        "effort_requested": record.effort_requested,
        "cost_source": record.cost_source,
        "prices_as_of": record.prices_as_of,
        "where": record.where,
        "skills": record.skills,
    }


def _metrics(record: RunRecord) -> dict[str, float]:
    metrics: dict[str, float] = {
        "passed": float(record.outcome == Outcome.PASSED),
        "duration_seconds": record.duration_seconds,
        "input_tokens": record.usage.input_tokens,
        "output_tokens": record.usage.output_tokens,
        "cache_read_tokens": record.usage.cache_read_tokens,
        "cache_write_tokens": record.usage.cache_write_tokens,
        "turns": record.usage.turns,
        "tool_calls": len(record.tool_calls),
        "tool_errors": sum(1 for call in record.tool_calls if call.error is not None),
        "reference_paths_touched": len(record.reference_touched),
        "requests": len(record.requests),
        # NOT_AVAILABLE, which is -1, when a cost cannot be had
        "cost_usd": record.cost_usd,
        "priced_cost_usd": record.priced_cost_usd,
        "reported_cost_usd": record.reported_cost_usd,
    }
    # Whether the answer was close, and how far each checked number was from the reference, where the check reports it.
    check = record.check or {}
    if "close" in check:
        metrics["close"] = float(bool(check["close"]))
    for name, number in (check.get("numbers") or {}).items():
        metrics[f"distance_{name}"] = number["distance"]
        metrics[f"relative_distance_{name}"] = number["relative_distance"]
    return metrics
