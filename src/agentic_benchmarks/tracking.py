"""Load run records into MLflow, to browse and compare runs.

The run records in the runs folder stay the source of truth. This copies them into an
MLflow store: one experiment per benchmark, one MLflow run per record.
The setup of a run becomes its parameters, the results become its metrics, and the
record, the prompt and the raw output of the agent program are attached as files.
Each run is also written as a trace, with one step per tool call at the time it happened,
so the MLflow page shows what the agent did, when, for how long, and which calls failed.
A record that is already in the store is not loaded again.

The store is a folder with a database file and the attached files.
TODO: a tracking server shared by the group. Only the store address changes.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import mlflow
from mlflow.entities import SpanStatusCode, SpanType
from mlflow.tracking import MlflowClient

from agentic_benchmarks.record import NOT_AVAILABLE, Outcome, RunRecord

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
        experiment = client.get_experiment_by_name(record.benchmark)
        if experiment is None:
            files = (store_folder / FILES / record.benchmark).resolve().as_uri()
            experiment_id = client.create_experiment(record.benchmark, artifact_location=files, tags=RUNS_TABLE_FIRST)
        else:
            experiment_id = experiment.experiment_id
        if client.search_runs([experiment_id], f"tags.{RUN_ID_TAG} = '{record.run_id}'"):
            continue
        run = client.create_run(
            experiment_id, run_name=_name(record), tags={RUN_ID_TAG: record.run_id, "outcome": record.outcome.value}
        )
        for name, value in _parameters(record).items():
            client.log_param(run.info.run_id, name, value)
        for name, value in _metrics(record).items():
            client.log_metric(run.info.run_id, name, value)
        for suffix in ATTACHED:
            attached = runs_folder / f"{record.run_id}{suffix}"
            if attached.exists():
                client.log_artifact(run.info.run_id, str(attached))
        client.set_terminated(run.info.run_id)
        _log_trace(client, experiment_id, run.info.run_id, record, runs_folder)
        loaded += 1
    return loaded


def _log_trace(client: MlflowClient, experiment_id: str, mlflow_run: str, record: RunRecord, runs_folder: Path) -> None:
    """Write the run as a trace: one step for the whole run, and inside it one step per tool call.

    Each step sits where the call happened, from its measured start for its measured duration.
    A call that never finished runs to the end of the run, and its duration stays NOT_AVAILABLE.
    A run with a call whose start is not known gets no trace: its steps could not be placed.
    """
    if any(call.started_seconds == NOT_AVAILABLE for call in record.tool_calls):
        return
    start = int(datetime.fromisoformat(record.started).timestamp() * NANOSECONDS)
    end = start + int(record.duration_seconds * NANOSECONDS)
    prompt_file = runs_folder / f"{record.run_id}.prompt.md"
    run_step = client.start_trace(
        name=f"{record.program} {record.model}",
        span_type=SpanType.AGENT,
        inputs={"benchmark": record.benchmark, "prompt": prompt_file.read_text() if prompt_file.exists() else None},
        tags={RUN_ID_TAG: record.run_id, "outcome": record.outcome.value, "program": record.program, "model": record.model},
        experiment_id=experiment_id,
        start_time_ns=start,
        run_id=mlflow_run,
    )
    for call in record.tool_calls:
        began = start + int(call.started_seconds * NANOSECONDS)
        finished = call.duration_seconds != NOT_AVAILABLE
        step = client.start_span(
            name=f"{call.server}.{call.tool}" if call.server else call.tool,
            trace_id=run_step.trace_id,
            parent_id=run_step.span_id,
            span_type=SpanType.TOOL,
            inputs=_arguments(call.arguments),
            attributes={"started_seconds": call.started_seconds, "duration_seconds": call.duration_seconds},
            start_time_ns=began,
        )
        client.end_span(
            run_step.trace_id,
            step.span_id,
            outputs={"error": call.error} if call.error is not None else None,
            status=SpanStatusCode.ERROR if call.error is not None else SpanStatusCode.OK,
            end_time_ns=began + int(call.duration_seconds * NANOSECONDS) if finished else end,
        )
    client.end_trace(
        run_step.trace_id,
        outputs={"outcome": record.outcome.value, "check": record.check, "agent_report": record.agent_report},
        status=SpanStatusCode.OK if record.outcome == Outcome.PASSED else SpanStatusCode.ERROR,
        end_time_ns=end,
    )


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
