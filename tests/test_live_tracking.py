"""Integration tests for writing a run to MLflow while it happens, with a real MLflow store in a temporary folder."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from test_tracking import record

from agentic_benchmarks.catalogue import Benchmark
from agentic_benchmarks.plan import PlannedRun
from agentic_benchmarks.record import NOT_AVAILABLE, Outcome, RunRecord, ToolCall
from agentic_benchmarks.tracking import LiveMlflow, load_records, store_address

RUN_ID = "20261214T090507Z-aaaaaaaa"
BEGAN = datetime(2026, 12, 14, 9, 5, 7, tzinfo=timezone.utc)
FINAL = record(RUN_ID, "CMS_STAT_PYHF_1", Outcome.PASSED, 0.05)
SHELL, START_SERVER = FINAL.tool_calls
STILL_RUNNING = dataclasses.replace(START_SERVER, duration_seconds=NOT_AVAILABLE, error=None)


@pytest.fixture
def planned(tmp_path: Path) -> PlannedRun:
    benchmark = Benchmark(
        code="CMS_STAT_PYHF_1", title="t", status="draft", version=2, services=(), runs_on=("local",), folder=tmp_path / "b"
    )
    return PlannedRun(
        benchmark=benchmark, place="local", program="opencode", model="provider/model-a", skills=True, effort=None, prompt="prompt1", repeat=3
    )


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    folder = tmp_path / "runs"
    folder.mkdir()
    return folder


def stored(tmp_path: Path):
    """The run and the traces of the experiment, as another reader of the store sees them."""
    client = MlflowClient(tracking_uri=store_address(tmp_path / "mlflow"))
    experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
    (run,) = client.search_runs([experiment.experiment_id], f"tags.run_id = '{RUN_ID}'")
    return run, client.search_traces([experiment.experiment_id], flush=True)


def finish(watcher: LiveMlflow, runs: Path, final: RunRecord = FINAL) -> None:
    final.write(runs)
    (runs / f"{RUN_ID}.prompt.md").write_text("# Question\n")
    watcher.ended(final)


class TestLiveMlflow:
    def test_run_is_in_the_store_as_running_from_its_start(self, tmp_path, planned, runs):
        watcher = LiveMlflow(runs, tmp_path / "mlflow")
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        run, traces = stored(tmp_path)
        assert watcher.failure is None
        assert run.info.status == "RUNNING"
        # the effort used is not found yet
        assert run.info.run_name == "CMS_STAT_PYHF_1 · opencode · provider/model-a · not available · local · aaaaaaaa"
        assert traces == []
        finish(watcher, runs)

    def test_running_run_is_named_with_its_effort_once_that_is_found(self, tmp_path, planned, runs):
        watcher = LiveMlflow(runs, tmp_path / "mlflow")
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        watcher.effort_found("high")
        run, _ = stored(tmp_path)
        assert watcher.failure is None
        assert (run.info.status, run.info.run_name) == ("RUNNING", "CMS_STAT_PYHF_1 · opencode · provider/model-a · high · local · aaaaaaaa")
        finish(watcher, runs)

    def test_each_tool_call_is_a_step_as_soon_as_it_finished(self, tmp_path, planned, runs):
        watcher = LiveMlflow(runs, tmp_path / "mlflow")
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        watcher.progressed((SHELL, STILL_RUNNING))
        run, (trace,) = stored(tmp_path)
        assert run.info.status == "RUNNING"
        assert trace.info.state.value == "IN_PROGRESS"
        (step,) = trace.data.spans
        assert (step.name, step.span_type, step.status.status_code.value) == ("shell", "TOOL", "OK")
        # 10 s into the run, for 0.5 s
        assert step.start_time_ns == int(BEGAN.timestamp()) * 1_000_000_000 + 10_000_000_000
        assert step.end_time_ns - step.start_time_ns == 500_000_000
        finish(watcher, runs)

    def test_step_is_written_once_however_often_it_is_reported(self, tmp_path, planned, runs):
        watcher = LiveMlflow(runs, tmp_path / "mlflow")
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        watcher.progressed((SHELL,))
        watcher.progressed((SHELL, STILL_RUNNING))
        watcher.progressed((SHELL, START_SERVER))
        _, (trace,) = stored(tmp_path)
        assert sorted(span.name for span in trace.data.spans) == ["cms-af.casa_start_server", "shell"]
        finish(watcher, runs)

    def test_ended_run_is_the_same_as_one_loaded_from_its_record(self, tmp_path, planned, runs):
        watcher = LiveMlflow(runs, tmp_path / "mlflow")
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        watcher.progressed((SHELL, STILL_RUNNING))
        finish(watcher, runs)

        run, (trace,) = stored(tmp_path)
        assert watcher.failure is None
        assert run.info.status == "FINISHED"
        assert run.info.run_name == "CMS_STAT_PYHF_1 · opencode · provider/model-a · high · local · aaaaaaaa"
        assert run.data.tags["outcome"] == "passed"
        assert (run.data.params["effort"], run.data.params["suite_version"]) == ("high", "5")
        assert (run.data.metrics["passed"], run.data.metrics["tool_calls"], run.data.metrics["tool_errors"]) == (1.0, 2.0, 1.0)
        assert (trace.info.state.value, trace.info.tags["outcome"], trace.info.tags["run_id"]) == ("OK", "passed", RUN_ID)
        assert trace.info.execution_duration == 81500
        spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
        assert [(span.name, span.span_type, span.status.status_code.value) for span in spans] == [
            ("opencode provider/model-a", "AGENT", "OK"),
            ("shell", "TOOL", "OK"),
            ("cms-af.casa_start_server", "TOOL", "ERROR"),
        ]
        assert spans[2].end_time_ns - spans[2].start_time_ns == 4_000_000_000
        assert spans[2].outputs == {"error": "timed out"}
        assert spans[0].outputs["agent_report"] == "Done."
        assert spans[0].inputs["prompt"] == "# Question\n"

    def test_run_written_live_is_not_loaded_again(self, tmp_path, planned, runs):
        watcher = LiveMlflow(runs, tmp_path / "mlflow")
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        finish(watcher, runs)
        assert load_records(runs, tmp_path / "mlflow") == 0

    def test_store_of_the_process_is_left_as_it_was(self, tmp_path, planned, runs):
        before = mlflow.get_tracking_uri()
        watcher = LiveMlflow(runs, tmp_path / "mlflow")
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        finish(watcher, runs)
        assert mlflow.get_tracking_uri() == before

    def test_store_that_cannot_be_written_does_not_stop_the_run(self, tmp_path, planned, runs):
        in_the_way = tmp_path / "mlflow"
        in_the_way.write_text("a file where the store should be\n")
        watcher = LiveMlflow(runs, in_the_way)
        watcher.begun(RUN_ID, planned, BEGAN, "# Question\n")
        watcher.progressed((SHELL,))
        watcher.ended(FINAL)
        assert watcher.failure == f"FileExistsError: [Errno 17] File exists: '{in_the_way}'"
