"""Integration tests for loading run records into MLflow, with a real MLflow store in a temporary folder."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from agentic_benchmarks.record import Outcome, RequestUsage, RunRecord, ToolCall, Usage
from agentic_benchmarks.tracking import load_records, store_address


def record(run_id: str, benchmark: str, outcome: Outcome, cost: float) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        benchmark=benchmark,
        benchmark_version=2,
        suite_version=5,
        prompt="prompt1",
        repeat=3,
        program="opencode",
        program_version="1.2.3",
        model="provider/model-a",
        model_reported="not available",
        effort="high",
        effort_requested="high",
        where="local",
        skills=True,
        started="2026-12-14T09:05:07+00:00",
        duration_seconds=81.5,
        usage=Usage(input_tokens=1200, output_tokens=340, cache_read_tokens=5000, cache_write_tokens=800, turns=7),
        tool_calls=(
            ToolCall(server=None, tool="shell", arguments="{}", started_seconds=10.0, duration_seconds=0.5, error=None),
            ToolCall(server="cms-af", tool="casa_start_server", arguments="{}", started_seconds=20.0, duration_seconds=4.0, error="timed out"),
        ),
        mcp_servers={"cms-af": "connected"},
        outcome=outcome,
        check={
            "passed": outcome == Outcome.PASSED,
            "close": True,
            "numbers": {
                "poi_val": {"got": 0.9596, "reference": 0.9591, "distance": 0.0005, "relative_distance": 0.00052, "exact": True, "close": True},
                "poi_err": {"got": 0.0932, "reference": 0.0892, "distance": 0.004, "relative_distance": 0.045, "exact": True, "close": True},
            },
        },
        requests=(
            RequestUsage(input_tokens=700, output_tokens=200, cache_read_tokens=2000, cache_write_tokens=300, long_cache_write_tokens=500),
            RequestUsage(input_tokens=500, output_tokens=140, cache_read_tokens=3000, cache_write_tokens=0, long_cache_write_tokens=0),
        ),
        cost_usd=0.02,
        cost_source="program",
        priced_cost_usd=cost,
        prices_as_of="2026-12-01",
        reported_cost_usd=0.02,
        reference_touched=(),
        agent_report="Done.",
    )


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    folder = tmp_path / "runs"
    folder.mkdir()
    for item in (
        record("20261214T090507Z-aaaaaaaa", "CMS_STAT_PYHF_1", Outcome.PASSED, 0.05),
        record("20261214T090607Z-bbbbbbbb", "CMS_STAT_PYHF_1", Outcome.FAILED_CHECK, -1.0),
        record("20261214T090707Z-cccccccc", "STAT_JAX_1", Outcome.PASSED, 0.01),
    ):
        item.write(folder)
        (folder / f"{item.run_id}.prompt.md").write_text("# Question\n")
        (folder / f"{item.run_id}.output.jsonl").write_text('{"type": "x"}\n')
    return folder


class TestLoadRecords:
    def test_one_experiment_per_benchmark_and_one_run_per_record(self, runs, tmp_path):
        store = tmp_path / "mlflow"
        assert load_records(runs, store) == 3

        client = MlflowClient(tracking_uri=store_address(store))
        fit = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        toy = client.get_experiment_by_name("STAT_JAX_1")
        assert len(client.search_runs([fit.experiment_id])) == 2
        assert len(client.search_runs([toy.experiment_id])) == 1
        assert fit.tags["mlflow.experimentKind"] == "custom_model_development"

    def test_setup_becomes_parameters_and_results_become_metrics(self, runs, tmp_path):
        store = tmp_path / "mlflow"
        load_records(runs, store)
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        (run,) = client.search_runs([experiment.experiment_id], "tags.run_id = '20261214T090507Z-aaaaaaaa'")

        assert run.info.run_name == "CMS_STAT_PYHF_1 · opencode · provider/model-a · high · local · aaaaaaaa"
        assert run.data.tags["run_id"] == "20261214T090507Z-aaaaaaaa"
        assert run.data.params == {
            "benchmark_version": "2",
            "suite_version": "5",
            "prompt": "prompt1",
            "repeat": "3",
            "program": "opencode",
            "program_version": "1.2.3",
            "model": "provider/model-a",
            "model_reported": "not available",
            "effort": "high",
            "effort_requested": "high",
            "cost_source": "program",
            "prices_as_of": "2026-12-01",
            "where": "local",
            "skills": "True",
        }
        assert run.data.metrics == {
            "passed": 1.0,
            "duration_seconds": 81.5,
            "input_tokens": 1200.0,
            "output_tokens": 340.0,
            "cache_read_tokens": 5000.0,
            "cache_write_tokens": 800.0,
            "turns": 7.0,
            "tool_calls": 2.0,
            "tool_errors": 1.0,
            "reference_paths_touched": 0.0,
            "close": 1.0,
            "distance_poi_val": 0.0005,
            "relative_distance_poi_val": 0.00052,
            "distance_poi_err": 0.004,
            "relative_distance_poi_err": 0.045,
            "requests": 2.0,
            "cost_usd": 0.02,
            "priced_cost_usd": 0.05,
            "reported_cost_usd": 0.02,
        }
        assert run.data.tags["outcome"] == "passed"

    def test_effort_the_program_chose_is_named_like_any_other(self, tmp_path):
        folder = tmp_path / "runs"
        folder.mkdir()
        chosen = dataclasses.replace(
            record("20261214T090507Z-aaaaaaaa", "CMS_STAT_PYHF_1", Outcome.PASSED, 0.05), effort="not available", effort_requested=None
        )
        chosen.write(folder)
        store = tmp_path / "mlflow"
        load_records(folder, store)
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        (run,) = client.search_runs([experiment.experiment_id])
        assert run.info.run_name == "CMS_STAT_PYHF_1 · opencode · provider/model-a · not available · local · aaaaaaaa"
        assert (run.data.params["effort"], run.data.params["effort_requested"]) == ("not available", "None")

    def test_cost_that_is_not_available_is_minus_one_and_failure_is_zero(self, runs, tmp_path):
        store = tmp_path / "mlflow"
        load_records(runs, store)
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        (run,) = client.search_runs([experiment.experiment_id], "tags.run_id = '20261214T090607Z-bbbbbbbb'")
        assert run.data.metrics["passed"] == 0.0
        assert run.data.metrics["priced_cost_usd"] == -1.0
        assert run.data.tags["outcome"] == "failed_check"

    def test_record_prompt_and_output_are_attached(self, runs, tmp_path):
        store = tmp_path / "mlflow"
        load_records(runs, store)
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("STAT_JAX_1")
        (run,) = client.search_runs([experiment.experiment_id])
        assert sorted(item.path for item in client.list_artifacts(run.info.run_id)) == [
            "20261214T090707Z-cccccccc.json",
            "20261214T090707Z-cccccccc.output.jsonl",
            "20261214T090707Z-cccccccc.prompt.md",
        ]

    def test_each_record_becomes_a_trace_with_one_step_per_tool_call(self, runs, tmp_path):
        store = tmp_path / "mlflow"
        load_records(runs, store)
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        traces = client.search_traces([experiment.experiment_id], flush=True)
        assert sorted(trace.info.tags["run_id"] for trace in traces) == ["20261214T090507Z-aaaaaaaa", "20261214T090607Z-bbbbbbbb"]

        (trace,) = [trace for trace in traces if trace.info.tags["run_id"] == "20261214T090507Z-aaaaaaaa"]
        assert trace.info.tags["outcome"] == "passed"
        assert trace.info.tags["program"] == "opencode"
        assert trace.info.tags["model"] == "provider/model-a"
        # the whole run lasted 81.5 seconds
        assert trace.info.execution_duration == 81500

        spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
        assert [(span.name, span.span_type, span.status.status_code.value) for span in spans] == [
            ("opencode provider/model-a", "AGENT", "OK"),
            ("shell", "TOOL", "OK"),
            ("cms-af.casa_start_server", "TOOL", "ERROR"),
        ]
        run_step, shell, start_server = spans
        # each call sits where it happened: 10 s and 20 s into the run, for 0.5 s and 4 s
        assert shell.start_time_ns - run_step.start_time_ns == 10_000_000_000
        assert shell.end_time_ns - shell.start_time_ns == 500_000_000
        assert start_server.start_time_ns - run_step.start_time_ns == 20_000_000_000
        assert start_server.end_time_ns - start_server.start_time_ns == 4_000_000_000
        assert start_server.outputs == {"error": "timed out"}
        assert spans[0].outputs["agent_report"] == "Done."
        assert spans[0].inputs["prompt"] == "# Question\n"

    def test_call_that_never_finished_runs_to_the_end_of_the_run(self, tmp_path):
        folder = tmp_path / "runs"
        folder.mkdir()
        cut_off = dataclasses.replace(
            record("20261214T090507Z-aaaaaaaa", "CMS_STAT_PYHF_1", Outcome.TIMED_OUT, -1.0),
            tool_calls=(ToolCall(server=None, tool="shell", arguments="{}", started_seconds=60.0, duration_seconds=-1.0, error=None),),
        )
        cut_off.write(folder)
        store = tmp_path / "mlflow"
        load_records(folder, store)
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        (trace,) = client.search_traces([experiment.experiment_id], flush=True)
        run_step, shell = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
        assert shell.start_time_ns - run_step.start_time_ns == 60_000_000_000
        # the run lasted 81.5 s, so the call was still going 21.5 s after it started
        assert shell.end_time_ns - shell.start_time_ns == 21_500_000_000
        assert shell.attributes["duration_seconds"] == -1.0

    def test_run_whose_calls_were_not_timed_gets_no_trace(self, tmp_path):
        folder = tmp_path / "runs"
        folder.mkdir()
        untimed = dataclasses.replace(
            record("20261214T090507Z-aaaaaaaa", "CMS_STAT_PYHF_1", Outcome.PASSED, -1.0),
            tool_calls=(ToolCall(server=None, tool="shell", arguments="{}", started_seconds=-1.0, duration_seconds=-1.0, error=None),),
        )
        untimed.write(folder)
        store = tmp_path / "mlflow"
        assert load_records(folder, store) == 1
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        assert len(client.search_runs([experiment.experiment_id])) == 1
        assert client.search_traces([experiment.experiment_id], flush=True) == []

    def test_loading_again_adds_no_trace(self, runs, tmp_path):
        store = tmp_path / "mlflow"
        load_records(runs, store)
        load_records(runs, store)
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        assert len(client.search_traces([experiment.experiment_id], flush=True)) == 2

    def test_loading_again_adds_nothing(self, runs, tmp_path):
        store = tmp_path / "mlflow"
        assert load_records(runs, store) == 3
        assert load_records(runs, store) == 0
        client = MlflowClient(tracking_uri=store_address(store))
        experiment = client.get_experiment_by_name("CMS_STAT_PYHF_1")
        assert len(client.search_runs([experiment.experiment_id])) == 2
