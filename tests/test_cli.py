"""Integration tests for the command line, on a small repository made for the test."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from agentic_benchmarks.cli import main
from agentic_benchmarks.programs.base import AgentProgram, ProgramOutput, RunRequest
from agentic_benchmarks.programs.codex import Codex
from agentic_benchmarks.record import Outcome, RunRecord
from agentic_benchmarks.runner import RunSettings, run_one
from agentic_benchmarks.tracking import store_address

CAPTURED = Path(__file__).parent / "data" / "codex_exec.jsonl"

CHECK = """
import argparse, json, pathlib, sys
parser = argparse.ArgumentParser()
parser.add_argument("--run")
answer = pathlib.Path(parser.parse_args().run) / "answer.txt"
given = answer.read_text().strip() if answer.exists() else ""
passed = given == "4"
print("CHECK " + json.dumps({"passed": passed, "close": given in ("4", "4.1")}))
sys.exit(0 if passed else 1)
"""


class StandIn(AgentProgram):
    """Replays captured Codex output and writes the answer it was built with."""

    name = "stand-in"
    executable = sys.executable

    def __init__(self, answer: str):
        self.answer = answer

    def command(self, request: RunRequest) -> list[str]:
        script = f"import pathlib\nprint(pathlib.Path({str(CAPTURED)!r}).read_text())\npathlib.Path('answer.txt').write_text({self.answer!r})\n"
        return [sys.executable, "-c", script]

    def read_output(self, lines) -> ProgramOutput:
        return Codex().read_output(lines)

    def version(self) -> str:
        return "9.9.9"


def add_benchmark(root: Path, folder: str, code: str, runs_on: str) -> None:
    path = root / folder
    (path / "prompts").mkdir(parents=True)
    (path / "prompts" / "prompt1.txt").write_text("Write 2 + 2 into answer.txt.\n")
    (path / "check.py").write_text(CHECK)
    (path / "benchmark.yaml").write_text(
        f"code: {code}\ntitle: Add two numbers\nstatus: draft\nversion: 1\nservices: []\nruns_on: {runs_on}\n"
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "codes.yaml").write_text("stages: {stats: STAT, facilities: FAC}\nareas: {jax: JAX, coffea-casa: CASA}\n")
    (tmp_path / "rules.md").write_text("Never open a reference folder.\n")
    (tmp_path / "prices.yaml").write_text("models: {}\n")
    (tmp_path / "suite.yaml").write_text("version: 7\n")
    (tmp_path / "places").mkdir()
    (tmp_path / "places" / "local.yaml").write_text("text: You work on this machine.\n")
    add_benchmark(tmp_path, "common/stats/jax/1-add", "STAT_JAX_1", "[local]")
    add_benchmark(tmp_path, "cms/stats/jax/1-add", "CMS_STAT_JAX_1", "[local]")
    add_benchmark(tmp_path, "cms/facilities/coffea-casa/1-session", "CMS_FAC_CASA_1", "[coffea-casa]")
    return tmp_path


class TestList:
    def test_all_benchmarks_one_per_line(self, root, capsys):
        assert main(["--root", str(root), "list"]) == 0
        assert capsys.readouterr().out.splitlines() == [
            "CMS_FAC_CASA_1   draft  coffea-casa  Add two numbers",
            "CMS_STAT_JAX_1   draft  local        Add two numbers",
            "STAT_JAX_1       draft  local        Add two numbers",
        ]

    def test_pattern_and_place(self, root, capsys):
        assert main(["--root", str(root), "list", "CMS_*", "--place", "local"]) == 0
        assert capsys.readouterr().out.splitlines() == ["CMS_STAT_JAX_1   draft  local        Add two numbers"]


    def test_repository_without_benchmarks_lists_nothing(self, tmp_path, capsys):
        (tmp_path / "codes.yaml").write_text("stages: {}\nareas: {}\n")
        assert main(["--root", str(tmp_path), "list"]) == 0
        assert capsys.readouterr().out == ""

    def test_pattern_that_matches_nothing_ends_with_a_message(self, root):
        with pytest.raises(SystemExit, match="no benchmark matches 'CMS_NTUP_\\*'"):
            main(["--root", str(root), "list", "CMS_NTUP_*"])


class TestRun:
    def test_pattern_runs_every_match_and_repeats(self, root, capsys):
        code = main(
            ["--root", str(root), "run", "*STAT_*", "--program", "stand-in", "--model", "model-a", "--repeats", "2"],
            programs={"stand-in": StandIn("4")},
        )
        lines = capsys.readouterr().out.splitlines()
        assert code == 0
        assert len(lines) == 5
        assert [line.split()[1:] for line in lines[:4]] == [
            ["CMS_STAT_JAX_1", "local", "stand-in", "model-a", "passed"],
            ["CMS_STAT_JAX_1", "local", "stand-in", "model-a", "passed"],
            ["STAT_JAX_1", "local", "stand-in", "model-a", "passed"],
            ["STAT_JAX_1", "local", "stand-in", "model-a", "passed"],
        ]
        assert lines[4] == "4 runs: 4 passed"
        records = sorted((root / "runs").glob("*.json"))
        assert len(records) == 4
        assert {RunRecord.read(path).outcome for path in records} == {Outcome.PASSED}
        assert RunRecord.read(records[0]).program_version == "9.9.9"
        assert RunRecord.read(records[0]).suite_version == 7

    def test_failed_run_gives_exit_code_1(self, root, capsys):
        code = main(
            ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a"],
            programs={"stand-in": StandIn("5")},
        )
        lines = capsys.readouterr().out.splitlines()
        assert code == 1
        assert lines[0].split()[1:] == ["STAT_JAX_1", "local", "stand-in", "model-a", "failed_check"]
        assert lines[1] == "1 runs: 1 failed_check"

    def test_run_that_failed_but_was_close_says_so(self, root, capsys):
        code = main(
            ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a"],
            programs={"stand-in": StandIn("4.1")},
        )
        lines = capsys.readouterr().out.splitlines()
        assert code == 1
        assert lines[0].endswith("failed_check  [close]")
        assert lines[1] == "1 runs: 1 failed_check; 1 close without passing"

    def test_plan_file(self, root, capsys):
        plan = root / "plan.yaml"
        plan.write_text(
            "benchmarks: [all]\nplaces: [local]\nagents:\n  - {program: stand-in, model: model-a}\nskills: [true, false]\n"
        )
        code = main(["--root", str(root), "run", "--plan", str(plan)], programs={"stand-in": StandIn("4")})
        lines = capsys.readouterr().out.splitlines()
        assert code == 0
        # 2 benchmarks run locally, each with and without skills
        assert lines[-1] == "4 runs: 4 passed"
        assert sorted(RunRecord.read(path).skills for path in (root / "runs").glob("*.json")) == [False, False, True, True]

    def test_effort_asked_for_reaches_the_record(self, root, capsys):
        main(
            ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--effort", "low"],
            programs={"stand-in": StandIn("4")},
        )
        (path,) = (root / "runs").glob("*.json")
        assert RunRecord.read(path).effort_requested == "low"

    def test_run_with_mlflow_writes_each_run_to_the_store_while_it_runs(self, root, capsys):
        code = main(
            ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--mlflow"],
            programs={"stand-in": StandIn("4")},
        )
        lines = capsys.readouterr().out.splitlines()
        assert code == 0
        assert lines[1] == "1 runs: 1 passed"
        client = MlflowClient(tracking_uri=store_address(root / "mlflow"))
        (run,) = client.search_runs([client.get_experiment_by_name("STAT_JAX_1").experiment_id])
        assert (run.info.status, run.data.tags["outcome"]) == ("FINISHED", "passed")
        assert main(["--root", str(root), "mlflow"]) == 0
        assert capsys.readouterr().out.splitlines()[0] == f"0 records loaded into {root / 'mlflow'}"

    def test_mlflow_every_sets_the_seconds_between_two_looks_at_a_run(self, root, capsys, monkeypatch):
        looked_every = []

        def run_one_and_note(*args):
            (settings,) = (given for given in args if isinstance(given, RunSettings))
            looked_every.append(settings.watch_every_seconds)
            return run_one(*args)

        monkeypatch.setattr("agentic_benchmarks.cli.run_one", run_one_and_note)
        run = ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--mlflow"]
        assert main(run, programs={"stand-in": StandIn("4")}) == 0
        assert main([*run, "--mlflow-every", "0.5"], programs={"stand-in": StandIn("4")}) == 0
        assert looked_every == [2.0, 0.5]

    @pytest.mark.parametrize("seconds", ["0", "-1"])
    def test_mlflow_every_must_be_more_than_zero_seconds(self, root, seconds):
        with pytest.raises(SystemExit, match=f"--mlflow-every must be more than 0 seconds, got {seconds}"):
            main(
                ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--mlflow", "--mlflow-every", seconds],
                programs={"stand-in": StandIn("4")},
            )

    def test_mlflow_every_without_mlflow_is_refused(self, root):
        with pytest.raises(SystemExit, match="--mlflow-every needs --mlflow"):
            main(
                ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--mlflow-every", "5"],
                programs={"stand-in": StandIn("4")},
            )

    def test_run_goes_on_when_the_store_cannot_be_written(self, root, capsys):
        (root / "mlflow").write_text("a file where the store should be\n")
        code = main(
            ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--mlflow"],
            programs={"stand-in": StandIn("4")},
        )
        lines = capsys.readouterr().out.splitlines()
        assert code == 0
        assert lines[1] == "1 runs: 1 passed"
        assert lines[2] == f"not written to MLflow while running: FileExistsError: [Errno 17] File exists: '{root / 'mlflow'}'"

    def test_mlflow_loads_the_records_of_the_runs_folder_once(self, root, capsys):
        main(["--root", str(root), "run", "*STAT_*", "--program", "stand-in", "--model", "model-a"], programs={"stand-in": StandIn("4")})
        capsys.readouterr()
        assert main(["--root", str(root), "mlflow"]) == 0
        assert capsys.readouterr().out.splitlines()[0] == f"2 records loaded into {root / 'mlflow'}"
        assert main(["--root", str(root), "mlflow"]) == 0
        assert capsys.readouterr().out.splitlines()[0] == f"0 records loaded into {root / 'mlflow'}"

    def test_run_that_did_not_use_the_effort_it_asked_for_is_flagged(self, root, capsys):
        class UsedMedium(StandIn):
            def effort_used(self, lines) -> str:
                return "medium"

        code = main(
            ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--effort", "high"],
            programs={"stand-in": UsedMedium("4")},
        )
        lines = capsys.readouterr().out.splitlines()
        assert code == 0
        assert lines[0].endswith("passed  [asked for effort high, used medium]")
        assert lines[1] == "1 runs: 1 passed; 1 did not use the effort asked for"

    def test_run_that_used_the_effort_it_asked_for_is_not_flagged(self, root, capsys):
        class UsedHigh(StandIn):
            def effort_used(self, lines) -> str:
                return "high"

        main(
            ["--root", str(root), "run", "STAT_JAX_1", "--program", "stand-in", "--model", "model-a", "--effort", "high"],
            programs={"stand-in": UsedHigh("4")},
        )
        lines = capsys.readouterr().out.splitlines()
        assert lines[0].endswith("passed")
        assert lines[1] == "1 runs: 1 passed"

    def test_unknown_program_is_refused(self, root, capsys):
        with pytest.raises(SystemExit, match="unknown program 'nope'"):
            main(["--root", str(root), "run", "STAT_JAX_1", "--program", "nope", "--model", "model-a"], programs={})


class TestSelfCheck:
    def test_program_that_gives_everything_needed_passes(self, root, capsys):
        class UsedMedium(StandIn):
            def effort_used(self, lines) -> str:
                return "medium"

        code = main(["--root", str(root), "selfcheck", "--program", "stand-in", "--model", "model-a"], programs={"stand-in": UsedMedium("4")})
        assert code == 0
        assert capsys.readouterr().out.splitlines() == [
            "stand-in 9.9.9 with model-a",
            "ok        output can be read",
            "ok        final message: Files in the folder:",
            "ok        tool calls: 2",
            "ok        timing of tool calls: 2 of 2 have a start and a duration",
            "ok        tokens: 12158 input, 292 output, 22784 read from cache",
            "ok        effort used: medium",
            "absent    tokens of each request (not needed)",
            "absent    cost reported by the program (not needed)",
            "absent    model reported by the program (not needed)",
            "stand-in gives everything the suite needs",
        ]

    def test_program_that_does_not_say_its_effort_fails(self, root, capsys):
        code = main(["--root", str(root), "selfcheck", "--program", "stand-in", "--model", "model-a"], programs={"stand-in": StandIn("4")})
        lines = capsys.readouterr().out.splitlines()
        assert code == 1
        assert lines[6] == "MISSING   effort used"
        assert lines[-1] == "stand-in does not give: effort used"

    def test_program_whose_output_cannot_be_read_fails(self, root, capsys):
        class Garbled(StandIn):
            def command(self, request):
                return [sys.executable, "-c", "print('Not logged in')"]

        code = main(["--root", str(root), "selfcheck", "--program", "stand-in", "--model", "model-a"], programs={"stand-in": Garbled("4")})
        lines = capsys.readouterr().out.splitlines()
        assert code == 1
        assert lines[1] == "MISSING   output can be read: no JSON events in the output of codex: 'Not logged in'"
        assert lines[-1] == "stand-in does not give: output can be read"
