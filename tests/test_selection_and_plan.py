"""Unit tests for choosing benchmarks by pattern and for run plans."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_benchmarks.catalogue import Benchmark
from agentic_benchmarks.plan import PlannedRun, load_plan
from agentic_benchmarks.selection import SelectionError, select


def benchmark(code: str, runs_on: tuple[str, ...]) -> Benchmark:
    return Benchmark(code=code, title="t", status="draft", version=1, services=(), runs_on=runs_on, folder=Path(code))


PYHF = benchmark("CMS_STAT_PYHF_1", ("local",))
COMBINE = benchmark("CMS_STAT_COMBINE_1", ("local", "unl"))
CASA = benchmark("CMS_FAC_CASA_1", ("unl",))
TOY = benchmark("STAT_JAX_1", ("local",))
ALL = [CASA, COMBINE, PYHF, TOY]


class TestSelect:
    def test_one_code(self):
        assert select(ALL, ["CMS_STAT_PYHF_1"]) == [PYHF]

    def test_stage_of_one_experiment(self):
        assert select(ALL, ["CMS_STAT_*"]) == [COMBINE, PYHF]

    def test_stage_across_experiments(self):
        assert select(ALL, ["*STAT_*"]) == [COMBINE, PYHF, TOY]

    def test_all(self):
        assert select(ALL, ["all"]) == ALL

    def test_several_patterns_give_each_benchmark_once(self):
        assert select(ALL, ["CMS_STAT_*", "CMS_STAT_PYHF_1", "CMS_FAC_*"]) == [CASA, COMBINE, PYHF]

    def test_place_keeps_only_benchmarks_that_run_there(self):
        assert select(ALL, ["all"], place="unl") == [CASA, COMBINE]

    def test_all_of_nothing_is_nothing(self):
        assert select([], ["all"]) == []

    def test_pattern_that_matches_nothing_is_an_error(self):
        with pytest.raises(SelectionError, match="no benchmark matches 'CMS_NTUP_\\*'"):
            select(ALL, ["CMS_STAT_*", "CMS_NTUP_*"])


class TestLoadPlan:
    PLAN = """
benchmarks: ["CMS_STAT_*"]
places: [local, unl]
agents:
  - {program: claude-code, model: model-a, effort: high}
  - {program: opencode, model: provider/model-b}
skills: [true, false]
repeats: 2
"""

    def test_every_combination_that_can_run(self, tmp_path: Path):
        file = tmp_path / "plan.yaml"
        file.write_text(self.PLAN)
        runs = load_plan(file, ALL)
        # COMBINE runs at 2 places and PYHF at 1: 3 x 2 agents x 2 skills settings x 2 repeats
        assert len(runs) == 24
        assert runs[0] == PlannedRun(
            benchmark=COMBINE, place="local", program="claude-code", model="model-a", skills=True, effort="high", prompt="prompt1", repeat=1
        )
        assert runs[1] == PlannedRun(
            benchmark=COMBINE, place="local", program="claude-code", model="model-a", skills=True, effort="high", prompt="prompt1", repeat=2
        )
        assert runs[-1] == PlannedRun(
            benchmark=PYHF, place="local", program="opencode", model="provider/model-b", skills=False, effort=None, prompt="prompt1", repeat=2
        )
        assert {(run.benchmark.code, run.place) for run in runs} == {
            ("CMS_STAT_COMBINE_1", "local"),
            ("CMS_STAT_COMBINE_1", "unl"),
            ("CMS_STAT_PYHF_1", "local"),
        }

    def test_defaults_are_skills_on_one_repeat_first_prompt(self, tmp_path: Path):
        file = tmp_path / "plan.yaml"
        file.write_text("benchmarks: [STAT_JAX_1]\nplaces: [local]\nagents:\n  - {program: codex, model: model-c}\n")
        assert load_plan(file, ALL) == [
            PlannedRun(benchmark=TOY, place="local", program="codex", model="model-c", skills=True, effort=None, prompt="prompt1", repeat=1)
        ]
