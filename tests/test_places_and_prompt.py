"""Unit tests for places and for putting a prompt together."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_benchmarks.catalogue import Benchmark
from agentic_benchmarks.places import Place, load_place
from agentic_benchmarks.prompt import PromptError, build_prompt

PLACE_FILE = """
text: |
  You reach the facility only through its gateway.
mcp_servers:
  cms-af: https://gateway.example.org/mcp/
values:
  dataset_lookup: the Rucio tools of the cms-af gateway
  data_prefix: root://data.example.org//store
"""


def make_benchmark(root: Path, question: str, runs_on: tuple[str, ...] = ("local", "unl")) -> Benchmark:
    folder = root / "cms" / "datasets" / "dataset-finder" / "1-find"
    (folder / "prompts").mkdir(parents=True)
    (folder / "prompts" / "prompt1.txt").write_text(question)
    return Benchmark(
        code="CMS_DATA_FINDER_1", title="t", status="draft", version=1, services=(), runs_on=runs_on, folder=folder
    )


class TestLoadPlace:
    def test_place_file_is_read(self, tmp_path: Path):
        (tmp_path / "places").mkdir()
        (tmp_path / "places" / "unl.yaml").write_text(PLACE_FILE)
        assert load_place(tmp_path, "unl") == Place(
            name="unl",
            text="You reach the facility only through its gateway.\n",
            mcp_servers={"cms-af": "https://gateway.example.org/mcp/"},
            values={
                "dataset_lookup": "the Rucio tools of the cms-af gateway",
                "data_prefix": "root://data.example.org//store",
            },
        )

    def test_place_without_servers_or_values(self, tmp_path: Path):
        (tmp_path / "places").mkdir()
        (tmp_path / "places" / "local.yaml").write_text("text: You work on this machine.\n")
        assert load_place(tmp_path, "local") == Place(name="local", text="You work on this machine.", mcp_servers={}, values={})


class TestBuildPrompt:
    RULES = "Never open a reference folder.\n"
    UNL = Place(
        name="unl",
        text="You reach the facility only through its gateway.\n",
        mcp_servers={},
        values={"dataset_lookup": "the Rucio tools of the cms-af gateway"},
    )

    def test_rules_then_place_then_question_with_values_filled_in(self, tmp_path: Path):
        benchmark = make_benchmark(tmp_path, "Find the datasets with {dataset_lookup}.\n")
        assert build_prompt(self.RULES, self.UNL, benchmark, "prompt1", "run-1") == (
            "# Rules\n\n"
            "Never open a reference folder.\n\n"
            "# Where you work\n\n"
            "You reach the facility only through its gateway.\n"
            "Work only in a folder called run-1.\n\n"
            "# Question\n\n"
            "Find the datasets with the Rucio tools of the cms-af gateway.\n"
        )

    def test_note_for_the_place_follows_the_question(self, tmp_path: Path):
        benchmark = make_benchmark(tmp_path, "Find the datasets.\n")
        (benchmark.folder / "places").mkdir()
        (benchmark.folder / "places" / "unl.md").write_text("Read inputs over xrootd.\n")
        prompt = build_prompt(self.RULES, self.UNL, benchmark, "prompt1", "run-1")
        assert prompt.endswith("# Question\n\nFind the datasets.\n\nRead inputs over xrootd.\n")

    def test_braces_that_are_not_placeholders_are_kept(self, tmp_path: Path):
        benchmark = make_benchmark(tmp_path, 'Save {"poi_val": 1.0} with {dataset_lookup}.\n')
        prompt = build_prompt(self.RULES, self.UNL, benchmark, "prompt1", "run-1")
        assert prompt.endswith('Save {"poi_val": 1.0} with the Rucio tools of the cms-af gateway.\n')

    def test_placeholder_the_place_cannot_fill_is_an_error(self, tmp_path: Path):
        benchmark = make_benchmark(tmp_path, "Read {data_prefix}/file.root.\n")
        with pytest.raises(PromptError, match="CMS_DATA_FINDER_1 needs 'data_prefix', which place 'unl' does not give"):
            build_prompt(self.RULES, self.UNL, benchmark, "prompt1", "run-1")

    def test_benchmark_that_does_not_run_at_the_place_is_an_error(self, tmp_path: Path):
        benchmark = make_benchmark(tmp_path, "Find the datasets.\n", runs_on=("local",))
        with pytest.raises(PromptError, match="CMS_DATA_FINDER_1 does not run at 'unl'"):
            build_prompt(self.RULES, self.UNL, benchmark, "prompt1", "run-1")

    def test_unknown_prompt_is_an_error(self, tmp_path: Path):
        benchmark = make_benchmark(tmp_path, "Find the datasets.\n")
        with pytest.raises(PromptError, match="CMS_DATA_FINDER_1 has no prompt 'prompt9'"):
            build_prompt(self.RULES, self.UNL, benchmark, "prompt9", "run-1")
