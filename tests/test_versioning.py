"""Integration tests for the check that a changed benchmark raised its version, on real git repositories."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentic_benchmarks.cli import main
from agentic_benchmarks.versioning import changed_without_new_version, suite_version

BENCHMARK = "cms/stats/jax/1-fit"
OTHER = "common/stats/jax/1-toy"
SHARED = ("rules.md", "places/local.yaml", "src/agentic_benchmarks/prompt.py", "src/agentic_benchmarks/checking.py")


def git(root: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *arguments], cwd=root, check=True, capture_output=True
    )


def write_benchmark(root: Path, folder: str, version: int, checked: str = "{value: {}}") -> None:
    path = root / folder
    (path / "prompts").mkdir(parents=True, exist_ok=True)
    (path / "reference").mkdir(exist_ok=True)
    (path / "inputs").mkdir(exist_ok=True)
    (path / "benchmark.yaml").write_text(f"code: X\ntitle: A title\nstatus: draft\nversion: {version}\nchecked: {checked}\n")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A repository whose branch `main` has two benchmarks at version 1, with a branch `work` checked out."""
    git(tmp_path, "init", "-q", "-b", "main")
    for folder in (BENCHMARK, OTHER):
        write_benchmark(tmp_path, folder, version=1)
        (tmp_path / folder / "prompts" / "prompt1.txt").write_text("Fit the model.\n")
        (tmp_path / folder / "reference" / "answer.json").write_text('{"value": 2.0}\n')
        (tmp_path / folder / "inputs" / "data.txt").write_text("7\n")
        (tmp_path / folder / "check.py").write_text("print('CHECK {}')\n")
        (tmp_path / folder / "README.md").write_text("# A benchmark\n")
    for shared in SHARED:
        (tmp_path / shared).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / shared).write_text("as on main\n")
    (tmp_path / "suite.yaml").write_text("version: 3\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "two benchmarks")
    git(tmp_path, "checkout", "-q", "-b", "work")
    return tmp_path


def commit(root: Path) -> None:
    git(root, "add", "-A", ".")
    git(root, "commit", "-q", "-m", "a change")


class TestChangedWithoutNewVersion:
    def test_nothing_changed(self, repository):
        assert changed_without_new_version(repository, "main") == []

    @pytest.mark.parametrize(
        "file",
        ["prompts/prompt1.txt", "reference/answer.json", "inputs/data.txt", "check.py"],
    )
    def test_file_that_decides_a_result_changed_at_the_same_version(self, repository, file):
        (repository / BENCHMARK / file).write_text("something else\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == [f"{BENCHMARK}: {file} changed, version is still 1"]

    def test_same_change_with_a_higher_version_is_fine(self, repository):
        (repository / BENCHMARK / "prompts" / "prompt1.txt").write_text("Fit the model, carefully.\n")
        write_benchmark(repository, BENCHMARK, version=2)
        commit(repository)
        assert changed_without_new_version(repository, "main") == []

    def test_new_wording_of_the_question_counts(self, repository):
        (repository / BENCHMARK / "prompts" / "prompt2.txt").write_text("Fit it.\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == [f"{BENCHMARK}: prompts/prompt2.txt changed, version is still 1"]

    def test_checked_numbers_changed_at_the_same_version(self, repository):
        write_benchmark(repository, BENCHMARK, version=1, checked="{value: {close: 10 %}}")
        commit(repository)
        assert changed_without_new_version(repository, "main") == [f"{BENCHMARK}: checked in benchmark.yaml changed, version is still 1"]

    def test_lower_version_is_not_a_new_version(self, repository):
        write_benchmark(repository, BENCHMARK, version=2)
        commit(repository)
        git(repository, "checkout", "-q", "main")
        git(repository, "merge", "-q", "work")
        git(repository, "checkout", "-q", "-b", "later")
        (repository / BENCHMARK / "check.py").write_text("print('CHECK {\"passed\": true}')\n")
        write_benchmark(repository, BENCHMARK, version=1)
        commit(repository)
        assert changed_without_new_version(repository, "main") == [f"{BENCHMARK}: check.py changed, version went from 2 to 1"]

    def test_readme_title_and_status_do_not_need_a_new_version(self, repository):
        (repository / BENCHMARK / "README.md").write_text("# A benchmark, described better\n")
        text = (repository / BENCHMARK / "benchmark.yaml").read_text()
        (repository / BENCHMARK / "benchmark.yaml").write_text(text.replace("A title", "Another title").replace("draft", "validated"))
        commit(repository)
        assert changed_without_new_version(repository, "main") == []

    def test_new_benchmark_needs_nothing(self, repository):
        write_benchmark(repository, "cms/stats/jax/2-limit", version=1)
        (repository / "cms/stats/jax/2-limit/prompts/prompt1.txt").write_text("Set a limit.\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == []

    def test_only_the_changed_benchmark_is_named_and_each_file_once(self, repository):
        (repository / BENCHMARK / "prompts" / "prompt1.txt").write_text("a\n")
        (repository / BENCHMARK / "check.py").write_text("b\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == [
            f"{BENCHMARK}: check.py changed, version is still 1",
            f"{BENCHMARK}: prompts/prompt1.txt changed, version is still 1",
        ]

    def test_template_is_not_a_benchmark(self, repository):
        git(repository, "checkout", "-q", "main")
        write_benchmark(repository, "_template", version=1)
        (repository / "_template" / "check.py").write_text("a\n")
        commit(repository)
        git(repository, "checkout", "-q", "-b", "template-work")
        (repository / "_template" / "check.py").write_text("b\n")
        write_benchmark(repository, "_template", version=1, checked="{result: {}}")
        commit(repository)
        assert changed_without_new_version(repository, "main") == []

    def test_file_that_decides_no_result_is_not_this_check_s_business(self, repository):
        (repository / "README.md").write_text("About the suite.\n")
        (repository / "src/agentic_benchmarks/tracking.py").write_text("something\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == []


class TestSuiteVersion:
    def test_suite_version_is_read_from_its_file(self, repository):
        assert suite_version(repository) == 3

    @pytest.mark.parametrize("file", SHARED)
    def test_shared_file_that_decides_results_changed_at_the_same_suite_version(self, repository, file):
        (repository / file).write_text("something else\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == [f"suite: {file} changed, version in suite.yaml is still 3"]

    def test_new_place_counts(self, repository):
        (repository / "places/coffea-casa.yaml").write_text("text: a facility\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == [
            "suite: places/coffea-casa.yaml changed, version in suite.yaml is still 3"
        ]

    def test_same_change_with_a_higher_suite_version_is_fine(self, repository):
        (repository / "rules.md").write_text("New rules.\n")
        (repository / "suite.yaml").write_text("version: 4\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == []

    def test_lower_suite_version_is_not_a_new_version(self, repository):
        (repository / "rules.md").write_text("New rules.\n")
        (repository / "suite.yaml").write_text("version: 2\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == ["suite: rules.md changed, version in suite.yaml went from 3 to 2"]

    def test_higher_suite_version_does_not_stand_in_for_a_benchmark_s(self, repository):
        (repository / BENCHMARK / "check.py").write_text("b\n")
        (repository / "suite.yaml").write_text("version: 4\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == [f"{BENCHMARK}: check.py changed, version is still 1"]

    def test_base_without_a_suite_version_needs_nothing(self, repository):
        git(repository, "checkout", "-q", "main")
        git(repository, "rm", "-q", "suite.yaml")
        git(repository, "commit", "-q", "-m", "no suite version")
        git(repository, "checkout", "-q", "-b", "first")
        (repository / "rules.md").write_text("New rules.\n")
        (repository / "suite.yaml").write_text("version: 1\n")
        commit(repository)
        assert changed_without_new_version(repository, "main") == []


class TestVersionsCommand:
    def test_command_names_the_benchmarks_and_fails(self, repository, capsys):
        (repository / BENCHMARK / "check.py").write_text("b\n")
        commit(repository)
        assert main(["--root", str(repository), "versions", "--base", "main"]) == 1
        assert capsys.readouterr().out.splitlines() == [
            f"{BENCHMARK}: check.py changed, version is still 1",
            "1 change needs a higher version",
        ]

    def test_command_passes_when_versions_are_in_order(self, repository, capsys):
        (repository / BENCHMARK / "README.md").write_text("# Better\n")
        commit(repository)
        assert main(["--root", str(repository), "versions", "--base", "main"]) == 0
        assert capsys.readouterr().out.splitlines() == ["every change that decides a result came with a higher version"]
