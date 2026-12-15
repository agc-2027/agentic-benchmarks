"""Check that a benchmark whose results could change has a higher version.

Results of a benchmark are compared only within one version. So a change to anything that
decides a result must raise `version` in benchmark.yaml:

    prompts/      what the agent is asked
    inputs/       what it starts from
    reference/    the known answer
    check.py      how the answer is judged
    places/       the benchmark's own notes for a place
    checked       in benchmark.yaml: the numbers that are judged, and their tolerances

The README of a benchmark, and its title, status and services, do not.
The check compares the files as they are now with a base commit, such as the main branch.
A benchmark that the base does not have needs nothing.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from agentic_benchmarks.catalogue import TEMPLATE

DESCRIPTION = "benchmark.yaml"
DECIDES_A_RESULT = ("prompts/", "inputs/", "reference/", "places/", "check.py")
DECIDES_A_RESULT_IN_DESCRIPTION = ("checked",)


def changed_without_new_version(root: Path, base: str) -> list[str]:
    """One line for every change since `base` that decides a result of a benchmark whose version did not go up."""
    found: list[str] = []
    for changed in _git(root, "diff", "--name-only", f"{base}...HEAD").splitlines():
        benchmark = _benchmark_of(root, changed)
        if benchmark is None:
            continue
        before = _description_at(root, base, benchmark)
        if before is None:
            continue  # the base does not have this benchmark
        now = yaml.safe_load((root / benchmark / DESCRIPTION).read_text())
        inside = changed.removeprefix(f"{benchmark}/")
        if inside == DESCRIPTION:
            changed_keys = [key for key in DECIDES_A_RESULT_IN_DESCRIPTION if before.get(key) != now.get(key)]
            what = [f"{key} in {DESCRIPTION}" for key in changed_keys]
        else:
            what = [inside] if inside.startswith(DECIDES_A_RESULT) else []
        if now["version"] > before["version"]:
            continue
        same = now["version"] == before["version"]
        state = f"version is still {now['version']}" if same else f"version went from {before['version']} to {now['version']}"
        found += [f"{benchmark}: {item} changed, {state}" for item in what]
    return sorted(set(found))


def _benchmark_of(root: Path, changed: str) -> str | None:
    """The folder of the benchmark that the file `changed` belongs to, None when it belongs to none."""
    if TEMPLATE in Path(changed).parts:
        return None
    for folder in Path(changed).parents:
        if (root / folder / DESCRIPTION).is_file():
            return folder.as_posix()
    return None


def _description_at(root: Path, commit: str, benchmark: str) -> dict | None:
    """The benchmark.yaml of `benchmark` at `commit`, None when it is not there."""
    shown = subprocess.run(
        ["git", "show", f"{commit}:{benchmark}/{DESCRIPTION}"], cwd=root, capture_output=True, text=True
    )
    return yaml.safe_load(shown.stdout) if shown.returncode == 0 else None


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True, check=True).stdout
