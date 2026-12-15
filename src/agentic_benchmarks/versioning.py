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

Some files decide the results of every benchmark at once: the rules, the places, how the
prompt is put together, and how numbers are compared. A change to one of them must raise
the version of the suite, in suite.yaml. Every run record keeps that version.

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
SUITE_FILE = "suite.yaml"
DECIDES_EVERY_RESULT = ("rules.md", "places/", "src/agentic_benchmarks/prompt.py", "src/agentic_benchmarks/checking.py")


def suite_version(root: Path) -> int:
    """The version of what every benchmark shares, from suite.yaml."""
    return yaml.safe_load((root / SUITE_FILE).read_text())["version"]


def changed_without_new_version(root: Path, base: str) -> list[str]:
    """One line for every change since `base` that decides a result while the version it belongs to did not go up."""
    found: list[str] = []
    for changed in _git(root, "diff", "--name-only", f"{base}...HEAD").splitlines():
        if changed.startswith(DECIDES_EVERY_RESULT):
            name, file, version = "suite", SUITE_FILE, f"version in {SUITE_FILE}"
            before = _yaml_at(root, base, file)
            what = [changed]
        else:
            benchmark = _benchmark_of(root, changed)
            if benchmark is None:
                continue
            name, file, version = benchmark, f"{benchmark}/{DESCRIPTION}", "version"
            before = _yaml_at(root, base, file)
            what = [] if before is None else _decides_a_result(changed.removeprefix(f"{benchmark}/"), before, root / file)
        if before is None:
            continue  # the base does not have this benchmark, or has no suite version
        now = yaml.safe_load((root / file).read_text())
        if now["version"] > before["version"]:
            continue
        same = now["version"] == before["version"]
        state = f"is still {now['version']}" if same else f"went from {before['version']} to {now['version']}"
        found += [f"{name}: {item} changed, {version} {state}" for item in what]
    return sorted(set(found))


def _decides_a_result(inside: str, before: dict, description: Path) -> list[str]:
    """What the change to the file `inside` a benchmark changed that decides a result."""
    if inside == DESCRIPTION:
        now = yaml.safe_load(description.read_text())
        return [f"{key} in {DESCRIPTION}" for key in DECIDES_A_RESULT_IN_DESCRIPTION if before.get(key) != now.get(key)]
    return [inside] if inside.startswith(DECIDES_A_RESULT) else []


def _benchmark_of(root: Path, changed: str) -> str | None:
    """The folder of the benchmark that the file `changed` belongs to, None when it belongs to none."""
    if TEMPLATE in Path(changed).parts:
        return None
    for folder in Path(changed).parents:
        if (root / folder / DESCRIPTION).is_file():
            return folder.as_posix()
    return None


def _yaml_at(root: Path, commit: str, file: str) -> dict | None:
    """The content of the YAML file `file` at `commit`, None when it is not there."""
    shown = subprocess.run(["git", "show", f"{commit}:{file}"], cwd=root, capture_output=True, text=True)
    return yaml.safe_load(shown.stdout) if shown.returncode == 0 else None


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True, check=True).stdout
