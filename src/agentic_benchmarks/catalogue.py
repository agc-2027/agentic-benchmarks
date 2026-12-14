"""Find the benchmarks in the repository and work out their code names.

A benchmark is a folder with a benchmark.yaml, at
<experiment>/<stage>/<area>/<number>-<descriptive-name>/.
Its code name is EXPERIMENT_STAGE_AREA_NUMBER, with no experiment part under common/.
The codes of stages and areas come from codes.yaml at the root of the repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

COMMON = "common"
TEMPLATE = "_template"
LAYOUT = "<experiment>/<stage>/<area>/<number>-<name>"


class CatalogueError(Exception):
    """A benchmark folder does not follow the layout or the code name rule."""


@dataclass(frozen=True)
class Benchmark:
    code: str
    title: str
    status: str
    version: int
    services: tuple[str, ...]
    runs_on: tuple[str, ...]
    folder: Path


def code_for(folder: Path, root: Path, codes: dict[str, dict[str, str]]) -> str:
    """Code name of the benchmark in `folder`, read off its path below `root`."""
    parts = folder.relative_to(root).parts
    if len(parts) != 4:
        raise CatalogueError(f"{folder} must sit at {LAYOUT}")
    experiment, stage, area, name = parts
    if stage not in codes["stages"]:
        raise CatalogueError(f"{folder}: stage '{stage}' is not in codes.yaml")
    if area not in codes["areas"]:
        raise CatalogueError(f"{folder}: area '{area}' is not in codes.yaml")
    number = name.split("-", 1)[0]
    if not number.isdigit() or "-" not in name:
        raise CatalogueError(f"{folder} must be named <number>-<descriptive-name>")
    pieces = [codes["stages"][stage], codes["areas"][area], str(int(number))]
    if experiment != COMMON:
        pieces.insert(0, experiment.upper())
    return "_".join(pieces)


def discover(root: Path) -> list[Benchmark]:
    """All benchmarks below `root`, sorted by code name."""
    codes = yaml.safe_load((root / "codes.yaml").read_text())
    found: dict[str, Benchmark] = {}
    for file in sorted(root.rglob("benchmark.yaml")):
        folder = file.parent
        if TEMPLATE in folder.relative_to(root).parts:
            continue
        code = code_for(folder, root, codes)
        described = yaml.safe_load(file.read_text())
        if described["code"] != code:
            raise CatalogueError(f"{file} says {described['code']}, its path says {code}")
        if code in found:
            raise CatalogueError(f"{code} is used by two folders: {found[code].folder} and {folder}")
        found[code] = Benchmark(
            code=code,
            title=described["title"],
            status=described["status"],
            version=described["version"],
            services=tuple(described["services"]),
            runs_on=tuple(described["runs_on"]),
            folder=folder,
        )
    return [found[code] for code in sorted(found)]
