"""Compare the numbers of an answer with a reference. Every benchmark that checks numbers uses this.

A benchmark lists the numbers it checks under `checked` in its benchmark.yaml. Only those
are judged. Each has two tolerances, as a fraction of the reference:

    exact   the answer is the reference, up to what cannot be reproduced
    close   the answer is a reasonable one that differs in a detail

Every number has the same two unless the benchmark sets another one for it:

    checked:
      poi_val: {}                          exact 0.1 %, close 3 %
      poi_err: {exact: 5 %, close: 10 %}   with the reason next to it

A run is exact when every checked number is exact, and close when every one is at least
close. The outcome of a run follows exact. The verdict also gives the distance of each
number from the reference, so that another tolerance can be applied to a run afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

EXACT = "0.1 %"
CLOSE = "3 %"


class CheckingError(Exception):
    """The benchmark's description of what to check cannot be used."""


@dataclass(frozen=True)
class Checked:
    """One number a benchmark checks, with its tolerances as fractions of the reference."""

    name: str
    exact: float
    close: float


def tolerance_fraction(written: object) -> float:
    """A tolerance written as a percentage, like '3 %', as a fraction."""
    if not isinstance(written, str) or not written.strip().endswith("%"):
        raise CheckingError(f"a tolerance is written as a percentage, like '3 %', not {written!r}")
    try:
        return float(written.strip().removesuffix("%")) / 100
    except ValueError as error:
        raise CheckingError(f"a tolerance is written as a percentage, like '3 %', not {written!r}") from error


def load_checked(benchmark: Path) -> list[Checked]:
    """The numbers the benchmark in folder `benchmark` checks, in the order it lists them."""
    listed = yaml.safe_load((benchmark / "benchmark.yaml").read_text()).get("checked")
    if not listed:
        raise CheckingError("benchmark.yaml lists no numbers under 'checked'")
    checked = []
    for name, tolerances in listed.items():
        written = {"exact": EXACT, "close": CLOSE, **(tolerances or {})}
        number = Checked(name, tolerance_fraction(written["exact"]), tolerance_fraction(written["close"]))
        if number.exact > number.close:
            raise CheckingError(f"{name}: exact ({written['exact']}) is looser than close ({written['close']})")
        checked.append(number)
    return checked


def judge(got: dict, reference: dict, checked: list[Checked]) -> dict:
    """The verdict on the numbers in `got`, which must hold a number for every checked name."""
    numbers = {}
    for number in checked:
        expected = reference[number.name]
        if expected == 0:
            raise CheckingError(f"{number.name}: the reference is 0, so a tolerance in percent cannot be applied")
        distance = abs(got[number.name] - expected)
        relative = distance / abs(expected)
        numbers[number.name] = {
            "got": got[number.name],
            "reference": expected,
            "distance": distance,
            "relative_distance": relative,
            "exact": relative <= number.exact,
            "close": relative <= number.close,
        }
    return {
        "passed": all(entry["exact"] for entry in numbers.values()),
        "close": all(entry["close"] for entry in numbers.values()),
        "numbers": numbers,
        "tolerance": _written(checked),
    }


def check_numbers(benchmark: Path, reference_file: str, run: Path, results_file: str) -> dict:
    """The verdict on the JSON file `results_file` of a run, against `reference_file` of the benchmark."""
    checked = load_checked(benchmark)
    names = [number.name for number in checked]
    failed = {"passed": False, "close": False, "tolerance": _written(checked)}
    results = run / results_file
    if not results.exists():
        return {**failed, "note": f"{results_file} not found in the run folder"}
    try:
        got = json.loads(results.read_text())
    except json.JSONDecodeError:
        got = None
    if not isinstance(got, dict) or not all(_is_number(got.get(name)) for name in names):
        return {**failed, "note": f"{results_file} does not hold a number for each of: {', '.join(names)}"}
    reference = json.loads((benchmark / reference_file).read_text())
    return judge(got, reference, checked)


def main(benchmark: Path, reference_file: str, results_file: str, argv: list[str] | None = None) -> int:
    """The command line of a benchmark's check.py: print the CHECK line, and exit with 0 when the run is exact."""
    parser = argparse.ArgumentParser(description=f"Compare {results_file} of a run with {reference_file} of the benchmark.")
    parser.add_argument("--run", required=True, type=Path, help="folder of the run")
    args = parser.parse_args(argv)
    verdict = check_numbers(benchmark, reference_file, args.run, results_file)
    print("CHECK " + json.dumps(verdict))
    return 0 if verdict["passed"] else 1


def _written(checked: list[Checked]) -> dict:
    return {number.name: {"exact": _percent(number.exact), "close": _percent(number.close)} for number in checked}


def _percent(fraction: float) -> str:
    return f"{fraction * 100:g} %"


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
