"""Compare the fitted ttbar normalisation in results.json of a run with the reference fit.

    python check.py --run <folder of the run>

The tolerance is in benchmark.yaml, one number for the value and one for its uncertainty.
The histograms are fixed, so the fit has no randomness; what moves between correct answers
is the minimiser, and reference/README.md says by how much.
The verdict gives the distance of each number from the reference, so that another
tolerance can be applied to a run afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

BENCHMARK = Path(__file__).parent
RESULTS = "results.json"
NUMBERS = ("poi_val", "poi_err")


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="folder of the run")
    args = parser.parse_args()

    stored = json.loads((BENCHMARK / "reference" / "fit.json").read_text())
    reference = {name: stored[name] for name in NUMBERS}
    tolerance = yaml.safe_load((BENCHMARK / "benchmark.yaml").read_text())["tolerance"]
    verdict: dict = {"passed": False, "reference": reference, "tolerance": tolerance}
    results = args.run / RESULTS
    if not results.exists():
        verdict["note"] = f"{RESULTS} not found in the run folder"
    else:
        try:
            got = json.loads(results.read_text())
        except json.JSONDecodeError:
            got = None
        if not isinstance(got, dict) or not all(is_number(got.get(name)) for name in NUMBERS):
            verdict["note"] = f"{RESULTS} does not hold two numbers, poi_val and poi_err"
        else:
            distance = {name: abs(got[name] - reference[name]) for name in NUMBERS}
            verdict.update({name: got[name] for name in NUMBERS})
            verdict["distance"] = distance
            verdict["passed"] = all(distance[name] <= tolerance[name] for name in NUMBERS)
    print("CHECK " + json.dumps(verdict))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
