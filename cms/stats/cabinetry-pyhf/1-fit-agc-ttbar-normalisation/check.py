"""Compare the fitted ttbar normalisation in results.json of a run with the reference fit.

    python check.py --run <folder of the run>

The histograms are fixed, so the fit has no randomness. The tolerance allows for the
minimiser: for the same model, Minuit's uncertainty on the parameter of interest lies
between 0.0892 and 0.0930, depending on its strategy and on the order of the parameters.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REFERENCE = Path(__file__).parent / "reference" / "fit.json"
RESULTS = "results.json"
TOLERANCE = 0.01  # on poi_val and on poi_err, in units of the predicted ttbar cross section


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="folder of the run")
    args = parser.parse_args()

    reference = json.loads(REFERENCE.read_text())
    verdict: dict = {"passed": False, "reference": {"poi_val": reference["poi_val"], "poi_err": reference["poi_err"]}}
    results = args.run / RESULTS
    if not results.exists():
        verdict["note"] = f"{RESULTS} not found in the run folder"
    else:
        try:
            got = json.loads(results.read_text())
        except json.JSONDecodeError:
            got = None
        if not isinstance(got, dict) or not is_number(got.get("poi_val")) or not is_number(got.get("poi_err")):
            verdict["note"] = f"{RESULTS} does not hold two numbers, poi_val and poi_err"
        else:
            verdict["poi_val"] = got["poi_val"]
            verdict["poi_err"] = got["poi_err"]
            verdict["passed"] = (
                abs(got["poi_val"] - reference["poi_val"]) <= TOLERANCE
                and abs(got["poi_err"] - reference["poi_err"]) <= TOLERANCE
            )
    print("CHECK " + json.dumps(verdict))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
