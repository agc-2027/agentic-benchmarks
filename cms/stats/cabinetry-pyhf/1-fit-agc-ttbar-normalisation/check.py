"""Compare the fitted ttbar normalisation in results.json of a run with the reference fit.

    python check.py --run <folder of the run>

The numbers that are checked, and their tolerances, are under `checked` in benchmark.yaml.
"""

from __future__ import annotations

import sys
from pathlib import Path

from agentic_benchmarks.checking import main

if __name__ == "__main__":
    sys.exit(main(benchmark=Path(__file__).parent, reference_file="reference/fit.json", results_file="results.json"))
