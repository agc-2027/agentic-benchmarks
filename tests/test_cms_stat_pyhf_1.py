"""Unit tests for the check of CMS_STAT_PYHF_1, run through its command line."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parents[1] / "cms" / "stats" / "cabinetry-pyhf" / "1-fit-agc-ttbar-normalisation" / "check.py"
REFERENCE = {"poi_val": 0.9590970748383565, "poi_err": 0.08922973495754355}


def check(run: Path, results: str | None) -> tuple[int, dict]:
    if results is not None:
        (run / "results.json").write_text(results)
    done = subprocess.run([sys.executable, str(CHECK), "--run", str(run)], capture_output=True, text=True)
    last_line = done.stdout.strip().splitlines()[-1]
    assert last_line.startswith("CHECK ")
    return done.returncode, json.loads(last_line.removeprefix("CHECK "))


class TestCmsStatPyhf1Check:
    def test_reference_values_pass(self, tmp_path):
        code, verdict = check(tmp_path, json.dumps(REFERENCE))
        assert code == 0
        assert verdict == {"passed": True, "reference": REFERENCE, **REFERENCE}

    def test_values_inside_the_tolerance_pass(self, tmp_path):
        code, verdict = check(tmp_path, '{"poi_val": 0.966, "poi_err": 0.082}')
        assert (code, verdict["passed"]) == (0, True)

    def test_value_outside_the_tolerance_fails(self, tmp_path):
        code, verdict = check(tmp_path, '{"poi_val": 0.975, "poi_err": 0.0892}')
        assert code == 1
        assert verdict == {"passed": False, "reference": REFERENCE, "poi_val": 0.975, "poi_err": 0.0892}

    def test_uncertainty_outside_the_tolerance_fails(self, tmp_path):
        code, verdict = check(tmp_path, '{"poi_val": 0.9591, "poi_err": 0.12}')
        assert (code, verdict["passed"]) == (1, False)

    def test_missing_results_file_fails_with_a_note(self, tmp_path):
        code, verdict = check(tmp_path, None)
        assert code == 1
        assert verdict == {"passed": False, "reference": REFERENCE, "note": "results.json not found in the run folder"}

    def test_results_without_numbers_fail_with_a_note(self, tmp_path):
        for results in ('{"poi_val": "0.96", "poi_err": 0.09}', '{"poi_val": 0.96}', "not json", '{"poi_val": NaN, "poi_err": 0.09}'):
            code, verdict = check(tmp_path, results)
            assert code == 1
            assert verdict == {
                "passed": False,
                "reference": REFERENCE,
                "note": "results.json does not hold two numbers, poi_val and poi_err",
            }
