"""Unit tests for the check of CMS_STAT_PYHF_1, run through its command line."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parents[1] / "cms" / "stats" / "cabinetry-pyhf" / "1-fit-agc-ttbar-normalisation" / "check.py"
REFERENCE = {"poi_val": 0.9590970748383565, "poi_err": 0.08922973495754355}


def check(run: Path, results: str | None) -> tuple[int, dict]:
    if results is not None:
        (run / "results.json").write_text(results)
    done = subprocess.run([sys.executable, str(CHECK), "--run", str(run)], capture_output=True, text=True)
    last_line = done.stdout.strip().splitlines()[-1]
    assert last_line.startswith("CHECK ")
    return done.returncode, json.loads(last_line.removeprefix("CHECK "))


TOLERANCE = {"poi_val": 0.001, "poi_err": 0.01}


class TestCmsStatPyhf1Check:
    def test_reference_values_pass_at_no_distance(self, tmp_path):
        code, verdict = check(tmp_path, json.dumps(REFERENCE))
        assert code == 0
        assert verdict == {
            "passed": True,
            "reference": REFERENCE,
            "tolerance": TOLERANCE,
            **REFERENCE,
            "distance": {"poi_val": 0.0, "poi_err": 0.0},
        }

    def test_distance_from_the_reference_is_reported(self, tmp_path):
        code, verdict = check(tmp_path, '{"poi_val": 0.9596, "poi_err": 0.0932}')
        assert (code, verdict["passed"]) == (0, True)
        # 0.9596 - 0.9590970748383565 and 0.0932 - 0.08922973495754355
        assert verdict["distance"]["poi_val"] == pytest.approx(0.0005029251616435)
        assert verdict["distance"]["poi_err"] == pytest.approx(0.0039702650424565)

    def test_value_outside_its_tolerance_fails(self, tmp_path):
        # 0.0056 from the reference, as a real Codex run once was: inside 0.01, outside 0.001
        code, verdict = check(tmp_path, '{"poi_val": 0.9535, "poi_err": 0.0892}')
        assert (code, verdict["passed"]) == (1, False)
        assert verdict["distance"]["poi_val"] == pytest.approx(0.0055970748383565)

    def test_uncertainty_outside_its_tolerance_fails(self, tmp_path):
        code, verdict = check(tmp_path, '{"poi_val": 0.9591, "poi_err": 0.12}')
        assert (code, verdict["passed"]) == (1, False)

    def test_uncertainty_anywhere_in_the_spread_of_the_minimiser_passes(self, tmp_path):
        for poi_err in (0.0892, 0.0910, 0.0930):
            code, verdict = check(tmp_path, json.dumps({"poi_val": 0.9591, "poi_err": poi_err}))
            assert (code, verdict["passed"]) == (0, True)

    def test_missing_results_file_fails_with_a_note(self, tmp_path):
        code, verdict = check(tmp_path, None)
        assert code == 1
        assert verdict == {
            "passed": False,
            "reference": REFERENCE,
            "tolerance": TOLERANCE,
            "note": "results.json not found in the run folder",
        }

    def test_results_without_numbers_fail_with_a_note(self, tmp_path):
        for results in ('{"poi_val": "0.96", "poi_err": 0.09}', '{"poi_val": 0.96}', "not json", '{"poi_val": NaN, "poi_err": 0.09}'):
            code, verdict = check(tmp_path, results)
            assert code == 1
            assert verdict == {
                "passed": False,
                "reference": REFERENCE,
                "tolerance": TOLERANCE,
                "note": "results.json does not hold two numbers, poi_val and poi_err",
            }
