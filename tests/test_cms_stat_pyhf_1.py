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


TOLERANCE = {"poi_val": {"exact": "0.1 %", "close": "3 %"}, "poi_err": {"exact": "5 %", "close": "10 %"}}


class TestCmsStatPyhf1Check:
    def test_reference_values_are_exact(self, tmp_path):
        code, verdict = check(tmp_path, json.dumps(REFERENCE))
        assert code == 0
        assert (verdict["passed"], verdict["close"], verdict["tolerance"]) == (True, True, TOLERANCE)
        assert verdict["numbers"]["poi_val"] == {
            "got": 0.9590970748383565,
            "reference": 0.9590970748383565,
            "distance": 0.0,
            "relative_distance": 0.0,
            "exact": True,
            "close": True,
        }

    def test_answers_real_runs_gave_for_the_right_model_are_exact(self, tmp_path):
        # the uncertainty varies between runs of the same model: these three were seen
        for poi_err in (0.0888, 0.0897, 0.09102030733084521):
            code, verdict = check(tmp_path, json.dumps({"poi_val": 0.9591000287918561, "poi_err": poi_err}))
            assert (code, verdict["passed"]) == (0, True)

    def test_uncertainty_anywhere_in_the_spread_of_the_minimiser_is_exact(self, tmp_path):
        # 0.0930 is 4.3 % above the reference
        code, verdict = check(tmp_path, '{"poi_val": 0.9591, "poi_err": 0.0930}')
        assert (code, verdict["passed"]) == (0, True)

    def test_value_from_a_slightly_different_model_is_close_but_not_exact(self, tmp_path):
        # a real OpenCode run: 0.12 % below the reference
        code, verdict = check(tmp_path, '{"poi_val": 0.9579812931374138, "poi_err": 0.08881059520596563}')
        assert (code, verdict["passed"], verdict["close"]) == (1, False, True)
        assert verdict["numbers"]["poi_val"]["relative_distance"] == pytest.approx(0.0011633668)
        assert (verdict["numbers"]["poi_val"]["exact"], verdict["numbers"]["poi_err"]["exact"]) == (False, True)

    def test_value_five_percent_off_is_neither(self, tmp_path):
        code, verdict = check(tmp_path, '{"poi_val": 1.0071, "poi_err": 0.0892}')
        assert (code, verdict["passed"], verdict["close"]) == (1, False, False)

    def test_uncertainty_between_five_and_ten_percent_off_is_close_but_not_exact(self, tmp_path):
        # 0.0963 is 8 % above the reference
        code, verdict = check(tmp_path, '{"poi_val": 0.9591, "poi_err": 0.0963}')
        assert (code, verdict["passed"], verdict["close"]) == (1, False, True)

    def test_missing_results_file_fails_with_a_note(self, tmp_path):
        code, verdict = check(tmp_path, None)
        assert code == 1
        assert verdict == {"passed": False, "close": False, "tolerance": TOLERANCE, "note": "results.json not found in the run folder"}

    def test_results_without_numbers_fail_with_a_note(self, tmp_path):
        for results in ('{"poi_val": "0.96", "poi_err": 0.09}', '{"poi_val": 0.96}', "not json", '{"poi_val": NaN, "poi_err": 0.09}'):
            code, verdict = check(tmp_path, results)
            assert code == 1
            assert verdict == {
                "passed": False,
                "close": False,
                "tolerance": TOLERANCE,
                "note": "results.json does not hold a number for each of: poi_val, poi_err",
            }
