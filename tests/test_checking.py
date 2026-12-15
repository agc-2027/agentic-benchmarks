"""Unit tests for the shared comparison of an answer's numbers with a reference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_benchmarks.checking import Checked, CheckingError, check_numbers, judge, load_checked, main, tolerance_fraction

DEFAULTS = Checked(name="value", exact=0.001, close=0.03)


class TestToleranceFraction:
    def test_percentage_is_read_as_a_fraction(self):
        assert tolerance_fraction("5 %") == pytest.approx(0.05)
        assert tolerance_fraction("0.1%") == pytest.approx(0.001)

    def test_anything_without_a_percent_sign_is_refused(self):
        for written in ("0.05", 0.05, "5 percent"):
            with pytest.raises(CheckingError, match="a tolerance is written as a percentage, like '3 %'"):
                tolerance_fraction(written)


class TestLoadChecked:
    def test_number_without_tolerances_gets_the_defaults(self, tmp_path: Path):
        (tmp_path / "benchmark.yaml").write_text("checked:\n  poi_val: {}\n  poi_err: {exact: 5 %, close: 10 %}\n")
        assert load_checked(tmp_path) == [
            Checked(name="poi_val", exact=0.001, close=0.03),
            Checked(name="poi_err", exact=0.05, close=0.10),
        ]

    def test_one_tolerance_can_be_set_alone(self, tmp_path: Path):
        (tmp_path / "benchmark.yaml").write_text("checked:\n  poi_err: {close: 10 %}\n")
        assert load_checked(tmp_path) == [Checked(name="poi_err", exact=0.001, close=0.10)]

    def test_benchmark_that_checks_nothing_is_refused(self, tmp_path: Path):
        (tmp_path / "benchmark.yaml").write_text("code: STAT_JAX_1\n")
        with pytest.raises(CheckingError, match="benchmark.yaml lists no numbers under 'checked'"):
            load_checked(tmp_path)

    def test_exact_looser_than_close_is_refused(self, tmp_path: Path):
        (tmp_path / "benchmark.yaml").write_text("checked:\n  poi_err: {exact: 5 %}\n")
        with pytest.raises(CheckingError, match="poi_err: exact \\(5 %\\) is looser than close \\(3 %\\)"):
            load_checked(tmp_path)


class TestJudge:
    def test_number_at_the_reference_is_exact_and_close(self):
        verdict = judge({"value": 2.0}, {"value": 2.0}, [DEFAULTS])
        assert verdict == {
            "passed": True,
            "close": True,
            "numbers": {
                "value": {"got": 2.0, "reference": 2.0, "distance": 0.0, "relative_distance": 0.0, "exact": True, "close": True}
            },
            "tolerance": {"value": {"exact": "0.1 %", "close": "3 %"}},
        }

    def test_number_within_three_percent_is_close_but_not_exact(self):
        # 2.04 is 2 % above 2.0
        verdict = judge({"value": 2.04}, {"value": 2.0}, [DEFAULTS])
        assert (verdict["passed"], verdict["close"]) == (False, True)
        assert verdict["numbers"]["value"]["distance"] == pytest.approx(0.04)
        assert verdict["numbers"]["value"]["relative_distance"] == pytest.approx(0.02)

    def test_number_beyond_three_percent_is_neither(self):
        # 2.1 is 5 % above 2.0
        verdict = judge({"value": 2.1}, {"value": 2.0}, [DEFAULTS])
        assert (verdict["passed"], verdict["close"]) == (False, False)

    def test_number_just_inside_a_tenth_of_a_percent_is_exact(self):
        # 2.0018 is 0.09 % above 2.0, 2.0022 is 0.11 % above
        assert judge({"value": 2.0018}, {"value": 2.0}, [DEFAULTS])["passed"] is True
        assert judge({"value": 2.0022}, {"value": 2.0}, [DEFAULTS])["passed"] is False

    def test_every_number_must_be_exact_for_the_run_to_be_exact(self):
        checked = [DEFAULTS, Checked(name="error", exact=0.05, close=0.10)]
        # the value is exact; the error is 8 % off: close for it, not exact
        verdict = judge({"value": 2.0, "error": 0.54}, {"value": 2.0, "error": 0.5}, checked)
        assert (verdict["passed"], verdict["close"]) == (False, True)
        assert (verdict["numbers"]["value"]["exact"], verdict["numbers"]["error"]["exact"]) == (True, False)

    def test_negative_reference_is_compared_by_its_size(self):
        # -2.04 is 2 % from -2.0
        verdict = judge({"value": -2.04}, {"value": -2.0}, [DEFAULTS])
        assert verdict["numbers"]["value"]["relative_distance"] == pytest.approx(0.02)

    def test_reference_of_zero_cannot_be_judged_in_percent(self):
        with pytest.raises(CheckingError, match="value: the reference is 0, so a tolerance in percent cannot be applied"):
            judge({"value": 0.1}, {"value": 0.0}, [DEFAULTS])


class TestCheckNumbers:
    def benchmark(self, tmp_path: Path) -> Path:
        folder = tmp_path / "benchmark"
        (folder / "reference").mkdir(parents=True)
        (folder / "benchmark.yaml").write_text("checked:\n  value: {}\n")
        (folder / "reference" / "answer.json").write_text('{"value": 2.0, "note": "not a checked number"}')
        return folder

    def run(self, tmp_path: Path, results: str | None) -> Path:
        folder = tmp_path / "run"
        folder.mkdir()
        if results is not None:
            (folder / "results.json").write_text(results)
        return folder

    def test_results_are_read_and_judged(self, tmp_path):
        verdict = check_numbers(self.benchmark(tmp_path), "reference/answer.json", self.run(tmp_path, '{"value": 2.04, "extra": 7}'), "results.json")
        assert (verdict["passed"], verdict["close"]) == (False, True)
        assert list(verdict["numbers"]) == ["value"]

    def test_missing_results_file_fails_with_a_note(self, tmp_path):
        verdict = check_numbers(self.benchmark(tmp_path), "reference/answer.json", self.run(tmp_path, None), "results.json")
        assert verdict == {
            "passed": False,
            "close": False,
            "note": "results.json not found in the run folder",
            "tolerance": {"value": {"exact": "0.1 %", "close": "3 %"}},
        }

    def test_results_that_do_not_hold_the_numbers_fail_with_a_note(self, tmp_path):
        benchmark = self.benchmark(tmp_path)
        for number, results in enumerate(('{"value": "2.0"}', "{}", "not json", '{"value": NaN}', "[2.0]")):
            (tmp_path / str(number)).mkdir()
            verdict = check_numbers(benchmark, "reference/answer.json", self.run(tmp_path / str(number), results), "results.json")
            assert (verdict["passed"], verdict["close"]) == (False, False)
            assert verdict["note"] == "results.json does not hold a number for each of: value"

    def test_command_prints_the_check_line_and_exits_by_the_exact_verdict(self, tmp_path, capsys):
        benchmark = self.benchmark(tmp_path)
        code = main(benchmark, "reference/answer.json", "results.json", ["--run", str(self.run(tmp_path, '{"value": 2.04}'))])
        printed = capsys.readouterr().out.strip()
        assert code == 1
        assert printed.startswith("CHECK ")
        assert json.loads(printed.removeprefix("CHECK "))["close"] is True
