"""Unit tests for benchmark discovery and code names."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_benchmarks.catalogue import Benchmark, CatalogueError, discover

CODES = """
stages:
  stats: STAT
  facilities: FAC
areas:
  jax: JAX
  coffea-casa: CASA
"""


def add_benchmark(root: Path, folder: str, code: str, runs_on: str = "[local]") -> Path:
    path = root / folder
    path.mkdir(parents=True)
    (path / "benchmark.yaml").write_text(
        f"code: {code}\ntitle: A title\nstatus: draft\nversion: 2\nservices: [pyhf]\nruns_on: {runs_on}\n"
    )
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "codes.yaml").write_text(CODES)
    return tmp_path


class TestDiscoverCodeNames:
    def test_experiment_benchmark_gets_four_part_code(self, root):
        folder = add_benchmark(root, "cms/stats/jax/1-fit-single-poi", "CMS_STAT_JAX_1")
        assert discover(root) == [
            Benchmark(
                code="CMS_STAT_JAX_1",
                title="A title",
                status="draft",
                version=2,
                services=("pyhf",),
                runs_on=("local",),
                folder=folder,
            )
        ]

    def test_common_benchmark_has_no_experiment_part(self, root):
        add_benchmark(root, "common/stats/jax/3-toy-model-fit", "STAT_JAX_3")
        assert [b.code for b in discover(root)] == ["STAT_JAX_3"]

    def test_benchmarks_come_back_sorted_by_code(self, root):
        add_benchmark(root, "cms/stats/jax/2-second", "CMS_STAT_JAX_2")
        add_benchmark(root, "cms/facilities/coffea-casa/1-first", "CMS_FAC_CASA_1", "[coffea-casa]")
        add_benchmark(root, "atlas/stats/jax/1-first", "ATLAS_STAT_JAX_1")
        assert [b.code for b in discover(root)] == ["ATLAS_STAT_JAX_1", "CMS_FAC_CASA_1", "CMS_STAT_JAX_2"]

    def test_template_folder_is_not_a_benchmark(self, root):
        add_benchmark(root, "_template", "CMS_STAT_JAX_1")
        assert discover(root) == []


class TestDiscoverRejectsBadLayouts:
    def test_code_in_file_must_match_the_path(self, root):
        add_benchmark(root, "cms/stats/jax/1-fit-single-poi", "CMS_STAT_JAX_7")
        with pytest.raises(CatalogueError, match="says CMS_STAT_JAX_7, its path says CMS_STAT_JAX_1"):
            discover(root)

    def test_unknown_area_is_named(self, root):
        add_benchmark(root, "cms/stats/combine/1-limit", "CMS_STAT_COMBINE_1")
        with pytest.raises(CatalogueError, match="area 'combine' is not in codes.yaml"):
            discover(root)

    def test_unknown_stage_is_named(self, root):
        add_benchmark(root, "cms/plots/jax/1-plot", "CMS_PLOT_JAX_1")
        with pytest.raises(CatalogueError, match="stage 'plots' is not in codes.yaml"):
            discover(root)

    def test_folder_must_start_with_a_number(self, root):
        add_benchmark(root, "cms/stats/jax/fit-single-poi", "CMS_STAT_JAX_1")
        with pytest.raises(CatalogueError, match="must be named <number>-<descriptive-name>"):
            discover(root)

    def test_wrong_depth_is_rejected(self, root):
        add_benchmark(root, "cms/stats/1-fit", "CMS_STAT_1")
        with pytest.raises(CatalogueError, match="must sit at <experiment>/<stage>/<area>/<number>-<name>"):
            discover(root)

    def test_two_benchmarks_cannot_share_a_number(self, root):
        add_benchmark(root, "cms/stats/jax/1-one", "CMS_STAT_JAX_1")
        add_benchmark(root, "cms/stats/jax/1-other", "CMS_STAT_JAX_1")
        with pytest.raises(CatalogueError, match="CMS_STAT_JAX_1 is used by two folders"):
            discover(root)
