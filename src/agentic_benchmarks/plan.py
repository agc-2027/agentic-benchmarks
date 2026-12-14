"""A run plan: which benchmarks, where, with which agents, how often.

A plan is a YAML file:

    benchmarks: ["CMS_STAT_*", "CMS_HIST_COFFEA_1"]    code name patterns
    places: [local, coffea-casa]
    agents:
      - {program: claude-code, model: <model>, effort: high}     effort is optional
      - {program: opencode, model: <provider/model>}
    skills: [true, false]      optional, default [true]
    prompts: [prompt1]         optional, default [prompt1]
    repeats: 5                 optional, default 1

It stands for every combination. A benchmark is left out at a place it does not run at.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from agentic_benchmarks.catalogue import Benchmark
from agentic_benchmarks.selection import select


@dataclass(frozen=True)
class PlannedRun:
    benchmark: Benchmark
    place: str
    program: str
    model: str
    skills: bool
    effort: str | None  # None leaves the agent program's default
    prompt: str
    repeat: int  # counts from 1


def load_plan(path: Path, benchmarks: Iterable[Benchmark]) -> list[PlannedRun]:
    """Every run the plan stands for, ordered by benchmark, place, agent, skills, prompt, repeat."""
    plan = yaml.safe_load(path.read_text())
    available = list(benchmarks)
    runs: list[PlannedRun] = []
    for benchmark in select(available, plan["benchmarks"]):
        for place in plan["places"]:
            if place not in benchmark.runs_on:
                continue
            for agent in plan["agents"]:
                for skills in plan.get("skills", [True]):
                    for prompt in plan.get("prompts", ["prompt1"]):
                        for repeat in range(1, plan.get("repeats", 1) + 1):
                            runs.append(
                                PlannedRun(
                                    benchmark=benchmark,
                                    place=place,
                                    program=agent["program"],
                                    model=agent["model"],
                                    skills=skills,
                                    effort=agent.get("effort"),
                                    prompt=prompt,
                                    repeat=repeat,
                                )
                            )
    return runs
