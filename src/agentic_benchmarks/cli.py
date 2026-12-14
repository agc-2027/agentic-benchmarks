"""Command line of the suite.

    agentic-benchmarks list [PATTERN ...] [--place PLACE]
    agentic-benchmarks run PATTERN ... --program PROGRAM --model MODEL [--effort EFFORT] [--place PLACE] [--repeats N] [--no-skills]
    agentic-benchmarks run --plan PLAN.yaml
    agentic-benchmarks mlflow

A pattern is a code name with * for any part, or "all". Runs go to the runs/ folder of the repository.
The exit code of `run` is 0 only when every run passed.
"""

from __future__ import annotations

import argparse
import secrets
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from agentic_benchmarks.catalogue import Benchmark, CatalogueError, discover
from agentic_benchmarks.cost import load_prices
from agentic_benchmarks.places import load_place
from agentic_benchmarks.plan import PlannedRun, load_plan
from agentic_benchmarks.programs.base import AgentProgram
from agentic_benchmarks.programs.claude_code import ClaudeCode
from agentic_benchmarks.programs.codex import Codex
from agentic_benchmarks.programs.opencode import OpenCode
from agentic_benchmarks.prompt import PromptError
from agentic_benchmarks.record import Outcome
from agentic_benchmarks.runner import RunSettings, run_one
from agentic_benchmarks.selection import SelectionError, select
from agentic_benchmarks.tracking import load_records, store_address

PROGRAMS: Mapping[str, AgentProgram] = {program.name: program for program in (ClaudeCode(), Codex(), OpenCode())}
RUNS_FOLDER = "runs"
MLFLOW_FOLDER = "mlflow"
DEFAULT_TIMEOUT_SECONDS = 3600


def main(argv: list[str] | None = None, programs: Mapping[str, AgentProgram] = PROGRAMS) -> int:
    parser = argparse.ArgumentParser(prog="agentic-benchmarks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the benchmarks repository (default: this folder)")
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="list benchmarks")
    listing.add_argument("patterns", nargs="*", default=["all"])
    listing.add_argument("--place", help="only benchmarks that run at this place")

    running = commands.add_parser("run", help="run benchmarks")
    running.add_argument("patterns", nargs="*")
    running.add_argument("--plan", type=Path, help="a run plan; replaces the patterns and the options below it")
    running.add_argument("--program", help=f"agent program: {', '.join(programs)}")
    running.add_argument("--model")
    running.add_argument("--effort", help="how hard the model should think, in the program's own words (default: the program's)")
    running.add_argument("--place", default="local")
    running.add_argument("--repeats", type=int, default=1)
    running.add_argument("--no-skills", action="store_true", help="the agent may not use skills")
    running.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS, help="seconds one agent may run")

    commands.add_parser("mlflow", help="load the run records into the MLflow store")

    args = parser.parse_args(argv)
    if args.command == "mlflow":
        store = args.root / MLFLOW_FOLDER
        print(f"{load_records(args.root / RUNS_FOLDER, store)} records loaded into {store}")
        print(f"to browse them: mlflow ui --backend-store-uri {store_address(store)}")
        return 0
    try:
        benchmarks = discover(args.root)
        if args.command == "list":
            return _list(select(benchmarks, args.patterns, args.place))
        return _run(args, benchmarks, programs)
    except (CatalogueError, SelectionError, PromptError) as error:
        raise SystemExit(str(error)) from error


def _list(benchmarks: list[Benchmark]) -> int:
    for benchmark in benchmarks:
        print(f"{benchmark.code:<16} {benchmark.status:<6} {','.join(benchmark.runs_on):<12} {benchmark.title}")
    return 0


def _run(args: argparse.Namespace, benchmarks: list[Benchmark], programs: Mapping[str, AgentProgram]) -> int:
    if args.plan is not None:
        planned = load_plan(args.plan, benchmarks)
    else:
        if not (args.patterns and args.program and args.model):
            raise SystemExit("run needs a plan, or patterns with --program and --model")
        planned = [
            PlannedRun(benchmark, args.place, args.program, args.model, not args.no_skills, args.effort, "prompt1", repeat)
            for benchmark in select(benchmarks, args.patterns, args.place)
            for repeat in range(1, args.repeats + 1)
        ]
    for name in {run.program for run in planned}:
        if name not in programs:
            raise SystemExit(f"unknown program '{name}', known: {', '.join(programs)}")

    rules = (args.root / "rules.md").read_text()
    settings = RunSettings(
        runs_folder=args.root / RUNS_FOLDER,
        timeout_seconds=args.timeout,
        prices=load_prices(args.root / "prices.yaml"),
    )
    versions = {name: programs[name].version() for name in {run.program for run in planned}}
    outcomes: Counter[str] = Counter()
    for run in planned:
        record = run_one(
            run,
            programs[run.program],
            versions[run.program],
            load_place(args.root, run.place),
            rules,
            settings,
            datetime.now(timezone.utc),
            secrets.token_hex(4),
        )
        outcomes[record.outcome] += 1
        print(f"{record.run_id}  {record.benchmark}  {record.where}  {record.program}  {record.model}  {record.outcome}")
    summary = ", ".join(f"{count} {outcome}" for outcome, count in sorted(outcomes.items()))
    print(f"{len(planned)} runs: {summary}")
    return 0 if set(outcomes) <= {Outcome.PASSED} else 1
