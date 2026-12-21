"""Command line of the suite.

    agentic-benchmarks list [PATTERN ...] [--place PLACE]
    agentic-benchmarks run PATTERN ... --program PROGRAM --model MODEL [--effort EFFORT] [--place PLACE] [--repeats N] [--no-skills]
    agentic-benchmarks run --plan PLAN.yaml
    agentic-benchmarks mlflow
    agentic-benchmarks selfcheck --program PROGRAM --model MODEL [--effort EFFORT]
    agentic-benchmarks prices
    agentic-benchmarks versions [--base COMMIT]

A pattern is a code name with * for any part, or "all". Runs go to the runs/ folder of the repository.
The exit code of `run` is 0 only when every run passed.
"""

from __future__ import annotations

import argparse
import secrets
import tempfile
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path

from agentic_benchmarks.catalogue import Benchmark, CatalogueError, discover
from agentic_benchmarks.cost import load_prices, prices_as_of
from agentic_benchmarks.places import load_place
from agentic_benchmarks.price_update import CATALOGUE, update_price_file
from agentic_benchmarks.price_update import CatalogueError as PriceCatalogueError
from agentic_benchmarks.plan import PlannedRun, load_plan
from agentic_benchmarks.programs.base import AgentProgram
from agentic_benchmarks.programs.claude_code import ClaudeCode
from agentic_benchmarks.programs.codex import Codex
from agentic_benchmarks.programs.opencode import OpenCode
from agentic_benchmarks.prompt import PromptError
from agentic_benchmarks.record import Outcome
from agentic_benchmarks.runner import WATCH_EVERY_SECONDS, NotWatched, RunSettings, run_one
from agentic_benchmarks.selection import SelectionError, select
from agentic_benchmarks.selfcheck import self_check
from agentic_benchmarks.tracking import LiveMlflow, load_records, store_address
from agentic_benchmarks.versioning import changed_without_new_version, suite_version

PROGRAMS: Mapping[str, AgentProgram] = {program.name: program for program in (ClaudeCode(), Codex(), OpenCode())}
RUNS_FOLDER = "runs"
PRICES_FILE = "prices.yaml"
MLFLOW_FOLDER = "mlflow"
DEFAULT_TIMEOUT_SECONDS = 3600
SELFCHECK_TIMEOUT_SECONDS = 300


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
    running.add_argument("--mlflow", action="store_true", help="write each run to the MLflow store while it runs")
    running.add_argument(
        "--mlflow-every",
        type=float,
        help=f"seconds between two looks at a running agent, with --mlflow (default: {WATCH_EVERY_SECONDS:g})",
    )

    commands.add_parser("mlflow", help="load the run records into the MLflow store")

    pricing = commands.add_parser("prices", help="bring the price table up to date with the model catalogue")
    pricing.add_argument("--catalogue", default=CATALOGUE, help="address of the catalogue")
    pricing.add_argument("--today", default=date.today().isoformat(), help="the day to write if a rate changed")

    versions = commands.add_parser("versions", help="check that a change that decides a result came with a higher version")
    versions.add_argument("--base", default="origin/main", help="the commit to compare with (default: origin/main)")

    checking = commands.add_parser("selfcheck", help="check that an agent program still gives the suite what it needs")
    checking.add_argument("--program", required=True, help=f"agent program: {', '.join(programs)}")
    checking.add_argument("--model", required=True)
    checking.add_argument("--effort", help="an effort to ask for (default: the program's)")
    checking.add_argument("--timeout", type=int, default=SELFCHECK_TIMEOUT_SECONDS, help="seconds the program may run")

    args = parser.parse_args(argv)
    if args.command == "mlflow":
        store = args.root / MLFLOW_FOLDER
        print(f"{load_records(args.root / RUNS_FOLDER, store)} records loaded into {store}")
        print(f"to browse them: mlflow ui --backend-store-uri {store_address(store)}")
        return 0
    if args.command == "selfcheck":
        return _selfcheck(args, programs)
    if args.command == "prices":
        return _prices(args)
    if args.command == "versions":
        return _versions(args)
    try:
        benchmarks = discover(args.root)
        if args.command == "list":
            return _list(select(benchmarks, args.patterns, args.place))
        return _run(args, benchmarks, programs)
    except (CatalogueError, SelectionError, PromptError) as error:
        raise SystemExit(str(error)) from error


def _versions(args: argparse.Namespace) -> int:
    found = changed_without_new_version(args.root, args.base)
    for line in found:
        print(line)
    if found:
        print(f"{len(found)} change{'s' if len(found) != 1 else ''} need{'' if len(found) != 1 else 's'} a higher version")
        return 1
    print("every change that decides a result came with a higher version")
    return 0


def _prices(args: argparse.Namespace) -> int:
    path = args.root / PRICES_FILE
    try:
        changes, not_found = update_price_file(path, args.catalogue, args.today)
    except PriceCatalogueError as error:
        raise SystemExit(str(error)) from error
    for change in changes:
        print(change)
    if not_found:
        print(f"not in the catalogue, left as it is: {', '.join(not_found)}")
    counted = f"{len(changes)} rate{'s' if len(changes) != 1 else ''} changed" if changes else "no rate changed"
    print(f"{counted}, {PRICES_FILE} is as of {prices_as_of(path)}")
    return 0


def _selfcheck(args: argparse.Namespace, programs: Mapping[str, AgentProgram]) -> int:
    if args.program not in programs:
        raise SystemExit(f"unknown program '{args.program}', known: {', '.join(programs)}")
    program = programs[args.program]
    print(f"{program.name} {program.version()} with {args.model}")
    with tempfile.TemporaryDirectory() as folder:
        findings = self_check(program, args.model, args.effort, Path(folder), args.timeout)
    for finding in findings:
        state = "ok" if finding.found else "MISSING" if finding.needed else "absent"
        note = "" if finding.found or finding.needed else " (not needed)"
        detail = f": {finding.detail}" if finding.detail else ""
        print(f"{state:<10}{finding.what}{detail}{note}")
    missing = [finding.what for finding in findings if finding.needed and not finding.found]
    if missing:
        print(f"{program.name} does not give: {', '.join(missing)}")
        return 1
    print(f"{program.name} gives everything the suite needs")
    return 0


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

    if args.mlflow_every is not None and not args.mlflow:
        raise SystemExit("--mlflow-every needs --mlflow")
    if args.mlflow_every is not None and args.mlflow_every <= 0:
        raise SystemExit(f"--mlflow-every must be more than 0 seconds, got {args.mlflow_every:g}")

    rules = (args.root / "rules.md").read_text()
    watcher = LiveMlflow(args.root / RUNS_FOLDER, args.root / MLFLOW_FOLDER) if args.mlflow else NotWatched()
    settings = RunSettings(
        runs_folder=args.root / RUNS_FOLDER,
        timeout_seconds=args.timeout,
        prices=load_prices(args.root / PRICES_FILE),
        prices_as_of=prices_as_of(args.root / PRICES_FILE),
        suite_version=suite_version(args.root),
        watcher=watcher,
        watch_every_seconds=WATCH_EVERY_SECONDS if args.mlflow_every is None else args.mlflow_every,
    )
    versions = {name: programs[name].version() for name in {run.program for run in planned}}
    outcomes: Counter[str] = Counter()
    other_efforts = 0
    close_only = 0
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
        other_effort = record.effort_requested is not None and record.effort != record.effort_requested
        other_efforts += other_effort
        flag = f"  [asked for effort {record.effort_requested}, used {record.effort}]" if other_effort else ""
        only_close = record.outcome == Outcome.FAILED_CHECK and bool((record.check or {}).get("close"))
        close_only += only_close
        flag += "  [close]" if only_close else ""
        print(f"{record.run_id}  {record.benchmark}  {record.where}  {record.program}  {record.model}  {record.outcome}{flag}")
    summary = ", ".join(f"{count} {outcome}" for outcome, count in sorted(outcomes.items()))
    if other_efforts:
        summary += f"; {other_efforts} did not use the effort asked for"
    if close_only:
        summary += f"; {close_only} close without passing"
    print(f"{len(planned)} runs: {summary}")
    if isinstance(watcher, LiveMlflow) and watcher.failure is not None:
        print(f"not written to MLflow while running: {watcher.failure}")
    return 0 if set(outcomes) <= {Outcome.PASSED} else 1
