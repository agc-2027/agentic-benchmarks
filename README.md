# Agentic benchmarks

Benchmark questions for AI agents doing high-energy physics analysis work.
Each benchmark targets one step of the analysis workflow, asks one question with a known answer, and comes with a check that prints a verdict.

Skills are kept in a separate repository with the same folder tree.
Benchmarks measure, skills are what is measured, so the two do not share a repository.

## Layout

```
<experiment>/<stage>/<area>/<number>-<descriptive-name>/
```

```
cms/
  datasets/      dataset-finder/
  ntuples/       servicex/  skimming/
  histograms/    coffea/
  stats/         cabinetry-pyhf/  combine/  jax/
  facilities/    coffea-casa/
  analyses/      agc/
atlas/
  datasets/      dataset-finder/
  ntuples/
  histograms/
  stats/
  facilities/    uchicago-af/
  analyses/
common/
  stats/         cabinetry-pyhf/  jax/
checks/          comparison scripts shared by the benchmarks
_template/       the files of one benchmark, to copy
codes.yaml       the codes of stages and areas, for the code names
prices.yaml      token prices, for the cost of a run
src/, tests/     the suite that runs the benchmarks
```

- The **experiment** is `cms` or `atlas`. `common` holds benchmarks tied to no experiment, such as a fit to a toy model.
- The **stage** is the step of the workflow, in the order an analysis goes through them.
- The **area** is the tool, the facility or the analysis the benchmark is about.
- An area folder exists once it holds a benchmark. The README of each stage folder lists its areas.

| Stage | Covers |
| --- | --- |
| `datasets` | finding the data an analysis needs |
| `ntuples` | delivering and reducing data: ServiceX transforms, skims |
| `histograms` | event selection, weights and systematic variations, up to histograms |
| `stats` | statistical models, fits, limits |
| `facilities` | using an analysis facility: sessions, notebooks, batch jobs, scaling out |
| `analyses` | a whole analysis across several stages |

## Code names

Every benchmark has a code name, read off its path:

```
EXPERIMENT_STAGE_AREA_NUMBER
```

```
cms/stats/jax/1-fit-single-poi/        CMS_STAT_JAX_1
common/stats/jax/1-toy-model-fit/      STAT_JAX_1
```

- Benchmarks under `common/` have no experiment part.
- The number counts up within the area. It is never reused and never changed, and it says nothing about difficulty.
- The descriptive name in the folder says what the agent achieves, not which tool it uses.

The codes of the stages and areas are in [`codes.yaml`](codes.yaml). A new area gets a line there before its first benchmark is added.

## What a benchmark holds

| File | Content |
| --- | --- |
| `benchmark.yaml` | code name, title, status, version, the services it needs, where it can run |
| `README.md` | what it tests and why, for people |
| `prompts/` | one or more wordings of the same question, `prompt1.txt`, `prompt2.txt`, ... |
| `reference/` | the known answer. Agents are told not to open it |
| `check` | a script that compares the agent's output with the reference |

The check ends with one line that an agent can read, and exits with 0 only when the benchmark passed:

```
CHECK {"passed": true, ...}
```

A benchmark has one of three states:

| Status | Meaning |
| --- | --- |
| `draft` | the question is written, the reference is not confirmed |
| `validated` | the reference was produced and checked by a person |
| `runnable` | validated, and every service it needs exists somewhere |

The `version` in `benchmark.yaml` goes up whenever the prompts, the reference or the check change, so results of different versions are not compared.

## Where a benchmark runs

`runs_on` in `benchmark.yaml` lists the places a benchmark can run: `local` for a laptop with nothing else, or the name of a facility, such as `coffea-casa`.
A benchmark that works in both lists both.
The prompts hold only the question. Where the agent works, and the rules it works under, are added by the suite when it starts a run, so one question is not written once per place.

## The suite

The Python package in `src/` runs benchmarks and records what the agent did.
One run is one agent program with one model on one benchmark, with a unique run ID and its own working folder.
Every run leaves one record: the tool calls and their errors, tokens, cost, the check verdict, and whether the agent touched a reference folder.
Opening a reference counts as a failure.

An agent program is the command-line tool that drives a model. Each has one translator in `src/agentic_benchmarks/programs/`, which builds the command that starts it and reads what it printed.

| Module | Does |
| --- | --- |
| `catalogue` | finds the benchmarks and works out their code names |
| `record` | the record of one run, and the run ID |
| `cost` | the token cost of a run, from `prices.yaml` |
| `reference_scan` | finds tool calls that touched a reference folder |
| `programs` | the translators for Claude Code, Codex and OpenCode |

Runs with MCP servers work with Claude Code only.

```bash
pixi run test
```

## Adding a benchmark

1. Choose the experiment, stage and area. Add the area to `codes.yaml` if it is new.
2. Take the next free number in that area.
3. Copy `_template/` to `<number>-<descriptive-name>/` and fill it in.
4. Put comparison code that another benchmark could use in `checks/`.
