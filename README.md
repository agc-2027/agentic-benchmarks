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
```

- The **experiment** is `cms` or `atlas`. `common` holds benchmarks tied to no experiment, such as a fit to a toy model.
- The **stage** is the step of the workflow, in the order an analysis goes through them.
- The **area** is the tool, the facility or the analysis the benchmark is about.
- An area folder appears when its first benchmark does. Until then the stage folder says what belongs there.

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

| Stage folder | Code |
| --- | --- |
| `datasets` | `DATA` |
| `ntuples` | `NTUP` |
| `histograms` | `HIST` |
| `stats` | `STAT` |
| `facilities` | `FAC` |
| `analyses` | `ANA` |

| Area folder | Code |
| --- | --- |
| `dataset-finder` | `FINDER` |
| `servicex` | `SX` |
| `skimming` | `SKIM` |
| `coffea` | `COFFEA` |
| `cabinetry-pyhf` | `PYHF` |
| `combine` | `COMBINE` |
| `jax` | `JAX` |
| `coffea-casa` | `CASA` |
| `uchicago-af` | `UCAF` |
| `agc` | `AGC` |

A new area gets a row in this table before its first benchmark is added.

## What a benchmark holds

| File | Content |
| --- | --- |
| `benchmark.yaml` | code name, title, status, the services it needs, version |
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

## Adding a benchmark

1. Choose the experiment, stage and area. Add the area to the code table if it is new.
2. Take the next free number in that area.
3. Copy `_template/` to `<number>-<descriptive-name>/` and fill it in.
4. Put comparison code that another benchmark could use in `checks/`.

## Status

No benchmarks yet.
