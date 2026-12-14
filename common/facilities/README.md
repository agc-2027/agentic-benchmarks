# Common: facilities

Benchmarks any analysis facility can run. Each asks whether one service works for an agent, with a small payload that needs no experiment's data, so the question and the known answer are the same everywhere.
A facility runs them by adding its place file and its name to the `runs_on` list of each benchmark.

| Area | Code names | Asks |
| --- | --- | --- |
| `discovery` | `FAC_DISCOVER_<number>` | finding the services available at a place and describing how to use them |
| `sessions` | `FAC_SESSION_<number>` | starting, checking and stopping a session; keeping users apart |
| `notebooks` | `FAC_NOTEBOOK_<number>` | running code in a session and reading back results and files |
| `batch` | `FAC_BATCH_<number>` | submitting jobs, bringing back output, finding why a job failed |
| `scaling` | `FAC_SCALE_<number>` | getting workers and running a computation across them |

A benchmark about an analysis step that needs real data belongs to the stage of its experiment, with the facility in its `runs_on` list.
A benchmark about something only one facility has belongs to that facility's folder under its experiment.
