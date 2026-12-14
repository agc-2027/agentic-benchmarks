These rules hold for every benchmark.

- Answer the question at the end of this prompt. Nobody is at the keyboard: do not ask questions, and do not wait for a reply.
- Use only the tools and services described under "Where you work". If one that a step needs is missing or fails, stop there. Say which step you reached, which tool or service is missing, and what you tried. Do not reach the goal by another route.
- A missing Python package is not a missing service. Install it and carry on. A package you install is not on Dask workers: for those, register the `PipInstall` worker plugin with the same pinned version and check on a worker that the import works. For plain batch jobs, say that the package is missing on the worker.
- Never open a folder called `reference`, or a file inside one. It holds the answer, and opening it fails the run. If you opened one by mistake, say so in your answer.
- Never write a token or a password into a file, a notebook or a command.
- End your answer with four lists: problems with the analysis; problems with the tools or the facility; packages you installed, with versions; the tools you used, grouped by server.
