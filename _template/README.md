# CODE_NAME: title

One or two sentences: what the agent is asked to do, and which step of the workflow this tests.

## Question

The question, in one sentence, and what the known answer is.

## Services

What the agent needs to reach, and where it exists.

## Reference

How the answer in `reference/` was produced, and who checked it.

## Check

```bash
python check.py --run <folder of the run>
```

## Passed when

- the `CHECK` line says `"passed": true`: every checked number is exact,
- anything else a person has to confirm by hand.
