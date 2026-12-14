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
<command that ends with a CHECK line>
```

## Passed when

- the `CHECK` line says `"passed": true`,
- anything else a person has to confirm by hand.
