# CMS_STAT_PYHF_1: build the AGC ttbar model from histograms and fit the ttbar normalisation

The agent gets the histograms of the AGC CMS ttbar analysis and a description of the statistical model in words.
It has to build that model with cabinetry and pyhf, fit it, and report the parameter of interest.
This is the statistics stage of the workflow, on its own: no data access, no event processing.

## Question

What is the fitted ttbar normalisation, relative to the prediction, and its uncertainty?
The known answer is in `reference/fit.json`. It is not written here, so that this file gives nothing away.

## Services

None. The agent needs Python with cabinetry and pyhf, which it installs itself.

## Inputs

`inputs/histograms.root`, 124 histograms: two regions, five samples and their variations, and the pseudodata.
It is `histograms.root` of the AGC CMS ttbar reference implementation, made from 5 files per sample.
The suite copies it into the folder of the run.

## Reference

`reference/fit.json` holds the fit of the reference implementation's own model, `cabinetry_config.yml`, to this file, with bins merged in pairs from 110 GeV, using cabinetry 0.6.0 and pyhf 0.7.6.
The model has 34 parameters. The histograms are fixed, so the fit has no randomness.

The fitted value is stable between minimiser settings; its uncertainty is not. The tolerance on the uncertainty covers that spread, and the tolerance on the value is ten times tighter: a value further from the reference comes from a different model, not from the minimiser. The numbers are in `reference/README.md`.

## Check

```bash
python check.py --run <folder of the run>
```

It reads `results.json` from the run folder.

## Passed when

the `CHECK` line says `"passed": true`: the value is within 0.001 of the reference and the uncertainty within 0.01. The tolerance is in `benchmark.yaml`. The line also gives the distance of each number from the reference.
