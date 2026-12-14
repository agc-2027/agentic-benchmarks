# CMS_STAT_PYHF_1: build the AGC ttbar model from histograms and fit the ttbar normalisation

The agent gets the histograms of the AGC CMS ttbar analysis and a description of the statistical model in words.
It has to build that model with cabinetry and pyhf, fit it, and report the parameter of interest.
This is the statistics stage of the workflow, on its own: no data access, no event processing.

## Question

What is the fitted ttbar normalisation, relative to the prediction, and its uncertainty?
The known answer is 0.9591 with an uncertainty of 0.0892.

## Services

None. The agent needs Python with cabinetry and pyhf, which it installs itself.

## Inputs

`inputs/histograms.root`, 124 histograms: two regions, five samples and their variations, and the pseudodata.
It is `histograms.root` of the AGC CMS ttbar reference implementation, made from 5 files per sample.
The suite copies it into the folder of the run.

## Reference

`reference/fit.json` holds the fit of the reference implementation's own model, `cabinetry_config.yml`, to this file, with bins merged in pairs from 110 GeV, using cabinetry 0.6.0 and pyhf 0.7.6.
The model has 34 parameters. The histograms are fixed, so the fit has no randomness.

The fitted value is stable: it moves by 0.0001 between minimiser settings.
The uncertainty is not: for the same model and the same minimum, Minuit gives between 0.0892 and 0.0930, depending on its strategy setting and on the order of the parameters, which follows from their names.
The tolerance of the check covers that range.

## Check

```bash
python check.py --run <folder of the run>
```

It reads `results.json` from the run folder.

## Passed when

the `CHECK` line says `"passed": true`: the value and the uncertainty are each within 0.01 of the reference.
