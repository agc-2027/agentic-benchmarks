# Reference of CMS_STAT_PYHF_1

`fit.json` holds the fit of the reference implementation's own model to `inputs/histograms.root`.

## How much the numbers move for the same model

Fitting one and the same model with Minuit at two strategy settings, and with the parameters in two orders:

| Model | Minuit setting | Fitted value | Uncertainty |
| --- | --- | --- | --- |
| reference implementation's | default | 0.959097 | 0.0892 |
| reference implementation's | strategy 2 | 0.958972 | 0.0930 |
| an agent's, same model with other parameter names | default | 0.959100 | 0.0910 |
| an agent's, same model with other parameter names | strategy 2 | 0.958974 | 0.0893 |

All four reach the same minimum. The value moves by 0.0001 and the uncertainty by 0.004.
The value moves by 0.01 % of itself, so it keeps the tolerances every number has. The uncertainty moves by 4.3 % of itself, so `benchmark.yaml` gives it 5 % for exact and 10 % for close.
