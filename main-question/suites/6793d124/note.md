I wrote `/tmp/lpbf-work/6793d124/test_lpbf_hardness.py`. It has 20 test cases: 19 pass and 1 fails because of a bug in the module.

**Bug:** `hardness_study` reports errors on the training rows, although `INTERFACE.md` says test errors. The fix is to use `test` instead of `train` in all the `error_report` arguments. With default synthetic data:

| Metric | Reported (train) | Actual (test) |
|---|---|---|
| MAE, HV | 7.87 | 8.92 |
| R² | 0.78 | 0.24 |
| Bias, HV | about 0 | -3.5 |

`baseline_mae` (10.09) already uses test rows, so the model currently looks much better against it than it is. Recheck any results taken from this report.

**Covered:**
- `fusion_margin`: hand calculation, zero boundary, trends, preheat default.
- `cooling_rate`: hand calculation, numerical check against `rosenthal_temperature`, defaults, invalid temperature.
- `hardness_study`: specimen split, distorted indents, test metrics, baseline, no test-hardness leakage, reproducibility.

**Also worth knowing:**
- `fusion_margin` with `t0` at liquidus raises `ZeroDivisionError`; above it, it returns NaN with a warning. Consider a clear `ValueError`.
- The returned `train` and `test` indices refer to the filtered arrays, not the original table rows.
