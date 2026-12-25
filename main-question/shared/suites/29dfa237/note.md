I wrote 14 tests in `/tmp/lpbf-work/29dfa237/test_lpbf_hardness.py`, and all pass. I did not change the module or the interface.

**Coverage**
- `thermal_features`: layer 1 and layer 2 start temperature against hand calculations, heat build-up trends, the long-pause limit, and rejection when the part is at the solidus.
- `choose_penalty`: clear signal versus pure noise, agreement with an explicit leave-one-specimen-out loop, and no specimen split between folds.
- `hardness_study`: dropping distorted indents, splitting by specimen, test hardness not affecting the fit, report consistency and reproducibility.

**What you should know**
- `baseline_mae` uses the mean of the test rows. This matches the docstring, but a real model without features would only know the training mean. I suggest `np.mean(np.abs(y[test] - y[train].mean()))`. On synthetic data with seeds 0–4, the two differ by up to about 1.7 HV, in either direction. One test pins the current behaviour, so update it if you change this.
- `thermal_features` with `measured_layer=0` would, from reading the code, fail with an unclear `IndexError`. An explicit check would help.
- The tests check the code against its documented formulas, not against measurements.
