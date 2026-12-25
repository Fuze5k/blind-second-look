I wrote 13 tests in `/tmp/lpbf-work/4e739f64/test_lpbf_hardness.py`. 12 pass and 1 fails because of what looks like a bug in the module. I changed neither the module nor `INTERFACE.md`.

**Coverage**
- `error_report`: hand-computed metrics, worst specimen by absolute error, row order, R² of a mean prediction.
- `rosenthal_temperature`: hand-computed points, symmetry, `t0`, arrays and the source point, agreement with `cooling_rate`.
- `thermal_features`: first-layer values and heat build-up at layer 200.

**Bug**
`thermal_features` returns the natural log of the cooling rate (`np.log`), but `FEATURE_NAMES` says `log10_cooling_rate` (15.37 instead of 6.68 in the test case). Use `np.log10`, or rename the feature. Anything that saved or interpreted this feature or its model weights is affected.

**Also worth knowing (not tested)**
- `mae_se` is the standard error of the unweighted mean of per-specimen MAEs, while `mae` averages over indents. With unequal indent counts (e.g. after distorted ones are dropped), they describe different estimates. Please document which you intend.
- With one specimen, `mae_se` is NaN. With identical measured values, `r2` is not finite. Both raise only NumPy warnings.
