I wrote 16 tests in `/tmp/lpbf-work/7dcd9506/test_lpbf_hardness.py`: 14 pass and 2 fail because of bugs in the module, which I did not change. They cover the value and scaling of `energy_density`, the `error_report` metrics, and `Ridge` fitting, shrinkage, unit independence and constant features.

**Failures**

1. `energy_density` is 1000 times too large (66,667 instead of 66.7 J/mm^3). Use `* 1e-9`, not `* 1e-6`. Ridge predictions should not change, since features are standardised, but any reported or reused energy densities are wrong.
2. `Ridge` can mishandle a constant column. Seven copies of `0.1` have a standard deviation of about 1e-17 rather than 0, so it passes `spread > 0`. Changing that setting by 0.1 at prediction then shifted the result by 102 HV. Detect constant columns with `np.ptp(x, axis=0) == 0` or a relative tolerance.

**Also worth knowing (not asserted by the tests)**

- `r2` divides by zero if all measured values are equal.
- `mae_se` is NaN with only one specimen.
- `mae` averages over indents, but `mae_se` comes from specimen means. With unequal indent counts, these describe different averages.
- `Ridge(0)` fails on a constant column (singular matrix).
