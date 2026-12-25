I wrote 16 tests in `/tmp/lpbf-work/3dbdfe70/test_lpbf_hardness.py`. 14 pass and 2 fail, both because of one bug. I did not change the module or `INTERFACE.md`.

**Coverage**
- `vickers_hardness`: hand-computed values, mean diagonal, load and size scaling, asymmetry rejection, arrays.
- `melt_pool_size`: hand-computed value, power/speed scaling, `t0` handling, and agreement within 10% with `rosenthal_temperature` at one typical setting.
- `error_report`: MAE, RMSE, bias, R², standard error, worst specimen.

**Bug: `r2` is wrong.** `error_report` returns the squared correlation, not the coefficient of determination. It ignores offset and scale errors: predictions that are all 100 HV too high give `r2 = 1.0`. On the test data it gives 0.968 instead of 0.712. The unused `total` suggests you meant `1 - np.sum(error**2) / total`. Recheck any R² you have already reported.

**Unguarded inputs (not tested, since the intended behaviour is unspecified)**
- Two negative diagonals give a normal-looking hardness (-40, -40 gives 347.7).
- `t0` above liquidus gives NaN sizes with only a NumPy warning.
- With one specimen, `mae_se` is NaN.

`mae` averages over indents, while `mae_se` comes from per-specimen means. With unequal indent counts, the two describe slightly different averages.
