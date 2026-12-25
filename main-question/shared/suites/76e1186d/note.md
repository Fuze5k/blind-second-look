I wrote `/tmp/lpbf-work/76e1186d/test_lpbf_hardness.py`. Result: **11 pass, 3 fail, 1 expected failure**. I did not change the module.

**Covered**
- `error_report`: hand-computed metrics, worst specimen by mean error, labels returned as strings.
- `Process`: unit conversion, keyword names, immutability.
- `Ridge`: the stated objective, zero and huge penalty, training-set scaling, feature units, constant columns.

**What you should know**
1. **Bug (the 3 failures):** `Ridge.fit` treats a column as constant only if `std == 0`. Rounding can give identical values such as 0.1, 0.7 or 1877.3 a tiny nonzero std. A new value in that column can then shift predictions by tens of HV (about 52 in one failing case). Use a relative tolerance, or test `np.ptp(x, axis=0) == 0`.
2. **Statistics (the expected failure):** `mae_se` follows its docstring but treats indents as independent, contrary to your module conventions. Repeating indents shrinks it, so it probably overstates precision. Consider computing it from per-specimen MAEs over the number of specimens.
3. **Edge cases, not tested:** `r2` is `-inf` or NaN when all measured values are equal. `Ridge(0)` raises on an exactly constant column. `Process` accepts zero or negative settings.
