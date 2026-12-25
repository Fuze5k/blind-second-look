**Tests** (`/tmp/lpbf-work/757ccab7/test_lpbf_hardness.py`): 17 cases, 14 pass and 3 fail.

- `rosenthal_temperature`: hand-computed values, symmetry, hotter behind the laser than ahead, `t0` (including 0), the source point, arrays.
- `melt_pool_size`: formula value, P/v scaling, `t0`, agreement within 5% with the full Rosenthal isotherm at 800 W and 4 m/s.
- `split_by_specimen`: partition of rows, seeds, small test fraction, no specimen on both sides.

**What you should know**

1. **Bug: `split_by_specimen` splits indents, not specimens.** The 3 failures are one test at three seeds; at seeds 1 and 2, 11 and 10 of 12 specimens were in both sets. Its docstring says indents are drawn at random, but the name and the module's independence note call for a specimen split. `hardness_study` uses it, and indents on one specimen share identical features, so its test errors are likely too optimistic. Permute `np.unique(specimens)` and select all rows of the chosen specimens, then rerun your results.
2. `melt_pool_size` returns NaN with only a warning when `t0` exceeds the liquidus (`cooling_rate` raises an error for a similar case). I did not add a test for this.

I did not change the module.
