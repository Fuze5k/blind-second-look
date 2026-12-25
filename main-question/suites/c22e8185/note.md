I wrote 15 tests in `/tmp/lpbf-work/c22e8185/test_lpbf_hardness.py`: 13 pass and 2 fail because of a bug in the module. I did not change the module.

**Coverage**
- `melt_pool_size`: hand-calculated value, agreement within 5% with the Rosenthal liquidus isotherm at 1.5 m/s, power and speed scaling, and `t0` handling (including 0).
- `fusion_margin`: overlap criterion, sign at the boundary, `t0` and hatch effects.
- `specimen_means`: sorted, unsorted, numbered and interleaved labels.

**Bug: `specimen_means` can give means to the wrong specimens.** Labels come back in order of first appearance, but means are in sorted order. `S1, S2, S10` is enough to swap values.

This also affects `error_report`: on the default synthetic data it names `S6` as `worst_specimen`, but the worst is `S13`. `mae`, `rmse` and `mae_se` are unaffected. Check any per-specimen results you have already used.

One fix is to reorder the means: `means[np.argsort(first)]`.

**Also**
- `melt_pool_size` returns NaN, with only a runtime warning, when `t0` is above the liquidus. Consider raising an error.
- Its formula is a high-speed approximation; I did not test its accuracy at low speeds.
