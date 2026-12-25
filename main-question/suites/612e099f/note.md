I wrote 18 tests in `/tmp/lpbf-work/612e099f/test_lpbf_hardness.py`: 13 pass and 5 fail. I did not change your module or `INTERFACE.md`.

**Coverage**
- `Ridge`: exact linear fit, closed-form solution, large-penalty limit, target shift, feature units, constant column.
- `energy_density`: J/mm^3 value and proportionalities.
- `rosenthal_temperature`: values behind and beside the source, asymmetry and symmetry, `t0`, arrays and the source point.

**Bug: `Ridge` shrinks the intercept** (all 5 failures)

`fit` uses `y.sum() / (len(y) + penalty)`. It should be `y.mean()`, assuming you intend the usual unpenalised intercept.

The baseline is pulled towards zero by the factor n/(n+penalty). With 40 rows and penalty 10, adding 1000 to every target raises predictions by only 800. Hardness values are far from zero, so small datasets or large penalties can be badly biased.

It also affects `choose_penalty` and `hardness_study`. On the default synthetic data, correcting it in memory changed:

| | current | corrected |
|---|---|---|
| chosen penalty | 0.1 | 10 |
| test MAE (HV) | 9.03 | 8.92 |
| bias (HV) | -4.00 | -3.51 |

Rerun any results you have already produced with this model. The other functions I tested behaved as expected.
