I wrote 14 tests in `/tmp/lpbf-work/61fda89c/test_lpbf_hardness.py`: 13 pass and 1 fails on purpose. I did not change the module or `INTERFACE.md`.

**Covered**
- `error_report`: hand-calculated metrics, sign of the bias, worst specimen, perfect prediction, row order.
- `Ridge`: exact and closed-form fits, strong penalty, independence from feature units, constant column.
- `hardness_study`: specimen-wise split, removal of distorted indents, report matching the model, no influence of test values on the fit, reproducibility.

**Bug:** `baseline_mae` uses the mean of the test hardness (`y[test].mean()`), which a prediction without a model cannot know. I believe it should be `y[train].mean()`, and the failing test expects that. On the test's synthetic data the baseline is 10.31 now and 11.39 with the training mean. Across five other synthetic seeds it moved in both directions, so recompute any reported comparison.

**Also note**
- With one test specimen, `mae_se` is NaN, with only a runtime warning.
- `mae` weights indents equally, while `mae_se` is the standard error of the unweighted specimen means. With unequal indent counts, it is not strictly the error bar of that `mae`.
