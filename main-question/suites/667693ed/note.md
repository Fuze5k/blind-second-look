I wrote `/tmp/lpbf-work/667693ed/test_lpbf_hardness.py` with 20 test cases: **19 pass, 1 fails on purpose**. The module is unchanged.

**Coverage**
- `error_report`: hand-computed metrics, bias sign, perfect and mean-only predictions, worst specimen, `mae_se`.
- `energy_density`: J/mm^3 units and scaling with power, speed, hatch and layer.
- `split_by_specimen`: no specimen on both sides, every row used once, test size, seeds, row order.

**The failure: `mae_se` treats indents as independent**

It divides by the square root of the number of indents, although indents on one part are related. Copying each indent 10 times cuts it from 1.08 to 0.30 with no new information. Error bars, including those from `hardness_study`, are likely too small. I suggest a cluster-robust standard error or a bootstrap over specimens. If you meant a per-indent error, change the test and document that.

**Edge cases (checked, not tested)**
- Constant `measured` gives `r2 = -inf` with only a warning.
- `test_fraction=1.0`, or a single specimen, gives an empty training set without an error.
- Test size uses Python's `round`, so 25% of 10 specimens is 2.
