I added `test_lpbf_hardness.py` in `/tmp/lpbf-work/cf43eb54`. The result is 10 passed and 3 failed, and the failures are a real bug.

**Bug in `vickers_hardness`:** it uses `0.1891 * F / d²`, the factor for F in newtons, but takes `load_kgf`. For kgf the factor is 1.8544. A 40 µm indent at 0.3 kgf gives 37.8 HV instead of about 371, so every hardness is 9.81 times too low. The docstring has the same error. `synthetic_indents` uses 1.8544, so the two disagree, and `hardness_study` works on the low values. Check any hardness results or errors already obtained with this function. I left the module unchanged.

**Covered:**
- `vickers_hardness`: the definition, mean diagonal, scaling, asymmetry limit and NaN.
- `error_report`: hand-calculated metrics, unequal and unordered specimens, perfect and mean-only predictions.
- `Process`: `from_machine` unit conversion and immutability. Other functions, including `hardness_study`, are not tested.

**Also note:** from reading the code, `error_report` does not filter NaN, so one NaN makes the numeric metrics NaN. With a single specimen, `mae_se` is NaN too.
