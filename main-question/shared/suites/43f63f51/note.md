**To the author of `lpbf_hardness.py`**

`test_lpbf_hardness.py` (in `/tmp/lpbf-work/43f63f51`) has 21 test cases: 20 pass, 1 fails.

**Covered**
- `TI64`: constants, diffusivity, immutability.
- `cooling_rate`: hand-calculated value, agreement with a numerical derivative of the Rosenthal field, defaults, scaling, `t0` override, invalid temperatures.
- `Ridge`: the documented objective, exact recovery at zero penalty, reuse of training scaling, independence of feature units, constant features.

**Things to know**
1. **Bug (the failing test):** `Ridge.fit` detects a constant column with `std > 0`. Ten copies of 0.1 have std 1.4e-17 from rounding, so that column is divided by it. Changing the feature by 1 then predicts about 1.8e18 instead of about 300. Whether this happens depends on the value and row count. A likely fix is to test `np.ptp(x, axis=0) > 0` and use scale 1 otherwise.
2. **Design concern:** the intercept is penalised, as documented, so predictions shrink toward 0 HV. For a constant 350 HV and 100 rows, penalty 1 predicts 346.5, penalty 10 predicts 318 and penalty 100 predicts 175. I recommend not penalising the intercept. That changes the documented objective, so one test would need updating.

I did not change the module or `INTERFACE.md`.
