I wrote 16 tests in `/tmp/lpbf-work/d07065ce/test_lpbf_hardness.py`. On your current code, 12 pass and 4 fail. I did not change the module.

**Coverage**
- `rosenthal_temperature`: exact values, direction, symmetry, the source point, agreement with `cooling_rate`.
- `layer_start_temperatures`: hand calculation, limits, pause length, energy balance.
- `hardness_study`: specimen separation, dropped indents, no test-data leakage into the fit, report values, reproducibility.

**Two bugs**
1. `rosenthal_temperature` has the travel direction reversed (3 failures). With `xi` positive ahead, the exponent needs `(r + xi)`, not `(r - xi)`.
2. `layer_start_temperatures` does not conserve energy (1 failure). Old excess heat is not diluted as the part grows. I suggest `excess[i - 1] * (i - 1) / i + heating`. At zero pause, 500 layers give a 50,302 K rise; the limit is 7,407 K. At pauses of 8–25 s (200 W, 1000 mm/s, up to 900 layers) the difference at the layers I checked was at most 0.1 K.

With both changes applied in memory only, all 16 tests pass.

**Also:** with 4 or 5 specimens only one is held out, so `mae_se` is NaN.
