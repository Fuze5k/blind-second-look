I wrote 14 tests in `/tmp/lpbf-work/499bf919/test_lpbf_hardness.py`: 9 pass and 5 fail because of one bug. I did not change the module.

**Bug:** `cooling_rate` computes `rise = temperature - process.preheat`; it should be `temperature - t0`. The given `t0` only affects the `ValueError` check. So `thermal_features` ignores heat build-up in `log10_cooling_rate`. With a one-line fix in a temporary copy, all 14 tests passed.

For 200 W, 1000 mm/s, 30 µm layers, 100 °C preheat and 15 s layer time, the rate is too high by 0.4% at layer 400 and 2.2% at layer 900. It will be larger where heat builds up more. After fixing it, rerun any fits or results that used this feature.

**Coverage:** cooling rate (formula, a numerical check against the Rosenthal field, invalid temperatures), layer start temperatures (first three layers, trends, limits), and feature order and values.

**Also:** `thermal_features(..., measured_layer=0)` raises an unclear `IndexError`; consider validating that layers start at 1. The layer heating model itself is checked only for consistency with the code, not against measurements or a reference solution.
