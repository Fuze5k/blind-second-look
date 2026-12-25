To the author: `rosenthal_temperature` has a bug. The exponent is `-v(R + xi)/a`, but it should be `-v(R + xi)/(2a)`. The docstring has the same error.

**Results:** 15 tests in `/tmp/lpbf-work/aae86ebc/test_lpbf_hardness.py`; 11 pass and 4 fail because of this bug.
- The field does not satisfy the moving-source heat equation (2 tests).
- At 2000 W and 10 m/s, its liquidus radius is about 41 µm, while `melt_pool_size` predicts 58 µm (2 tests, width and depth).

With `2a` substituted in memory, all 15 pass. I did not change your module.

**Covered:** unit conversion and immutability in `Process`; the temperature field (centre line behind the source, symmetry, far field, `t0`, source point, arrays); melt pool size (hand calculation, power and speed scaling, preheat, agreement with the field).

**Also note:**
- `melt_pool_size`, `cooling_rate` and `fusion_margin` do not call `rosenthal_temperature`, and their formulas need no change for this fix. Any temperatures you took directly from it are too low off the trailing centre line.
- From reading the code, `melt_pool_size` with `t0` at or above the liquidus returns inf or NaN instead of raising an error as `cooling_rate` does. This is untested.
- `melt_pool_size` is a fast-laser approximation; I compared it with the field only at high speed.
