I wrote 20 tests in `/tmp/lpbf-work/6706ebda/test_lpbf_hardness.py`: 18 pass and 2 fail. I left the module unchanged.

**Coverage**
- `split_by_specimen`: every row used once, no specimen on both sides, held-out count, seed behaviour.
- `cooling_rate`: closed form, agreement with the temperature field, preheat trend, invalid `t0`.
- `rosenthal_temperature`: centreline and off-axis values, heat equation, symmetry, limits.

**Bug (the 2 failures)**

`rosenthal_temperature` has `exp(-v*(r+xi)/alpha)`. The moving point source solution is `exp(-v*(r+xi)/(2*alpha))`.

Temperatures off the rear centreline come out too low. In a numerical check (200 W, 1000 mm/s, 200 °C preheat), melt width was about 83 µm with the current code and 116 µm with the fix. `melt_pool_size` gives 120 µm, which agrees with the fix.

`cooling_rate` is unaffected.

**Split edge cases (not tested)**
- `test_fraction=0` still holds out one specimen.
- `test_fraction=1` or more, or only one specimen, leaves training empty without an error.
- `round` rounds halves to even: 25% of 10 specimens gives 2, and 25% of 6 also gives 2.
