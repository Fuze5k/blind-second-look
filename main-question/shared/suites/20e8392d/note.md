I wrote 18 tests in `/tmp/lpbf-work/20e8392d/test_lpbf_hardness.py`. **15 pass and 3 fail, because of what I believe is a sign error in `rosenthal_temperature`.**

The code has `exp(-v (r - xi) / 2a)`. With `xi` positive ahead of the laser, it should be `exp(-v (r + xi) / 2a)`. As written, the field is mirrored: 200 µm ahead is about 2628 K, while 200 µm behind is about 400 K (preheat). The docstring formula has the same error. With the sign flipped in an in-memory copy, all 18 pass. I did not change your files.

`cooling_rate` is already correct for the trailing side. `melt_pool_size` and the hardness features do not call the temperature function, so this bug does not affect them. Check any temperature maps or profiles made with it.

The tests cover:
- **`cooling_rate`:** hand-calculated values, defaults, invalid temperatures and agreement with the field.
- **`rosenthal_temperature`:** trailing and side values, direction, symmetry and limits.
- **`split_by_specimen`:** complete rows, no specimen leakage, specimen fraction, seeds and the one-specimen minimum.

Also, `split_by_specimen` returns an empty training set if there is only one specimen or `test_fraction=1`, without raising an error.
