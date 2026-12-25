`/tmp/lpbf-work/98d001e8/test_lpbf_hardness.py` has 16 tests: 13 pass and 3 fail.

**Covered**
- `choose_penalty`: exact linear data, holding out whole specimens, candidate order, fewer specimens than folds.
- `energy_density`: a known value and scaling with each setting.
- `rosenthal_temperature`: surface solution, agreement with `cooling_rate` and `melt_pool_size`, symmetry, far field, finite value at the source.

**Bug to fix:** `rosenthal_temperature` divides by `4*pi*k*r`, the point source in an infinite body. For a source on the surface of the part it should be `2*pi*k*r`, so the temperature rise is currently half what it should be.

The three failures show this:
- The surface solution does not match.
- The cooling rate from its slope is twice `cooling_rate`.
- The melt width is about 80 µm, against 120 µm from `melt_pool_size`.

All three pass with `2*pi`, which I tried in memory only; your module is unchanged. Within the module, `thermal_features` and `hardness_study` do not call this function, but check any results or plots that use it directly.

**Minor, from reading the code (not tested):** with only one specimen, `choose_penalty` would silently return the first candidate instead of raising an error.
