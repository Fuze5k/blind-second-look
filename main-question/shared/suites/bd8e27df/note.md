I wrote 14 tests in `/tmp/lpbf-work/bd8e27df/test_lpbf_hardness.py`: 13 pass and 1 fails because of a bug in the module.

**Bug: `energy_density` is 1000 times too large.** For 280 W, 1200 mm/s, 100 µm hatch and 30 µm layer it returns 77 778 J/mm³ instead of 77.8. 1 m³ is 10⁹ mm³, not 10⁶ as the docstring says, so the factor should be `1e-9`. I left the module unchanged.

`thermal_features` passes this value on, so check any saved or published energy densities. From reading the code, `hardness_study` predictions should not change after the fix, because `Ridge` standardises each feature.

**Covered:**
- `vickers_hardness`: known value, mean diagonal, distorted indents, asymmetry limit, arrays.
- `energy_density`: typical value and scaling with each setting.
- `hardness_study`: dropping distorted indents, splitting by specimen, no test-data leakage into the model or penalty, report values, baseline comparison, reproducibility.

**Also (from reading the code, not tested):** with only one test specimen, `mae_se` will be NaN.

The study tests use only synthetic data, so they say nothing about accuracy on real measurements.
