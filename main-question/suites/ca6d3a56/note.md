**Note for the author**

I wrote 16 tests in `/tmp/lpbf-work/ca6d3a56/test_lpbf_hardness.py`. 15 pass and 1 fails.

**Coverage**
- `energy_density`: a hand-calculated value and scaling with power, speed, hatch and layer.
- `vickers_hardness`: the standard formula, load and diagonal scaling, diagonal averaging, NaN for distorted indents and the adjustable limit.
- `Ridge`: agreement with least squares (with and without penalty), an unpenalized intercept, large penalties, unit independence, constant features and prediction using training statistics.

**Bug: `vickers_hardness` reads 7.85% high**

The code computes `2 F / d²`, but Vickers hardness is `2 F sin(68°) / d² = 1.8544 F / d²`. For 40 µm diagonals at 0.3 kgf it returns 375.0 instead of 347.7. The fix is:

```python
hardness = 2.0 * np.sin(np.radians(68.0)) * load_kgf / (mean_um * 0.001) ** 2
```

I left the module unchanged, so `test_vickers_standard_definition` fails until this is fixed.

Recompute any hardness values, fitted models and error reports made with this function. `synthetic_indents` already uses 1.8544, so `hardness_study` on synthetic data is affected by the mismatch too.
