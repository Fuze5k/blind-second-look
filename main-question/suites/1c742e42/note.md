I wrote `/tmp/lpbf-work/1c742e42/test_lpbf_hardness.py`: 14 test cases, of which **11 pass and 3 fail**. The failures are a real bug. With a grouped split substituted in memory, all 14 pass. Your files are unchanged.

**Bug:** `split_by_specimen` shuffles row numbers, not specimens, so indents from one part land in both training and test. `test_fraction` then counts rows too. Fix:

```python
labels = np.random.default_rng(seed).permutation(np.unique(specimens))
n_test = max(1, round(test_fraction * len(labels)))
is_test = np.isin(specimens, labels[:n_test])
```

It makes `hardness_study` look better than it is. On synthetic data, averaged over 20 seeds, MAE is 7.8 HV now and 8.6 HV with the fix; R² is 0.61 against 0.47. Recheck any results already reported from real data.

**Covered:** split completeness, separation, size and reproducibility; `TI64` plausibility, diffusivity and immutability; `thermal_features` against hand calculations for layers 1 and 2, heat buildup, custom material, overheating.

**Also:**
- `TI64` tests check plausible ranges, not sources. Please cite yours; density 4200 is below the usual room-temperature value of about 4430 kg/m³.
- `measured_layer=0` raises an unhelpful `IndexError`.
