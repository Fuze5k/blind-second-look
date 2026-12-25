I wrote 16 tests in `/tmp/lpbf-work/7c1ca82d/test_lpbf_hardness.py`: 11 pass, 5 fail because of one bug. I did not change your module.

**Coverage**
- `Ridge`: agreement with an independent solution, penalty limits, constant columns, row-independent prediction.
- `thermal_features`: energy density, first layer, cooling rate against the temperature field, trends with layer number and layer time.
- `hardness_study`: split by specimen, dropped indents, reported errors, no test-data leak into the fit, repeatability.

**Bug**

`Ridge.predict` centres with `x.mean(axis=0)` of the rows being predicted instead of `self.mean`. A prediction depends on the rest of the batch, and a single row always returns the intercept. This also affects `choose_penalty` and every `hardness_study` report.

The fix is `z = (x - self.mean) / self.scale`. With it patched in memory, all 16 tests pass. On synthetic data over 20 seeds, mean MAE falls from 9.66 to 8.61 HV, mean absolute bias from 5.48 to 2.71 HV, and the chosen penalty changes in 6 seeds. Rerun any results on real data.

**Also**

With the settings tested, layer 10 starts at exactly preheat, so `start_temperature` can be constant for low measured layers.
