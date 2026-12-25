I wrote 14 tests in `/tmp/lpbf-work/410b4721/test_lpbf_hardness.py`: 12 pass and 2 fail because of a bug in the module, which I did not change.

**Coverage**
- `Ridge`: closed-form values, zero and huge penalty, feature units, constant columns, predicting new rows.
- `choose_penalty`: clean and pure-noise data, specimens never split between fitting and scoring, reproducibility.
- `fusion_margin`: hand calculation, sign, effect of power and part temperature.

**Bug: `Ridge.predict`** centres on the mean of the rows being predicted (`x.mean(axis=0)`), not the training mean (`self.mean`). Its docstring describes this, but it contradicts the class definition of Z. A row's prediction depends on which other rows come with it, and a single row always gets the training mean hardness. Fix:

```python
z = (x - self.mean) / self.scale
```

This also affects `choose_penalty` and `hardness_study`. I applied the fix temporarily in memory and ran the synthetic study with seeds 0–4. For seed 3, the chosen penalty went from 10 to 1 and test MAE from 9.64 to 7.62 HV. Other seeds changed less, and seed 4 got slightly worse. Rerun any results from real data after fixing.
