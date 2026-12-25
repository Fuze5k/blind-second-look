I wrote 17 tests in `/tmp/lpbf-work/cbdbcc18/test_lpbf_hardness.py`: 13 pass and 4 fail. The failures come from a bug in `choose_penalty`.

**Coverage**
- `Process`: unit conversion to SI and immutability.
- `rosenthal_temperature`: hand-calculated values, symmetry, front/back asymmetry, `t0` override (including 0 K), the source point, the far field and array input.
- `choose_penalty`: the returned candidate, exact linear data, pure noise and comparison with an independent leave-one-specimen-out calculation.

**The bug**

`choose_penalty` scores each model on its training rows, not the held-out specimens:

```python
errors[i] += np.sum((y[~held_out] - model.predict(x[~held_out])) ** 2)
```

Both `~held_out` in this line should be `held_out`. Training error favors the weakest regularization, so in practice you get the smallest candidate whatever the data. `hardness_study` uses this function, so rerun any results that depend on its chosen penalty, model or test errors.

With that change applied temporarily in memory, all 17 tests pass. I did not modify your module or `INTERFACE.md`.

I found no failures in the `Process` or `rosenthal_temperature` tests. Other parts of the module are not tested.
