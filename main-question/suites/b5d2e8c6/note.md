I wrote 16 tests in `/tmp/lpbf-work/b5d2e8c6/test_lpbf_hardness.py`. 15 pass and 1 fails because of a bug in the module.

**Coverage**
- `vickers_hardness`: known values, load and diagonal scaling, rejection of distorted indents, the threshold, arrays.
- `specimen_means`: grouping, label order, integer input, length mismatch.
- `Ridge`: least squares and closed-form checks, large penalty, feature units, constant columns, unchanged inputs.

**Bug to fix:** `vickers_hardness` rejects a distorted indent only when `d1 > d2`. `(44, 40)` gives NaN, but `(40, 44)` gives HV 315. The asymmetry needs an absolute value:

```python
np.where(np.abs(asymmetry) > max_asymmetry, np.nan, hardness)
```

In the default synthetic table, 1 of 5 distorted indents slips through into `hardness_study`. Check any real results produced with this function, and rerun them after the fix.

**Also worth knowing**
- `specimen_means` does not skip NaN: one rejected indent makes its specimen's mean NaN, so filter first.
- Labels come back sorted as text (`S1, S10, S2`).
- `Ridge(0.0)` with a constant column raises `LinAlgError`.

I did not change the module or `INTERFACE.md`.
