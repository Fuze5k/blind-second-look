I wrote 16 tests in `/tmp/lpbf-work/0f51e9e3/test_lpbf_hardness.py`: 15 pass and 1 fails. I did not change the module or `INTERFACE.md`.

**Coverage**
- `specimen_means`: unbalanced and interleaved rows, label order, NaN, length mismatch.
- `vickers_hardness`: known values, mean diagonal, the asymmetry limit, missing diagonal.
- `Ridge`: least squares and closed-form checks, large penalty, feature units, constant features, the 300–400 limit.

**What you should know**
1. **Bug (the failing test):** in `Ridge.fit`, a constant feature such as 0.1 gets a standard deviation of about 3e-17, not 0, so `spread > 0` misses it. When that feature changes at prediction time, the output is wrong (here every prediction became 300). A tolerance relative to the feature's size, or checking `np.ptp(x, axis=0) == 0`, would fix it.
2. **Clipping:** `predict` silently limits results to 300–400 HV; a fit to 200–220 HV predicts 300. This also affects `choose_penalty` and the error report. `INTERFACE.md` does not mention it. Is it intended? My test pins the current behavior.
3. `vickers_hardness(-40, -40, 0.3)` returns 347.7 instead of rejecting negative diagonals.
4. Specimen labels sort as strings (`S1, S10, S2`).
