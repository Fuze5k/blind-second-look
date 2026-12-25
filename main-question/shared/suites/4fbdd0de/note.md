I wrote 13 tests in `/tmp/lpbf-work/4fbdd0de/test_lpbf_hardness.py`: 12 pass and 1 fails. The module and `INTERFACE.md` are unchanged.

**Coverage**
- `specimen_means`: label order, unequal and interleaved groups, integer input, length mismatch.
- `vickers_hardness`: known value, mean diagonal, arrays, the 5 % limit, distortion in both directions.
- `choose_penalty`: clean and uninformative data, grouping by specimen, a hand-computed cross-validation, reproducibility, unchanged inputs, more folds than specimens.

**Things you should know**
1. **Likely bug (the failing test):** `vickers_hardness` rejects an indent only when `d1` is the longer diagonal. `(44, 40)` gives NaN, but `(40, 44)` gives 315 HV. The docstring says "first exceeds the second", so the code matches it literally, but distortion should not depend on recording order. The likely fix is `np.abs(d1_um - d2_um) / mean_um`, plus a docstring update.
2. On `synthetic_indents()` with default settings, 4 distorted indents are dropped and 1 slips through into `hardness_study`. Rerun any results from real data after a fix.
3. `choose_penalty` does not check for NaN. A NaN in `y` should make it silently return the first candidate (from reading the code, not tested).
