I wrote 14 tests in `/tmp/lpbf-work/f07e2d4a/test_lpbf_hardness.py`, and all pass. Your module and `INTERFACE.md` are unchanged.

**Coverage**
- `vickers_hardness`: hand-calculated value, mean diagonal, load and size scaling, distortion rejection and its limit, arrays.
- `Process`: unit conversion, keyword arguments, immutability.
- `error_report`: each metric by hand with unequal specimen sizes, row order, integer labels.

**Worth knowing**
- `r2` is the squared correlation, as your docstring says, not the coefficient of determination. Predictions that are all 100 HV too high still score 1.0. I tested the documented behaviour; if you report it as R², consider `1 - SSE/SST` or renaming it. `INTERFACE.md` doesn't say which it is.

**Edge cases I probed but did not test**
- `vickers_hardness` returns 347.7 for diagonals of -40, -40, and `inf` for 0, 0. You may want NaN or an error.
- `error_report` gives NaN `r2` for constant predictions, and NaN `mae_se` with one specimen.
- One NaN prediction makes every number NaN, but `worst_specimen` still names a specimen.
