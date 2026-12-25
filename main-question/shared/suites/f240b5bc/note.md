I wrote 14 tests in `/tmp/lpbf-work/f240b5bc/test_lpbf_hardness.py`. **13 pass and 1 fails.** I changed neither the module nor `INTERFACE.md`.

**Covered**
- `error_report`: each metric against hand-calculated values with unequal specimen sizes, sign of the bias, per-specimen standard error, worst specimen, row order, integer labels, perfect prediction.
- `TI64`: melting range, absorptivity, density, diffusivity formula.
- `Process`: unit conversion, keyword names, immutability.

**Please check: `TI64.density` is 7900 kg/m³**
Ti-6Al-4V is about 4430 kg/m³ at room temperature and somewhat lower when hot; 7900 is typical of steel. The limits in the failing test come from my general knowledge, so confirm them against your source. Density affects diffusivity, melt pool size, fusion margin and layer temperatures, so rerun any fitted results after correcting it.

**Edge cases in `error_report` (tried, not tested, since the intended behaviour isn't specified)**
- One specimen: `mae_se` is NaN, with a warning.
- All measured values equal, with a nonzero error: `r2` is `-inf`.
- A NaN prediction: all numeric results become NaN, and that specimen is named worst.
