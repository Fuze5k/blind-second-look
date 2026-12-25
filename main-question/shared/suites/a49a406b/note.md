I wrote 15 tests in `/tmp/lpbf-work/a49a406b/test_lpbf_hardness.py`. 13 pass and 2 fail because of a bug in `cooling_rate`. I did not change the module or `INTERFACE.md`.

**Coverage**
- `cooling_rate`: agreement with the Rosenthal field, defaults, scaling, invalid `t0`.
- `error_report`: hand-computed metrics, row order, perfect prediction.
- `hardness_study`: distorted indents dropped, grouped split, report consistency, no test-set influence, reproducibility, beating the baseline on synthetic data.

**What you should know**
- `cooling_rate` uses the full laser power. `rosenthal_temperature` uses absorbed power (`absorptivity * power`), so rates are 0.35 times what they should be for `TI64` (about 2.86 times too low). The fix is `absorbed = material.absorptivity * process.power`. The docstring ("Q the laser power") needs correcting too.
- Hardness predictions should not change with that fix: it only shifts `log10_cooling_rate` by a constant, which standardisation removes. Reported cooling rates and stored features will change.
- With one test specimen, `mae_se` is NaN. With one training specimen, penalty cross-validation is meaningless, but `hardness_study` still returns a result, with only runtime warnings.
