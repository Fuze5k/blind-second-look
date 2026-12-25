I wrote 17 tests in `/tmp/lpbf-work/391f9ca7/test_lpbf_hardness.py`: 14 pass and 3 fail. The module and `INTERFACE.md` are unchanged.

**Coverage**
- `error_report`: hand-computed metrics, bias sign, between-specimen standard error, worst specimen, row order.
- `Ridge`: closed-form solution, zero and huge penalty, feature units, constant feature, range of predictions.
- `choose_penalty`: clean versus noisy data, holding out whole specimens, hardness above 400 HV.

**The bug behind all 3 failures**

`Ridge.predict` silently clips predictions to 300-400 HV. `INTERFACE.md` does not mention this. With the clip disabled in a temporary run, all 17 tests pass.

- Real values outside that range are predicted wrongly.
- `choose_penalty` uses the clipped predictions, so it can pick the wrong penalty (1000 instead of 0.001 on clean data near 450 HV).
- Test errors from `hardness_study` can be distorted, looking better when the true values lie within 300-400.

I suggest removing the clip.

**Also worth knowing (from reading the code, not tested)**
- `r2` is infinite or NaN if all measured values are equal (the warnings in the run).
- `mae_se` is NaN with one specimen. With unequal indent counts, it describes the mean of specimen errors, not the reported per-indent `mae`.
