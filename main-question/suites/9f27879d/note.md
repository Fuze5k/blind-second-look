I wrote 15 tests in `/tmp/lpbf-work/9f27879d/test_lpbf_hardness.py`: 13 pass and 2 fail. The module and `INTERFACE.md` are unchanged.

**Coverage**
- **Layer temperatures:** preheat, a hand-calculated second layer, cooling time, build height and energy conservation.
- **Penalty choice:** clear signal, pure noise, specimen-wise folds and seed repeatability.
- **Vickers:** standard formula, mean diagonal, scaling and asymmetry rejection.

**What you should know**
1. **Hardness is 9.81 times too low.** 40 µm at 0.3 kgf gives 35.5 HV instead of 347.7. The factor 0.1891 is for load in newtons; for kgf use 1.8544. This also affects `hardness_study` results on hardness and error scales. `synthetic_indents` already uses 1.8544.
2. **Layer recursion creates energy.** The previous temperature rise carries over to the taller part without the factor `(i-1)/i`. With `layer_time=0`, the rise keeps growing instead of staying constant. At 8–25 s and up to 900 layers, adding the factor changes the result by under 0.5%. It matters more as cooling gets weaker. Please confirm the intended model.
3. **One specimen:** `choose_penalty` emits warnings but still returns the first candidate (0.01). It should probably raise an error.
