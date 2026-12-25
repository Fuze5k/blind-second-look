I wrote 16 tests in `/tmp/lpbf-work/99d21f5d/test_lpbf_hardness.py`: 13 pass, 3 fail because of one bug. I did not change your files.

**Coverage**
- `Process`: unit conversions and immutability.
- `thermal_features`: hand-calculated values, heat build-up, layer-time effect, overheating error.
- `choose_penalty`: whole specimens held out, agreement with leave-one-specimen-out, clean versus noisy data, repeatability.

**Bug to fix**
`Process.from_machine` does not convert preheat to kelvin. It should store `preheat_c + CELSIUS_TO_KELVIN`; the constant is defined but unused.

For 200 W, 1000 mm/s, hatch 100 um, layer 30 um, 15 s, 200 °C, layer 300:

| | Current | Correct |
|---|---|---|
| Start temperature | 200.7 K | 473.8 K |
| Fusion margin | -0.13 (unmelted powder) | +0.05 |
| log10 cooling rate | 6.80 | 6.65 |

Recompute any features, fits or conclusions obtained through `from_machine`, including the `synthetic_indents` demo.

**Also worth knowing**
- `choose_penalty` with only one specimen silently returns the first candidate (with NumPy warnings). An explicit error would be safer.
- `thermal_features` with `measured_layer=0` raises an unclear `IndexError`; layers count from 1.
