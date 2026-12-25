**Note to the author**

`/tmp/lpbf-work/731e020c/test_lpbf_hardness.py`: 18 test cases, 15 pass, 3 fail.

**Covered**
- `TI64`: plausible SI ranges and diffusivity.
- `rosenthal_temperature`: hand values, the moving heat equation, source power, symmetry, arrays, `t0`.
- `layer_start_temperatures`: first and second layers, pause and power trends, energy conservation.

**Bug: `layer_start_temperatures` creates energy**

The three failures are the no-cooling energy check at n = 3, 10 and 200. The old mean excess, averaged over height (i-1)·layer, is carried unchanged to height i·layer. At n = 200 the column stores 5.9 times the heat put in.

Suggested fix, assuming new powder arrives at plate temperature:

`excess[i] = (excess[i-1] * (i-1) / i + heating) * np.exp(...)`

I compared this fix with your code outside the test file, at 200 W, 1000 mm/s, 100 µm hatch, 30 µm layer, layer 900:

| Layer time | Rise, current | Rise, fixed |
| --- | --- | --- |
| 10 s | 26.5 K | 26.5 K |
| 1 s | 290 K | 280 K |
| 0.1 s | 2302 K | 1822 K |

The effect is small at 8–25 s pauses but large for short ones or tall parts. It also feeds `thermal_features`.
