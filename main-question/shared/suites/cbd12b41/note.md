I wrote 18 tests in `/tmp/lpbf-work/cbd12b41/test_lpbf_hardness.py`: 15 pass and 3 fail. The failures point to two problems in `layer_start_temperatures`, which I left unchanged.

**Covered**
- `layer_start_temperatures`: shape, preheat limits, pause and power trends, decay time, energy balance.
- `thermal_features`: values against the formulas, material argument, part above solidus.
- `specimen_means`: grouping, label order, NaN, length mismatch.

**To fix or confirm**
1. **Decay time is 4 times too short.** For a column cooled at the base and insulated on top, the slowest mode gives `tau = 4 H^2 / (pi^2 a)`. The code and docstring omit the 4.
2. **Heat is not conserved.** The old excess is not diluted when the column grows. Assuming new powder arrives at plate temperature, use `excess[i-1] * (i-1)/i + heating`. With no pause, 100 layers currently hold about 5 times the heat put in.

For your example settings (10 s pause) at layer 900, the code gives 427 K; fixing both gives about 450 K. This affects `thermal_features` and any model fitted on them.

**Also**
- One distorted (NaN) indent makes its specimen's mean NaN.
- Labels sort as text (`S10` before `S2`).
