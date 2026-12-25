I wrote 17 tests in `/tmp/lpbf-work/13ac18f5/test_lpbf_hardness.py`: 14 pass and 3 fail. The failures look like real problems in the module, which I left unchanged.

**Covered**
- `rosenthal_temperature`: heat flux, consistency with `cooling_rate`, symmetry, far field and `t0`, the source point, array broadcasting.
- `layer_start_temperatures`: first and second layers, layer-time trend, consistency across build heights, energy balance.
- `energy_density`: hand value and scaling.

**What you should know**
1. `rosenthal_temperature` gives half the expected temperature rise. A surface source on a half-space needs `Q / (2 pi k R)`, not `4 pi k R` (also wrong in the docstring). `cooling_rate` already assumes `2 pi`. This causes two failures.
2. `layer_start_temperatures` creates heat. Old excess temperature is kept while the column grows, so each new layer arrives already hot. With zero layer time, layer 100 holds about 5 times the heat supplied. If new powder arrives at plate temperature, scale the old excess by `(i-1)/i` before decay. This changes `thermal_features`, so refit any model built on it.
