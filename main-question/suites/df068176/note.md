I added 15 tests in `/tmp/lpbf-work/df068176/test_lpbf_hardness.py`. 14 pass and 1 fails.

**Covered**
- `Process`: unit conversion in `from_machine`, field order, immutability.
- `TI64`: plausible constant ranges (my own bounds, not a reference check), diffusivity, immutability.
- `thermal_features`: shape and names, energy density, a hand calculation of cooling rate and fusion margin for layer 1, use of the measured layer's start temperature, heat build-up, long layer times, wide hatch, a custom material.

**What you should know**
- **Failing test:** `INTERFACE.md` says the start temperature is in K, but `thermal_features` returns °C (100.0 instead of 373.15 for a 100 °C preheat). Either the code or the document needs to change. I left the test failing and did not edit either file.
- If you change the code, check any saved models or other code that uses this column. A `Ridge` model refitted from scratch should predict the same, because it centres each feature.
- `thermal_features(process, 0)` raises an unclear `IndexError`. Layers count from 1, so a `ValueError` would be clearer. I did not write a test for this.
