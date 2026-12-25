I wrote 14 tests in `/tmp/lpbf-work/9544b02b/test_lpbf_hardness.py`. 13 pass and 1 fails. I left the module and `INTERFACE.md` unchanged.

**Coverage**
- `TI64`: plausible ranges for the constants (from my knowledge of handbook values, not checked against a source), and the diffusivity formula.
- `melt_pool_size`: a hand calculation, units, power and speed scaling, `t0`, and agreement with the Rosenthal isotherm at high speed.
- `specimen_means`: grouping, label order, numeric labels, NaN, length mismatch.

**Please check: `TI64.density` is 7900 kg/m^3.** That is a steel value; Ti-6Al-4V is about 4430. This is the failing test.

At 280 W, 1200 mm/s, hatch 100 µm, layer 30 µm, preheat 200 °C, using 4430 changes:
- melt width from 94 to 126 µm (depth from 47 to 63 µm);
- `fusion_margin` from -0.53 (unmelted powder) to +0.14 (fused).

It also affects cooling-independent thermal history (`layer_start_temperatures`) and the features built on it, so rerun any fits or conclusions after correcting it.

**Also note**
- `specimen_means` returns NaN for a specimen with any NaN value, so filter distorted indents first, as `hardness_study` does.
- Labels sort as text (`S1, S10, S2`).
