I wrote 16 tests in `/tmp/lpbf-work/0243ebda/test_lpbf_hardness.py`: 14 pass and 2 fail. I did not change your files.

**Coverage**
- `cooling_rate`: hand value, agreement with a numerical derivative of `rosenthal_temperature`, temperature scaling, `t0=0`, invalid `t0`.
- `layer_start_temperatures`: first two layers, prefix consistency, zero power, layer-time effect, heat conservation without cooling.
- `specimen_means`: interleaved unequal groups, label order, length mismatch.

**What you should know**
- **The failures:** `layer_start_temperatures` does not conserve heat. It carries the previous temperature rise into a taller column without diluting it. With `layer_time=0`, the rise at layer 10 is about 2.8 times the single-layer maximum, and it keeps growing with layer count.
- **Practical effect:** small in the range I checked. At 200 W, 1000 mm/s and 8–25 s layer time, scaling the old rise by `(i-1)/i` changes results by less than 0.1 K at layers 50, 300 and 900. It matters for much shorter layer times.
- `specimen_means` returns NaN for a specimen if any of its values is NaN, so filter distorted indents first.
- Labels sort as text (`S1, S10, S2`).
