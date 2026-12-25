I wrote 16 tests (counting parametrized cases) in `/tmp/lpbf-work/646a8088/test_lpbf_hardness.py`: **14 pass, 2 fail**. I did not change the module.

**Coverage**
- `specimen_means`: grouping of interleaved rows, label order, integer input, NaN, unequal lengths.
- `energy_density`: a hand-calculated value and proportionality to power, speed, hatch and layer.
- `cooling_rate`: agreement with a numerical derivative of your `rosenthal_temperature`, defaults, scaling and invalid temperatures.

**Bug: `cooling_rate` omits absorptivity**

It has `absorbed = process.power`. It should be `material.absorptivity * process.power`, as in the other thermal functions. For Ti-6Al-4V, the returned rates are 0.35 times the correct values (about 2.9 times too low). The two failing tests show this and should pass once it is fixed.

Check any cooling rates you have already reported. With one material, the error only shifts `log10_cooling_rate` by a constant, so a model refitted by `hardness_study` should predict the same. Refit any saved model after the fix.

**Also note**
- `specimen_means` gives NaN for a whole specimen if any of its values is NaN, so filter distorted indents first.
- Text labels sort as text (`S10` before `S2`).
