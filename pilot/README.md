# lpbf-hardness

A small Python module that goes from the settings of a laser powder bed fusion (LPBF) machine to
the microhardness of the printed titanium part:

machine settings -> heat flow around the laser -> cooling rate and heat build-up -> thermal
features -> ridge regression for hardness -> error report

**All data in this project are synthetic.** `synthetic_indents` draws random numbers around a
made-up trend. Nothing here is a measurement, and the numbers it prints say nothing about real parts.

## Run

```
uv sync
uv run python src/lpbf_hardness.py    # fits the model on synthetic data, prints the error report
uv run pytest                         # runs the tests in tests/
```

Python 3.14, numpy, and pytest for the tests. In a test: `import lpbf_hardness`.

## Conventions

- SI units inside the module. `Process.from_machine` takes shop units (W, mm/s, micrometres,
  degrees Celsius, seconds) and converts them once.
- Temperatures are in kelvin.
- The laser travels along +x. `xi` is the distance ahead of the laser and is negative behind it.
  `y` is across the track, `z` is the depth.
- Layers are counted from 1.
- A specimen carries several hardness indents. Specimens are independent of each other, indents on
  one specimen are not.

## What is in the module

| Name | What it gives |
| --- | --- |
| `Material`, `TI64` | constant thermal properties; `diffusivity` = k / (rho cp) |
| `Process` | power, speed, hatch, layer thickness, preheat, time per layer |
| `rosenthal_temperature` | steady temperature around a point source moving over a thick body |
| `cooling_rate` | cooling rate behind the laser at a given temperature, by default the solidus |
| `melt_pool_size` | melt pool width and depth, fast-laser limit |
| `energy_density` | P / (v h t) in J/mm^3 |
| `fusion_margin` | how far neighbouring tracks are from leaving unmelted powder |
| `layer_start_temperatures` | part temperature before each layer, as heat builds up over the build |
| `thermal_features` | the four features of the regression for one measured layer |
| `vickers_hardness` | HV from two diagonals and the load; distorted indents give NaN |
| `specimen_means` | mean of a quantity per specimen |
| `split_by_specimen` | training and test rows, whole specimens on one side |
| `Ridge` | ridge regression on standardised features, intercept not penalised |
| `choose_penalty` | penalty by grouped cross-validation |
| `error_report` | MAE, RMSE, bias, R2, standard error of the MAE, worst specimen |
| `synthetic_indents` | synthetic indent table |
| `hardness_study` | the whole chain: clean, split, fit on training specimens, report on test specimens |

The formulas and the exact definitions are in the docstrings.

## Constants used for Ti-6Al-4V

Round values for the hot alloy, chosen for this example. Replace them with sourced data before any
real use.

| Property | Value |
| --- | --- |
| thermal conductivity | 25 W/(m K) |
| density | 4200 kg/m^3 |
| heat capacity | 750 J/(kg K) |
| solidus, liquidus | 1877 K, 1923 K |
| absorptivity | 0.35 |

## Limits

- Constant material properties, no latent heat, no keyhole, no powder layer in the heat flow.
- The melt pool formula is a limit for fast lasers.
- The heat build-up model treats the part as a plain column on a base plate and keeps only the
  slowest conduction mode.
- This is example code. Do not use it to qualify parts.

## Origin and licence

Written in December 2026 with an AI assistant (Claude Opus 5.6). MIT licence, see `LICENSE`.
