# lpbf_hardness: names, arguments, units

From the settings of a laser powder bed fusion machine to the microhardness of the printed titanium part.

| Name | Arguments | Gives |
| --- | --- | --- |
| `Material` | conductivity W/(m K), density kg/m^3, heat_capacity J/(kg K), solidus K, liquidus K, absorptivity 0..1 | material constants; `.diffusivity` in m^2/s |
| `TI64` | | `Material` for the titanium alloy Ti-6Al-4V |
| `Process` | power W, speed m/s, hatch m, layer m, preheat K, layer_time s | settings of one build; hatch = distance between tracks, layer = layer thickness |
| `Process.from_machine` | power_w W, speed_mm_s mm/s, hatch_um and layer_um micrometres, preheat_c degrees Celsius, layer_time_s s | a `Process` |
| `rosenthal_temperature` | xi, y, z in m, process, material, t0 K | temperature in K at a point near the laser; xi along the travel direction (positive ahead of the laser), y across, z depth |
| `cooling_rate` | process, material, temperature K (default: solidus), t0 K | cooling rate behind the laser in K/s, positive; t0 = temperature of the part before the laser arrives |
| `melt_pool_size` | process, material, t0 K | width and depth of the melt pool in m |
| `energy_density` | process | volumetric energy density in J/mm^3 |
| `fusion_margin` | process, material, t0 K | below zero, powder between tracks stays unmelted |
| `layer_start_temperatures` | n_layers, process, material | part temperature in K just before each layer 1..n_layers |
| `thermal_features` | process, measured_layer, material | four numbers, named in `FEATURE_NAMES`; energy density in J/mm^3, start temperature in K |
| `vickers_hardness` | d1_um, d2_um = the two diagonals in micrometres, load_kgf kgf, max_asymmetry | Vickers hardness HV; NaN for a distorted indent |
| `specimen_means` | values, specimens (one label per value) | labels and the mean value of each |
| `split_by_specimen` | specimens, test_fraction, seed | row numbers for training and for testing |
| `Ridge` | penalty; `.fit(x, y)`, `.predict(x)` | ridge regression |
| `choose_penalty` | x, y, specimens, candidates, n_folds, seed | one of the candidates, by cross-validation |
| `error_report` | measured, predicted in HV, specimens | dict: mae, rmse, bias, r2, mae_se (standard error of the mae), worst_specimen |
| `synthetic_indents` | n_specimens, n_indents, seed | made-up table for trying the code, not measurements |
| `hardness_study` | table, test_fraction, seed | fits the model and reports its test errors; also baseline_mae, the error without a model |

A specimen is one printed part; several hardness indents are made on each.
