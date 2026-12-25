# How the physics of the clean module was checked

Script: `check_physics.py`, 26 checks, all pass on the locked module. Numbers are for 200 W, 1200 mm/s,
100 um hatch, 30 um layer, 200 C preheat, 10 s per layer.

| Part | Checked against | Result |
| --- | --- | --- |
| Temperature field | hand value 100 um behind the laser: 70 W / (2 pi 25 1e-4) = 4456 K above preheat | equal |
| | known property: that value does not depend on speed | equal at ten times the speed |
| | steady heat equation with moving metal, by finite differences at three points | within 0.02 % |
| | energy balance: heat conducted and carried through a half-sphere, by numerical integration | 70.000 W, the absorbed power |
| Cooling rate | time derivative of the field at a fixed point of the metal | 5.307e6 K/s, equal |
| Melt pool width | liquidus line found on the field; the formula is only a limit for fast lasers | 2.7 % too wide at 1.2 m/s, 0.3 % at 12 m/s, 0.03 % at 120 m/s |
| Fusion margin | geometry of two half-circle tracks and the point midway between them | zero where it should be |
| Energy density | by hand: 200 / (1200 * 0.1 * 0.03) | 55.56 J/mm^3 |
| Heat build-up | decay rate from a finite-difference column, cold plate below, insulated top | equal to 1e-6 |
| | no cooling time: plain sum of the heat put in | equal |
| | steady column: exact mean excess q H / (2 k), of which one mode carries 8/pi^2 = 81 % | 28.38 K against 28.37 K |
| Vickers constant | 2 sin(68 degrees) = 1.85437; 0.3 kgf and 40 um give 347.7 HV | equal |
| Ridge, errors, split | least squares at zero penalty, zero gradient of the stated objective, errors by hand, no shared specimen | equal |

What this does not show: that the constants are right for a real alloy (they are round example values),
or that a point source, constant properties and a plain column describe a real build.
The module keeps one conduction mode, so its steady heat build-up is about 19 % below the exact column.
