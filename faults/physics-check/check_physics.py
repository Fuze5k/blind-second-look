"""Independent checks of pilot/src/lpbf_hardness.py against limits and hand calculations.

Kept outside pilot/ on purpose: whoever writes tests for the pilot should not be handed
these answers. Run: ../../pilot/.venv/bin/python -B check_physics.py
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "pilot" / "src"))
import lpbf_hardness as m  # noqa: E402

FAILED = []


def check(label, got, want, tol):
    off = abs(got - want) / abs(want) if want else abs(got)
    ok = off <= tol
    FAILED.extend([] if ok else [label])
    print(f"{'ok  ' if ok else 'FAIL'} {label}: {got:.6g} against {want:.6g} (off {off:.1e}, allowed {tol:.0e})")


p = m.Process.from_machine(200, 1200, 100, 30, 200, 10)
k, rho, cp = 25.0, 4200.0, 750.0
a = k / (rho * cp)
Q, v, T0 = 0.35 * 200, 1.2, 473.15
T = lambda xi, y, z, pr=p: m.rosenthal_temperature(xi, y, z, pr)  # noqa: E731

# 1 Hand value 100 um behind the source: 70 / (2 pi 25 1e-4) = 4456.34 K above preheat
check("1a rise 100 um behind the source, by hand", float(T(-1e-4, 0, 0)) - T0, 4456.338, 1e-6)
check("1b same point at ten times the speed (must not change)",
      float(T(-1e-4, 0, 0, replace(p, speed=12.0))) - T0, 4456.338, 1e-6)

# 2 The field satisfies steady advection-diffusion in the laser frame: a lap(T) + v dT/dxi = 0
h = 2e-7
for xi, y, z in [(2e-5, 1e-5, 1e-5), (-8e-5, 3e-5, 2e-5), (0, 4e-5, 1e-5)]:
    lap = sum(T(xi + d[0], y + d[1], z + d[2]) + T(xi - d[0], y - d[1], z - d[2]) - 2 * T(xi, y, z)
              for d in np.eye(3) * h) / h**2
    adv = v * (T(xi + h, y, z) - T(xi - h, y, z)) / (2 * h)
    check(f"2  heat equation at ({xi:.0e},{y:.0e},{z:.0e})", float(a * lap), float(-adv), 1e-3)

# 3 Energy balance: conducted + carried heat through a half-sphere below the surface equals Q
for radius in (2e-5, 1e-4):
    u, wu = np.polynomial.legendre.leggauss(400)
    mu, wmu = (u + 1) / 2, wu / 2  # cos of the angle from the z axis, 0..1
    phi = np.arange(400) * 2 * np.pi / 400
    MU, PHI = np.meshgrid(mu, phi, indexing="ij")
    n = np.array([np.sqrt(1 - MU**2) * np.cos(PHI), np.sqrt(1 - MU**2) * np.sin(PHI), MU])
    dr = radius * 1e-5
    grad = (T(*(n * (radius + dr))) - T(*(n * (radius - dr)))) / (2 * dr)
    flux = -k * grad + rho * cp * (T(*(n * radius)) - T0) * (-v) * n[0]
    total = np.sum(flux * wmu[:, None]) * (2 * np.pi / 400) * radius**2
    check(f"3  heat leaving a half-sphere of {radius * 1e6:.0f} um (W)", total, Q, 1e-6)

# 4 Cooling rate against the time derivative of the field at a fixed point of the metal
R = Q / (2 * np.pi * k * (1877 - T0))
dt = 1e-9
slope = float(T(-(R + v * dt), 0, 0) - T(-(R - v * dt), 0, 0)) / (2 * dt)
check("4  cooling rate at the solidus (K/s)", m.cooling_rate(p), -slope, 1e-6)

# 5 Melt pool width against the liquidus isotherm found on the field; exact only for fast lasers
def isotherm_width(pr):
    best, lo_len = 0.0, 0.35 * pr.power / (2 * np.pi * k * (1923 - T0))
    for xi in -np.linspace(0.02, 0.98, 400) * lo_len:
        lo, hi = 0.0, 5e-3
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if T(xi, mid, 0, pr) > 1923 else (lo, mid)
        best = max(best, 2 * lo)
    return best

for speed, tol in ((1.2, 3e-2), (12.0, 3e-3), (120.0, 1e-3)):
    pr = replace(p, speed=speed)
    check(f"5  melt pool width at {speed} m/s (m)", m.melt_pool_size(pr)[0], isotherm_width(pr), tol)

# 6 Fusion margin is zero when two half-circle tracks just melt one layer midway between them
w, d = m.melt_pool_size(p)
midway = np.sqrt(d**2 - (100e-6 / 2) ** 2)
check("6  margin when the layer equals the midway melt depth", 1 + m.fusion_margin(replace(p, layer=midway)), 1, 1e-9)

# 7 Energy density by hand: 200 / (1200 mm/s * 0.1 mm * 0.03 mm) = 55.556 J/mm^3
check("7  energy density, by hand (J/mm^3)", m.energy_density(p), 200 / (1200 * 0.1 * 0.03), 1e-12)

# 8 Column: slowest decay rate from a finite-difference column (cold plate, insulated top)
N, H = 400, 0.03
lap = np.diag(-2.0 * np.ones(N)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
lap[-1, -1] = -1.0  # insulated top
lap[0, 0] = -3.0  # plate temperature at the lower face of the first cell
slowest = -np.linalg.eigvalsh(lap)[-1] * a / (H / N) ** 2
hist = m.layer_start_temperatures(1002, p) - T0  # last entry: 1001 layers standing
height = 1001 * 30e-6
gain = Q / (100e-6 * 1.2) / (rho * cp * height)
used = -np.log(hist[-1] / (hist[-2] + gain)) / 10
check("8a decay rate of a 30 mm column (1/s)", used * (height / H) ** 2, slowest, 1e-4)
# 8b no time to cool: the excess is the plain sum of all heat put in
check("8b no cooling time: sum of heat inputs (K)", (m.layer_start_temperatures(101, replace(p, layer_time=0.0)) - T0)[-1],
      sum(Q / (100e-6 * 1.2) / (rho * cp * i * 30e-6) for i in range(1, 101)), 1e-12)
# 8c steady heat flow q through a slow-growing column: the exact mean excess is q H / (2 k), and the
#    slowest mode carries 8/pi^2 = 0.81 of it. The function gives the value just before a layer,
#    which is half a layer's heating below the mean over the cycle.
exact = Q / (100e-6 * 1.2) / 10 * H / (2 * k)
check("8c mean excess of a 30 mm column (K)", hist[-1] + gain / 2, 8 / np.pi**2 * exact, 2e-2)

# 9 Vickers constant from the geometry of a 136 degree pyramid, and one hand value
check("9a 2 sin(136/2)", 2 * np.sin(np.radians(68)), 1.8544, 1e-4)
check("9b 0.3 kgf, 40 um: 1.8544*0.3/0.0016", float(m.vickers_hardness(40, 40, 0.3)), 347.7, 1e-6)

# 10 Regression and errors against numpy's least squares and a sum done by hand
rng = np.random.default_rng(1)
x, y = rng.normal(size=(40, 3)) * [1, 50, 0.1] + [6, 60, 0.4], rng.normal(340, 10, 40)
ols = np.column_stack([np.ones(40), x]) @ np.linalg.lstsq(np.column_stack([np.ones(40), x]), y, rcond=None)[0]
check("10a zero penalty equals ordinary least squares (largest gap)", float(np.max(np.abs(m.Ridge(0.0).fit(x, y).predict(x) - ols))), 0, 1e-8)
model = m.Ridge(3.0).fit(x, y)
z = (x - x.mean(0)) / x.std(0)
grad = -2 * z.T @ (y - model.intercept - z @ model.weights) + 2 * 3.0 * model.weights
check("10b gradient of the stated objective at the solution", float(np.max(np.abs(grad))), 0, 1e-9)
rep = m.error_report([300, 310, 320, 330], [302, 312, 316, 330], ["a", "a", "b", "b"])
for name, want in {"mae": 2.0, "rmse": 6**0.5, "bias": 1e-300, "r2": 1 - 24 / 500, "mae_se": 0.0}.items():
    check(f"10c {name}, by hand", rep[name], 0 if name == "bias" else want, 1e-12)

# 11 Grouped split: no specimen on both sides
t = m.synthetic_indents()
tr, te = m.split_by_specimen(t["specimen"])
check("11 specimens on both sides of the split", len(set(t["specimen"][tr]) & set(t["specimen"][te])), 0, 0)

print("all checks passed" if not FAILED else f"FAILED: {FAILED}")
sys.exit(bool(FAILED))
