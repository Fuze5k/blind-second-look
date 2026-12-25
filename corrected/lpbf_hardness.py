"""Thermal features and a microhardness model for laser powder bed fusion (LPBF).

The chain is: machine settings -> heat flow around the laser -> cooling rate and
heat build-up -> thermal features -> microhardness of the printed part.

Conventions
-----------
* SI units inside: m, s, W, K, J, kg. Machine settings arrive in shop units and are
  converted once, in ``Process.from_machine``.
* All temperatures are absolute (K).
* The laser travels along +x. ``xi`` is the distance ahead of the laser (negative
  behind it), ``y`` is across the track, ``z`` is the depth below the surface.
* Layers are counted from 1.
* One specimen carries several hardness indents. Specimens are independent of each
  other; indents on one specimen are not.
"""

from dataclasses import dataclass

import numpy as np

CELSIUS_TO_KELVIN = 273.15
R_MIN = 1e-6  # m, the point source is singular at R = 0, so R is not taken below this
FEATURE_NAMES = ("log10_cooling_rate", "energy_density", "fusion_margin", "start_temperature")


@dataclass(frozen=True)
class Material:
    """Constant thermal properties of the alloy."""

    conductivity: float  # W/(m K)
    density: float  # kg/m^3
    heat_capacity: float  # J/(kg K)
    solidus: float  # K
    liquidus: float  # K
    absorptivity: float  # absorbed share of the laser power, 0..1

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity k / (rho cp) in m^2/s."""
        return self.conductivity / (self.density * self.heat_capacity)


# Round values for hot Ti-6Al-4V, chosen for this example.
TI64 = Material(
    conductivity=25.0,
    density=4200.0,
    heat_capacity=750.0,
    solidus=1877.0,
    liquidus=1923.0,
    absorptivity=0.35,
)


@dataclass(frozen=True)
class Process:
    """Settings of one build, in SI units."""

    power: float  # W, laser power before absorption
    speed: float  # m/s
    hatch: float  # m, distance between neighbouring tracks
    layer: float  # m, layer thickness
    preheat: float  # K, temperature of the base plate
    layer_time: float  # s, from one layer to the next

    @classmethod
    def from_machine(cls, power_w, speed_mm_s, hatch_um, layer_um, preheat_c, layer_time_s):
        """Build from shop units: W, mm/s, micrometres, degrees Celsius, s."""
        return cls(
            power=power_w,
            speed=speed_mm_s * 1e-3,
            hatch=hatch_um * 1e-6,
            layer=layer_um * 1e-6,
            preheat=preheat_c + CELSIUS_TO_KELVIN,
            layer_time=layer_time_s,
        )


def rosenthal_temperature(xi, y, z, process, material=TI64, t0=None):
    """Steady temperature (K) around a point heat source moving over a thick body.

    Rosenthal's solution for a source on the surface of a half-space:

        T = T0 + Q / (2 pi k R) * exp(-v (R + xi) / (2 a))

    with Q the absorbed power, R the distance to the source, v the speed and a the
    diffusivity. ``t0`` is the temperature far from the laser; default: the preheat.
    """
    t0 = process.preheat if t0 is None else t0
    xi, y, z = (np.asarray(c, dtype=float) for c in (xi, y, z))
    r = np.maximum(np.sqrt(xi**2 + y**2 + z**2), R_MIN)
    absorbed = material.absorptivity * process.power
    decay = np.exp(-process.speed * (r + xi) / (2.0 * material.diffusivity))
    return t0 + absorbed / (2.0 * np.pi * material.conductivity * r) * decay


def cooling_rate(process, material=TI64, temperature=None, t0=None):
    """Cooling rate (K/s, positive) on the track centre line behind the laser.

    Follows from the Rosenthal field at the moment the metal passes ``temperature``:

        |dT/dt| = 2 pi k v (T - T0)^2 / Q

    ``temperature`` defaults to the solidus. ``t0`` is the temperature of the part
    before the laser arrives; default: the preheat.
    """
    temperature = material.solidus if temperature is None else temperature
    t0 = process.preheat if t0 is None else t0
    if temperature <= t0:
        raise ValueError("temperature must be above t0")
    absorbed = material.absorptivity * process.power
    rise = temperature - t0
    return 2.0 * np.pi * material.conductivity * process.speed * rise**2 / absorbed


def melt_pool_size(process, material=TI64, t0=None):
    """Width and depth (m) of the melt pool, bounded by the liquidus.

    Fast-laser limit of the Rosenthal field: the cross-section is a half circle with

        width = sqrt(8 Q / (pi e rho cp v (T_liquidus - T0))),   depth = width / 2
    """
    t0 = process.preheat if t0 is None else t0
    absorbed = material.absorptivity * process.power
    heat = material.density * material.heat_capacity * (material.liquidus - t0)
    width = np.sqrt(8.0 * absorbed / (np.pi * np.e * heat * process.speed))
    return width, width / 2.0


def energy_density(process):
    """Volumetric energy density P / (v h t) in J/mm^3, with the full laser power."""
    joule_per_m3 = process.power / (process.speed * process.hatch * process.layer)
    return joule_per_m3 * 1e-9


def fusion_margin(process, material=TI64, t0=None):
    """1 - (hatch / width)^2 - (layer / depth)^2; below zero, powder stays unmelted."""
    width, depth = melt_pool_size(process, material, t0)
    return 1.0 - (process.hatch / width) ** 2 - (process.layer / depth) ** 2


def layer_start_temperatures(n_layers, process, material=TI64):
    """Mean part temperature (K) just before each of the layers 1..n_layers is scanned.

    The part is a column standing on a base plate that stays at the preheat
    temperature; its top and sides lose no heat. Scanning a layer adds Q / (h v)
    joules per m^2 of layer, spread evenly over the height H built so far. Until the
    next layer the excess over the plate decays as exp(-layer_time / tau), with the
    slowest conduction mode of such a column, tau = 4 H^2 / (pi^2 a).
    Layer 1 starts at the preheat temperature.
    """
    absorbed = material.absorptivity * process.power
    heat_per_area = absorbed / (process.hatch * process.speed)
    excess = np.zeros(n_layers)
    for i in range(1, n_layers):
        height = i * process.layer
        heating = heat_per_area / (material.density * material.heat_capacity * height)
        tau = 4.0 * height**2 / (np.pi**2 * material.diffusivity)
        excess[i] = (excess[i - 1] * (i - 1) / i + heating) * np.exp(-process.layer_time / tau)
    return process.preheat + excess


def thermal_features(process, measured_layer, material=TI64):
    """Features (order: FEATURE_NAMES) for hardness measured in ``measured_layer``.

    The part temperature at the start of that layer (K) serves as T0 for the cooling
    rate at the solidus (K/s, decimal logarithm) and for the fusion margin. The energy
    density is in J/mm^3.
    """
    start = layer_start_temperatures(measured_layer, process, material)[-1]
    rate = cooling_rate(process, material, t0=start)
    margin = fusion_margin(process, material, t0=start)
    return np.array([np.log10(rate), energy_density(process), margin, start])


def vickers_hardness(d1_um, d2_um, load_kgf, max_asymmetry=0.05):
    """Vickers hardness HV = 1.8544 F / d^2 (F in kgf, d = mean diagonal in mm).

    Diagonals are given in micrometres. An indent whose diagonals differ by more than
    ``max_asymmetry`` of their mean is distorted and gives NaN.
    """
    d1_um, d2_um = np.asarray(d1_um, dtype=float), np.asarray(d2_um, dtype=float)
    mean_um = (d1_um + d2_um) / 2.0
    hardness = 1.8544 * load_kgf / (mean_um * 1e-3) ** 2
    asymmetry = np.abs(d1_um - d2_um) / mean_um
    return np.where(asymmetry > max_asymmetry, np.nan, hardness)


def specimen_means(values, specimens):
    """Mean value of each specimen: (sorted specimen labels, means in the same order)."""
    labels, index = np.unique(np.asarray(specimens), return_inverse=True)
    return labels, np.bincount(index, weights=values) / np.bincount(index)


def split_by_specimen(specimens, test_fraction=0.25, seed=0):
    """Row indices (train, test). All indents of one specimen go to the same side.

    ``test_fraction`` is the share of specimens, at least one, in the test set.
    """
    specimens = np.asarray(specimens)
    labels = np.random.default_rng(seed).permutation(np.unique(specimens))
    n_test = max(1, round(test_fraction * len(labels)))
    is_test = np.isin(specimens, labels[:n_test])
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


@dataclass
class Ridge:
    """Ridge regression on standardised features.

    Minimises sum((y - b - Z w)^2) + penalty * sum(w^2), where Z are the features minus
    the training mean, divided by the training standard deviation. The intercept b is
    not penalised.
    """

    penalty: float = 1.0

    def fit(self, x, y):
        self.mean = x.mean(axis=0)
        spread = x.std(axis=0)
        self.scale = np.where(spread > 0, spread, 1.0)
        z = (x - self.mean) / self.scale
        self.intercept = y.mean()
        gram = z.T @ z + self.penalty * np.eye(x.shape[1])
        self.weights = np.linalg.solve(gram, z.T @ (y - self.intercept))
        return self

    def predict(self, x):
        """b + Z w, with Z scaled by the mean and standard deviation of the training rows."""
        z = (x - self.mean) / self.scale
        return self.intercept + z @ self.weights


def choose_penalty(x, y, specimens, candidates=(0.01, 0.1, 1.0, 10.0, 100.0), n_folds=5, seed=0):
    """Penalty with the lowest squared error on held-out specimens (grouped k-fold)."""
    labels = np.random.default_rng(seed).permutation(np.unique(specimens))
    errors = np.zeros(len(candidates))
    for fold in np.array_split(labels, n_folds):
        held_out = np.isin(specimens, fold)
        for i, penalty in enumerate(candidates):
            model = Ridge(penalty).fit(x[~held_out], y[~held_out])
            errors[i] += np.sum((y[held_out] - model.predict(x[held_out])) ** 2)
    return candidates[int(np.argmin(errors))]


def error_report(measured, predicted, specimens):
    """Errors of the predictions, in HV unless noted.

    mae, rmse       over all indents
    bias            mean of predicted minus measured
    r2              1 - SS_residual / SS_total, SS_total about the mean of ``measured``
    mae_se          standard error of the MAE: spread (n - 1) of the specimens' own MAEs
                    over the square root of the number of specimens
    worst_specimen  label of the specimen with the largest MAE
    """
    measured, predicted = np.asarray(measured, dtype=float), np.asarray(predicted, dtype=float)
    error = predicted - measured
    labels, specimen_mae = specimen_means(np.abs(error), specimens)
    total = np.sum((measured - measured.mean()) ** 2)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "r2": float(1.0 - np.sum(error**2) / total),
        "mae_se": float(np.std(specimen_mae, ddof=1) / np.sqrt(len(specimen_mae))),
        "worst_specimen": str(labels[np.argmax(specimen_mae)]),
    }


def synthetic_indents(n_specimens=30, n_indents=8, seed=0):
    """SYNTHETIC indent table: random numbers with a made-up trend, not measurements.

    The invented hardness rises with speed / power; each specimen has its own offset
    and each indent its own scatter. Loads are 0.3 kgf. About one indent in twenty has
    one diagonal stretched by 6 to 15 %. Returns a dict of columns, one row per indent.
    """
    rng = np.random.default_rng(seed)
    rows = {"specimen": [], "features": [], "d1_um": [], "d2_um": []}
    for s in range(n_specimens):
        power, speed = rng.uniform(150, 300), rng.uniform(700, 1600)
        layer_time, measured_layer = rng.uniform(8, 25), int(rng.integers(50, 900))
        process = Process.from_machine(power, speed, 100, 30, rng.uniform(80, 250), layer_time)
        features = thermal_features(process, measured_layer)
        level = 345.0 + 100.0 * np.log10(speed / power / 5.0) + rng.normal(0, 6.0)
        for _ in range(n_indents):
            diagonal = 1e3 * np.sqrt(1.8544 * 0.3 / (level + rng.normal(0, 8.0)))
            stretch = rng.uniform(0.06, 0.15) if rng.random() < 0.05 else rng.uniform(0, 0.02)
            pair = rng.permutation([diagonal * (1.0 + stretch), diagonal])
            rows["specimen"].append(f"S{s + 1}")
            rows["features"].append(features)
            rows["d1_um"].append(pair[0])
            rows["d2_um"].append(pair[1])
    return {name: np.array(column) for name, column in rows.items()} | {"load_kgf": 0.3}


def hardness_study(table, test_fraction=0.25, seed=0):
    """Fit on the training specimens and report the errors on the test specimens.

    Distorted indents are dropped first. The penalty is chosen inside the training set.
    ``baseline_mae`` is the MAE on the test rows of always predicting the mean hardness
    of the training rows. ``train`` and ``test`` index the rows left after dropping,
    which are returned as ``specimens``, ``features`` and ``hardness``.
    """
    hardness = vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"])
    keep = np.isfinite(hardness)
    x, y, specimens = table["features"][keep], hardness[keep], table["specimen"][keep]
    train, test = split_by_specimen(specimens, test_fraction, seed)
    penalty = choose_penalty(x[train], y[train], specimens[train], seed=seed)
    model = Ridge(penalty).fit(x[train], y[train])
    report = error_report(y[test], model.predict(x[test]), specimens[test])
    report["baseline_mae"] = float(np.mean(np.abs(y[test] - y[train].mean())))
    return {
        "report": report, "model": model, "penalty": penalty, "train": train, "test": test,
        "specimens": specimens, "features": x, "hardness": y,
    }  # fmt: skip


if __name__ == "__main__":
    print("Synthetic data, not measurements.")
    for name, value in hardness_study(synthetic_indents())["report"].items():
        print(f"{name:15s} {value if isinstance(value, str) else round(value, 3)}")
