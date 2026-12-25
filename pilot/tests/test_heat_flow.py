"""Heat flow: unit conversion, Rosenthal field, cooling rate, melt pool, heat build-up."""

import numpy as np
import pytest
from pytest import approx

import lpbf_hardness as lh
from lpbf_hardness import TI64, Material, Process

# Round numbers that keep hand calculations short: a = 1e-5 m^2/s, rho cp = 2e6 J/(m^3 K).
SIMPLE = Material(
    conductivity=20.0, density=4000.0, heat_capacity=500.0,
    solidus=1300.0, liquidus=1500.0, absorptivity=0.5,
)  # fmt: skip


@pytest.fixture
def process():
    return Process.from_machine(280, 1200, 140, 30, 80, 12)


# --- Material and Process ---


def test_diffusivity():
    assert SIMPLE.diffusivity == approx(1e-5)


def test_from_machine_converts_every_setting_to_si(process):
    assert process.power == approx(280.0)
    assert process.speed == approx(1.2)
    assert process.hatch == approx(140e-6)
    assert process.layer == approx(30e-6)
    assert process.preheat == approx(353.15)
    assert process.layer_time == approx(12.0)


# --- Rosenthal field ---


def test_rosenthal_matches_hand_calculation(process):
    # R = 50 um from the 3-4-0 triangle; R + xi = 80 um; Q = 98 W.
    expected = 353.15 + 98.0 / (2 * np.pi * 25.0 * 50e-6) * np.exp(-1.2 * 80e-6 / (2 * 25 / 3.15e6))
    assert lh.rosenthal_temperature(30e-6, 40e-6, 0.0, process) == approx(expected)


@pytest.mark.parametrize("material", [TI64, SIMPLE])
def test_rosenthal_satisfies_the_moving_heat_equation(process, material):
    """In the frame of the laser a steady field obeys  a * laplacian(T) = -v * dT/dxi."""
    point, h = np.array([-60e-6, 30e-6, 25e-6]), 2e-7

    def temperature(offset):
        return float(lh.rosenthal_temperature(*(point + offset), process, material))

    centre = temperature(np.zeros(3))
    steps = h * np.eye(3)
    laplacian = sum(temperature(s) - 2 * centre + temperature(-s) for s in steps) / h**2
    gradient = (temperature(steps[0]) - temperature(-steps[0])) / (2 * h)
    assert material.diffusivity * laplacian == approx(-process.speed * gradient, rel=1e-3)


def test_rosenthal_heat_leaving_the_source_is_the_absorbed_power(process):
    """Conduction through a small half sphere: -k * dT/dR * 2 pi R^2 = absorbed power."""
    r, h = 2e-6, 1e-8
    # Directly below the source, so xi = 0.
    outer, inner = (float(lh.rosenthal_temperature(0, 0, r + s, process)) for s in (h, -h))
    flow = -TI64.conductivity * (outer - inner) / (2 * h) * 2 * np.pi * r**2
    assert flow == approx(0.35 * 280, rel=0.02)


def test_rosenthal_hot_tail_is_behind_the_laser(process):
    behind = lh.rosenthal_temperature(-100e-6, 0, 0, process)
    ahead = lh.rosenthal_temperature(100e-6, 0, 0, process)
    assert behind > ahead > process.preheat


def test_rosenthal_is_symmetric_across_the_track_and_in_depth(process):
    side = lh.rosenthal_temperature(-50e-6, 40e-6, 0, process)
    assert lh.rosenthal_temperature(-50e-6, -40e-6, 0, process) == approx(side)
    assert lh.rosenthal_temperature(-50e-6, 0, 40e-6, process) == approx(side)


def test_rosenthal_t0_shifts_the_field_and_defaults_to_the_preheat(process):
    default = lh.rosenthal_temperature(-50e-6, 10e-6, 0, process)
    assert lh.rosenthal_temperature(-50e-6, 10e-6, 0, process, t0=553.15) == approx(default + 200)
    assert lh.rosenthal_temperature(0.0, 0.1, 0.0, process) == approx(process.preheat)


def test_rosenthal_is_finite_at_the_source(process):
    at_source = lh.rosenthal_temperature(0, 0, 0, process)
    assert np.isfinite(at_source)
    assert at_source == approx(lh.rosenthal_temperature(0, lh.R_MIN, 0, process))


def test_rosenthal_broadcasts_arrays(process):
    xi, y = np.array([[-80e-6], [-40e-6]]), np.array([0.0, 20e-6, 40e-6])
    field = lh.rosenthal_temperature(xi, y, 0.0, process)
    assert field.shape == (2, 3)
    assert field[1, 2] == approx(lh.rosenthal_temperature(-40e-6, 40e-6, 0.0, process))


# --- Cooling rate ---


def test_cooling_rate_matches_hand_calculation():
    process = Process(power=200, speed=1, hatch=1e-4, layer=3e-5, preheat=300, layer_time=10)
    # 2 pi * 20 * 1 * 1000^2 / (0.5 * 200)
    assert lh.cooling_rate(process, SIMPLE) == approx(2 * np.pi * 2e5)


@pytest.mark.parametrize("material", [TI64, SIMPLE])
@pytest.mark.parametrize(("temperature", "t0"), [(None, None), (1100.0, None), (None, 600.0)])
def test_cooling_rate_is_the_slope_of_the_rosenthal_field(process, material, temperature, t0):
    level = material.solidus if temperature is None else temperature
    start = process.preheat if t0 is None else t0
    # On the centre line behind the laser the exponential is 1, so T - T0 = Q / (2 pi k R).
    absorbed = material.absorptivity * process.power
    r = absorbed / (2 * np.pi * material.conductivity * (level - start))
    h = r * 1e-4
    here, front, back = (
        float(lh.rosenthal_temperature(x, 0, 0, process, material, t0)) for x in (-r, -r + h, -r - h)
    )
    assert here == approx(level)
    # A fixed point of the metal moves backwards at the laser speed.
    slope = process.speed * (front - back) / (2 * h)
    assert lh.cooling_rate(process, material, temperature, t0) == approx(slope, rel=1e-5)


@pytest.mark.parametrize("t0", [TI64.solidus, TI64.solidus + 50])
def test_cooling_rate_rejects_a_part_already_at_the_temperature(process, t0):
    with pytest.raises(ValueError, match="above t0"):
        lh.cooling_rate(process, t0=t0)


# --- Melt pool, energy density, fusion margin ---


def test_melt_pool_matches_hand_calculation():
    process = Process(power=200, speed=1, hatch=1e-4, layer=3e-5, preheat=500, layer_time=10)
    # Q = 100 W, rho cp (T_liquidus - T0) = 2e9 J/m^3.
    width, depth = lh.melt_pool_size(process, SIMPLE)
    assert width == approx(np.sqrt(4e-7 / (np.pi * np.e)))
    assert depth == approx(width / 2)


def test_melt_pool_edge_reaches_just_the_liquidus_for_a_fast_laser():
    fast = Process(power=280, speed=50, hatch=1e-4, layer=3e-5, preheat=400, layer_time=10)
    width, depth = lh.melt_pool_size(fast)
    xi = -np.geomspace(1e-7, 5e-2, 20001)
    assert lh.rosenthal_temperature(xi, width / 2, 0, fast).max() == approx(TI64.liquidus, rel=0.02)
    assert lh.rosenthal_temperature(xi, 0, depth, fast).max() == approx(TI64.liquidus, rel=0.02)


def test_melt_pool_grows_on_a_hotter_part(process):
    # A quarter of the remaining rise to the liquidus doubles the width.
    hot = TI64.liquidus - (TI64.liquidus - process.preheat) / 4
    assert lh.melt_pool_size(process, t0=hot)[0] == approx(2 * lh.melt_pool_size(process)[0])


def test_energy_density_in_joule_per_cubic_millimetre():
    # 300 W / (1000 mm/s * 0.1 mm * 0.03 mm) = 100 J/mm^3
    assert lh.energy_density(Process.from_machine(300, 1000, 100, 30, 80, 10)) == approx(100.0)


@pytest.mark.parametrize(
    ("hatch_share", "layer_share", "margin"),
    [(0.6, 0.8, 0.0), (0.5, 0.5, 0.5), (0.3, 0.1, 0.9), (1.0, 0.5, -0.25)],
)
def test_fusion_margin(hatch_share, layer_share, margin):
    """Hatch is compared with the width of the melt pool, layer thickness with its depth."""
    settings = dict(power=200, speed=1, preheat=400, layer_time=10)
    width, depth = lh.melt_pool_size(Process(hatch=1e-4, layer=3e-5, **settings), SIMPLE, t0=600)
    process = Process(hatch=hatch_share * width, layer=layer_share * depth, **settings)
    assert lh.fusion_margin(process, SIMPLE, t0=600) == approx(margin, abs=1e-12)


# --- Heat build-up ---


def test_layer_start_temperatures_match_hand_calculation():
    # tau of a one-layer column is 4 L^2 / (pi^2 a); the layer time is set to half of it.
    layer = 1e-4
    tau_1 = 4 * layer**2 / (np.pi**2 * 1e-5)
    process = Process(
        power=20, speed=1, hatch=1e-4, layer=layer, preheat=400, layer_time=tau_1 / 2
    )
    # Q / (h v) = 1e5 J/m^2, spread over one layer: 1e5 / (2e6 * 1e-4) = 500 K.
    # tau grows with the square of the height: decay exponents 1/2, 1/8, 1/18.
    second = 500 * np.exp(-1 / 2)
    third = (second + 500 / 2) * np.exp(-1 / 8)
    fourth = (third + 500 / 3) * np.exp(-1 / 18)
    assert lh.layer_start_temperatures(4, process, SIMPLE) == approx(
        [400, 400 + second, 400 + third, 400 + fourth]
    )


def test_layer_start_temperatures_count_layers_from_one(process):
    assert lh.layer_start_temperatures(1, process) == approx([process.preheat])
    long, short = (lh.layer_start_temperatures(n, process) for n in (800, 300))
    assert len(long) == 800
    assert long[:300] == approx(short)


def test_heat_builds_up_in_a_tall_part_and_less_with_longer_pauses():
    quick, slow = (Process.from_machine(280, 1200, 100, 30, 80, t) for t in (8, 25))
    hot, cool = (lh.layer_start_temperatures(900, p) for p in (quick, slow))
    assert np.all(np.diff(hot) >= 0)
    assert hot[-1] > cool[-1] > slow.preheat + 1


# --- Features ---


@pytest.mark.parametrize("material", [TI64, SIMPLE])
def test_thermal_features_use_the_temperature_of_the_measured_layer(material):
    process = Process.from_machine(280, 1200, 100, 30, 80, 8)
    start = lh.layer_start_temperatures(1000, process, material)[699]
    assert start > process.preheat + 10  # otherwise the test could not tell it from the preheat
    features = dict(zip(lh.FEATURE_NAMES, lh.thermal_features(process, 700, material), strict=True))
    rate = lh.cooling_rate(process, material, t0=start)
    assert features["start_temperature"] == approx(start)
    assert 10 ** features["log10_cooling_rate"] == approx(rate)
    assert features["fusion_margin"] == approx(lh.fusion_margin(process, material, t0=start))
    assert features["energy_density"] == approx(280 / (1200 * 0.1 * 0.03))


def test_thermal_features_of_the_first_layer_start_at_the_preheat(process):
    assert lh.thermal_features(process, 1)[3] == approx(process.preheat)
