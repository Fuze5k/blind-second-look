"""Tests for rosenthal_temperature, layer_start_temperatures and energy_density."""

from dataclasses import replace

import numpy as np
import pytest

from lpbf_hardness import (
    TI64,
    Process,
    cooling_rate,
    energy_density,
    layer_start_temperatures,
    rosenthal_temperature,
)

PROCESS = Process.from_machine(200, 1000, 100, 30, 200, 10)


def heat_per_area(p):
    """Absorbed heat per unit area of one scanned layer, J/m^2."""
    return TI64.absorptivity * p.power / (p.hatch * p.speed)


# --- rosenthal_temperature ---


def test_all_absorbed_power_leaves_the_source_into_the_half_space():
    # Nearly still source: -k dT/dr over the hemisphere 2 pi r^2 must equal Q.
    p = replace(PROCESS, speed=1e-9)
    r, dr = 1e-4, 1e-7
    gradient = (
        rosenthal_temperature(0, r + dr, 0, p) - rosenthal_temperature(0, r - dr, 0, p)
    ) / (2 * dr)
    flux = -TI64.conductivity * gradient * 2 * np.pi * r**2
    assert flux == pytest.approx(TI64.absorptivity * p.power, rel=1e-3)


def test_centre_line_behind_laser_agrees_with_cooling_rate():
    xi, dx = -5e-4, 1e-7
    t = rosenthal_temperature(xi, 0, 0, PROCESS)
    slope = (
        rosenthal_temperature(xi + dx, 0, 0, PROCESS)
        - rosenthal_temperature(xi - dx, 0, 0, PROCESS)
    ) / (2 * dx)
    expected = cooling_rate(PROCESS, temperature=float(t))
    assert PROCESS.speed * slope == pytest.approx(expected, rel=1e-4)


def test_symmetric_across_track_and_between_y_and_z():
    t = rosenthal_temperature(-1e-4, 3e-5, 0, PROCESS)
    assert rosenthal_temperature(-1e-4, -3e-5, 0, PROCESS) == pytest.approx(t)
    assert rosenthal_temperature(-1e-4, 0, 3e-5, PROCESS) == pytest.approx(t)


def test_hotter_behind_the_laser_than_ahead():
    behind = rosenthal_temperature(-1e-4, 0, 0, PROCESS)
    ahead = rosenthal_temperature(1e-4, 0, 0, PROCESS)
    assert behind > ahead >= PROCESS.preheat


def test_far_field_is_t0_and_default_is_preheat():
    assert rosenthal_temperature(1.0, 0, 0, PROCESS) == pytest.approx(PROCESS.preheat)
    assert rosenthal_temperature(1.0, 0, 0, PROCESS, t0=700.0) == pytest.approx(700.0)


def test_finite_at_the_source():
    t = rosenthal_temperature(0, 0, 0, PROCESS)
    assert np.isfinite(t) and t > TI64.liquidus


def test_arrays_broadcast():
    xi = np.array([-2e-4, -1e-4, 0.0])
    y = np.array([[0.0], [5e-5]])
    t = rosenthal_temperature(xi, y, 0, PROCESS)
    assert t.shape == (2, 3)
    assert t[1, 0] == pytest.approx(rosenthal_temperature(-2e-4, 5e-5, 0, PROCESS))


# --- layer_start_temperatures ---


def test_one_value_per_layer_and_first_is_preheat():
    t = layer_start_temperatures(50, PROCESS)
    assert t.shape == (50,)
    assert t[0] == PROCESS.preheat


def test_second_layer_by_hand():
    # layer_time = tau * ln 2, so half of the added heat is left.
    tau = 4 * PROCESS.layer**2 / (np.pi**2 * TI64.diffusivity)
    p = replace(PROCESS, layer_time=tau * np.log(2))
    rise = heat_per_area(p) / (TI64.density * TI64.heat_capacity * p.layer)
    assert layer_start_temperatures(2, p)[1] == pytest.approx(p.preheat + rise / 2)


def test_earlier_layers_do_not_depend_on_build_height():
    np.testing.assert_allclose(
        layer_start_temperatures(200, PROCESS)[:50], layer_start_temperatures(50, PROCESS)
    )


def test_longer_layer_time_gives_cooler_part():
    short = layer_start_temperatures(300, replace(PROCESS, layer_time=5.0))
    long = layer_start_temperatures(300, replace(PROCESS, layer_time=20.0))
    assert np.all(short[1:] >= long[1:])
    assert short[-1] > long[-1]


def test_stored_heat_never_exceeds_supplied_heat():
    # No pause, so nothing drains away: n layers can hold at most n * q.
    p = replace(PROCESS, layer_time=0.0)
    n = np.arange(100)  # layers already scanned
    excess = layer_start_temperatures(100, p) - p.preheat
    stored = TI64.density * TI64.heat_capacity * n * p.layer * excess
    assert np.all(stored <= n * heat_per_area(p) * (1 + 1e-9))


# --- energy_density ---


def test_energy_density_by_hand():
    # 200 W / (1000 mm/s * 0.1 mm * 0.03 mm) = 66.67 J/mm^3
    assert energy_density(PROCESS) == pytest.approx(200 / (1000 * 0.1 * 0.03))


@pytest.mark.parametrize(
    "field, factor", [("power", 2.0), ("speed", 0.5), ("hatch", 0.5), ("layer", 0.5)]
)
def test_energy_density_scaling(field, factor):
    p = replace(PROCESS, **{field: getattr(PROCESS, field) * factor})
    assert energy_density(p) == pytest.approx(2 * energy_density(PROCESS))
