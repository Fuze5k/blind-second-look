"""Tests for Process, rosenthal_temperature and melt_pool_size."""

import dataclasses

import numpy as np
import pytest

from lpbf_hardness import TI64, Process, melt_pool_size, rosenthal_temperature


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 100, 10)


def isotherm_radius(process, level, direction):
    """Largest distance from the track line at which `level` K is ever reached.

    Found numerically from rosenthal_temperature; direction is "y" or "z".
    """
    behind = -np.logspace(-6, -1, 20000)

    def peak(r):
        y, z = (r, 0.0) if direction == "y" else (0.0, r)
        return rosenthal_temperature(behind, y, z, process).max()

    low, high = 1e-6, 1e-2
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if peak(mid) > level else (low, mid)
    return low


# Process

def test_from_machine_converts_to_si():
    p = Process.from_machine(280, 1200, 140, 30, 200, 15)
    assert p.power == 280
    assert p.speed == pytest.approx(1.2)
    assert p.hatch == pytest.approx(140e-6)
    assert p.layer == pytest.approx(30e-6)
    assert p.preheat == pytest.approx(473.15)
    assert p.layer_time == 15


def test_process_is_immutable(process):
    with pytest.raises(dataclasses.FrozenInstanceError):
        process.power = 1.0


# rosenthal_temperature

def test_temperature_directly_behind_source(process):
    # R + xi = 0 there, so there is no exponential decay
    d = 200e-6
    q = TI64.absorptivity * process.power
    expected = process.preheat + q / (2 * np.pi * TI64.conductivity * d)
    assert rosenthal_temperature(-d, 0, 0, process) == pytest.approx(expected)


@pytest.mark.parametrize("point", [(20e-6, 30e-6, 20e-6), (-100e-6, 40e-6, 30e-6)])
def test_temperature_satisfies_moving_source_heat_equation(process, point):
    # In the frame of the laser: a * laplacian(T) + v * dT/dxi = 0
    h = 1e-7
    point = np.array(point)

    def temp(p):
        return float(rosenthal_temperature(*p, process))

    steps = np.eye(3) * h
    laplacian = sum((temp(point + s) - 2 * temp(point) + temp(point - s)) / h**2 for s in steps)
    advection = process.speed * (temp(point + steps[0]) - temp(point - steps[0])) / (2 * h)
    residual = TI64.diffusivity * laplacian + advection
    assert abs(residual) < 1e-2 * abs(advection)


def test_temperature_is_symmetric_across_track_and_between_y_and_z(process):
    t = rosenthal_temperature(-50e-6, 40e-6, 10e-6, process)
    assert rosenthal_temperature(-50e-6, -40e-6, 10e-6, process) == pytest.approx(t)
    assert rosenthal_temperature(-50e-6, 10e-6, 40e-6, process) == pytest.approx(t)


def test_hotter_behind_than_ahead(process):
    assert rosenthal_temperature(-100e-6, 0, 0, process) > rosenthal_temperature(100e-6, 0, 0, process)


def test_far_field_and_explicit_t0(process):
    assert rosenthal_temperature(1.0, 0, 0, process) == pytest.approx(process.preheat)
    assert rosenthal_temperature(1.0, 0, 0, process, t0=600.0) == pytest.approx(600.0)


def test_finite_at_source(process):
    assert np.isfinite(rosenthal_temperature(0, 0, 0, process))


def test_array_input_matches_scalars(process):
    xi = np.array([-200e-6, -50e-6, 30e-6])
    together = rosenthal_temperature(xi, 20e-6, 0, process)
    assert together.shape == (3,)
    assert together == pytest.approx([rosenthal_temperature(x, 20e-6, 0, process) for x in xi])


# melt_pool_size

def test_melt_pool_hand_calculation(process):
    q = 0.35 * 200
    width = np.sqrt(8 * q / (np.pi * np.e * 4200 * 750 * (1923 - 373.15) * 1.0))
    got_width, got_depth = melt_pool_size(process)
    assert got_width == pytest.approx(width)
    assert got_depth == pytest.approx(width / 2)


def test_melt_pool_scaling_with_power_and_speed(process):
    width = melt_pool_size(process)[0]
    more_power = dataclasses.replace(process, power=4 * process.power)
    faster = dataclasses.replace(process, speed=4 * process.speed)
    assert melt_pool_size(more_power)[0] == pytest.approx(2 * width)
    assert melt_pool_size(faster)[0] == pytest.approx(width / 2)


def test_melt_pool_t0_defaults_to_preheat_and_grows_when_hotter(process):
    assert melt_pool_size(process, t0=process.preheat) == pytest.approx(melt_pool_size(process))
    assert melt_pool_size(process, t0=900.0)[0] > melt_pool_size(process)[0]


@pytest.mark.parametrize("direction", ["y", "z"])
def test_melt_pool_matches_liquidus_isotherm_of_temperature_field(process, direction):
    # fast laser, where the closed-form limit is accurate
    fast = dataclasses.replace(process, power=2000.0, speed=10.0)
    width, depth = melt_pool_size(fast)
    expected = width / 2 if direction == "y" else depth
    assert isotherm_radius(fast, TI64.liquidus, direction) == pytest.approx(expected, rel=0.05)
