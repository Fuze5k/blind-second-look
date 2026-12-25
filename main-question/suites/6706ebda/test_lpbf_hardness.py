import numpy as np
import pytest

from lpbf_hardness import (
    TI64,
    Process,
    cooling_rate,
    rosenthal_temperature,
    split_by_specimen,
)

PROCESS = Process.from_machine(200, 1000, 100, 30, 200, 15)
ABSORBED = TI64.absorptivity * PROCESS.power
SPECIMENS = np.random.default_rng(1).permutation(np.repeat([f"S{i}" for i in range(12)], 5))


# split_by_specimen

def test_split_uses_every_row_exactly_once():
    train, test = split_by_specimen(SPECIMENS)
    assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(len(SPECIMENS)))


@pytest.mark.parametrize("seed", range(5))
def test_split_keeps_each_specimen_on_one_side(seed):
    train, test = split_by_specimen(SPECIMENS, seed=seed)
    assert not set(SPECIMENS[train]) & set(SPECIMENS[test])


@pytest.mark.parametrize("fraction, n_test", [(0.25, 3), (0.5, 6), (0.01, 1)])
def test_split_fraction_counts_specimens_and_holds_out_at_least_one(fraction, n_test):
    _, test = split_by_specimen(SPECIMENS, test_fraction=fraction)
    assert len(set(SPECIMENS[test])) == n_test


def test_split_is_reproducible_and_depends_on_seed():
    first = split_by_specimen(SPECIMENS, seed=3)[1]
    assert np.array_equal(first, split_by_specimen(SPECIMENS, seed=3)[1])
    held_out = {tuple(split_by_specimen(SPECIMENS, seed=s)[1]) for s in range(10)}
    assert len(held_out) > 1


# cooling_rate

def test_cooling_rate_matches_closed_form():
    rise = TI64.solidus - PROCESS.preheat
    expected = 2 * np.pi * TI64.conductivity * PROCESS.speed * rise**2 / ABSORBED
    assert cooling_rate(PROCESS) == pytest.approx(expected)


def test_cooling_rate_agrees_with_temperature_field_behind_laser():
    target = TI64.solidus
    xi = -ABSORBED / (2 * np.pi * TI64.conductivity * (target - PROCESS.preheat))
    h = 1e-8
    assert rosenthal_temperature(xi, 0, 0, PROCESS) == pytest.approx(target)
    slope = (rosenthal_temperature(xi + h, 0, 0, PROCESS)
             - rosenthal_temperature(xi - h, 0, 0, PROCESS)) / (2 * h)
    # a fixed point sees xi decrease at the scan speed, so dT/dt = -v dT/dxi
    assert cooling_rate(PROCESS) == pytest.approx(PROCESS.speed * slope, rel=1e-5)


def test_hotter_part_cools_more_slowly():
    assert cooling_rate(PROCESS, t0=800.0) < cooling_rate(PROCESS, t0=400.0)


@pytest.mark.parametrize("t0", [TI64.solidus, TI64.solidus + 100])
def test_cooling_rate_rejects_temperature_not_above_t0(t0):
    with pytest.raises(ValueError):
        cooling_rate(PROCESS, t0=t0)


# rosenthal_temperature

def test_rosenthal_centreline_behind_laser():
    r = 2e-4
    expected = PROCESS.preheat + ABSORBED / (2 * np.pi * TI64.conductivity * r)
    assert rosenthal_temperature(-r, 0, 0, PROCESS) == pytest.approx(expected)


def test_rosenthal_off_axis_value():
    xi, y, z = -30e-6, 40e-6, 20e-6
    r = np.sqrt(xi**2 + y**2 + z**2)
    rise = (ABSORBED / (2 * np.pi * TI64.conductivity * r)
            * np.exp(-PROCESS.speed * (r + xi) / (2 * TI64.diffusivity)))
    assert rosenthal_temperature(xi, y, z, PROCESS) == pytest.approx(PROCESS.preheat + rise)


def test_rosenthal_satisfies_moving_source_heat_equation():
    point = np.array([-30e-6, 40e-6, 20e-6])
    h = 1e-7

    def temperature(p):
        return rosenthal_temperature(*p, PROCESS)

    steps = np.eye(3) * h
    laplacian = sum(temperature(point + s) - 2 * temperature(point) + temperature(point - s)
                    for s in steps) / h**2
    advection = PROCESS.speed * (temperature(point + steps[0]) - temperature(point - steps[0])) / (2 * h)
    assert TI64.diffusivity * laplacian + advection == pytest.approx(0, abs=1e-3 * abs(advection))


def test_rosenthal_symmetry_arrays_and_hotter_behind():
    xi = np.array([-1e-4, 1e-4])
    t = rosenthal_temperature(xi, 3e-5, 1e-5, PROCESS)
    assert t.shape == (2,)
    assert t[0] > t[1]
    assert np.allclose(t, rosenthal_temperature(xi, -3e-5, 1e-5, PROCESS))
    assert np.allclose(t, rosenthal_temperature(xi, 1e-5, 3e-5, PROCESS))


def test_rosenthal_is_finite_at_source_and_returns_to_t0_far_away():
    assert np.isfinite(rosenthal_temperature(0, 0, 0, PROCESS))
    assert rosenthal_temperature(0, 1.0, 0, PROCESS, t0=500.0) == pytest.approx(500.0)
