import numpy as np
import pytest

from lpbf_hardness import (TI64, Process, choose_penalty, cooling_rate, energy_density,
                           melt_pool_size, rosenthal_temperature)

CANDIDATES = (0.01, 0.1, 1.0, 10.0, 100.0)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 200, 10)


def grouped(n_specimens, n_indents):
    return np.repeat([f'S{i}' for i in range(n_specimens)], n_indents)


# choose_penalty

def test_penalty_is_smallest_for_exact_linear_data():
    x = np.random.default_rng(1).normal(size=(80, 3))
    y = 350.0 + x @ np.array([10.0, -5.0, 3.0])
    assert choose_penalty(x, y, grouped(20, 4), CANDIDATES) == 0.01


def test_penalty_holds_out_whole_specimens():
    # Features and target are unrelated and constant within a specimen. Splitting
    # by row would reward memorising (small penalty); splitting by specimen must not.
    rng = np.random.default_rng(2)
    x = np.repeat(rng.normal(size=(20, 30)), 8, axis=0)
    y = 350.0 + np.repeat(rng.normal(0, 10, 20), 8)
    assert choose_penalty(x, y, grouped(20, 8), CANDIDATES) == 100.0


def test_penalty_does_not_depend_on_candidate_order():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 4))
    y = x[:, 0] + rng.normal(0, 2.0, 60)
    specimens = grouped(15, 4)
    assert (choose_penalty(x, y, specimens, CANDIDATES)
            == choose_penalty(x, y, specimens, CANDIDATES[::-1]))


def test_penalty_works_with_fewer_specimens_than_folds():
    x = np.random.default_rng(4).normal(size=(12, 2))
    y = x @ np.array([2.0, 1.0])
    assert choose_penalty(x, y, grouped(3, 4), CANDIDATES, n_folds=5) == 0.01


# energy_density

def test_energy_density_known_value(process):
    # 200 W / (1000 mm/s * 0.1 mm * 0.03 mm)
    assert energy_density(process) == pytest.approx(200 / (1000 * 0.1 * 0.03))


@pytest.mark.parametrize('field, factor', [('power', 2.0), ('speed', 0.5),
                                           ('hatch', 0.5), ('layer', 0.5)])
def test_energy_density_scaling(process, field, factor):
    changed = Process(**{**vars(process), field: getattr(process, field) * factor})
    assert energy_density(changed) == pytest.approx(2.0 * energy_density(process))


# rosenthal_temperature

def test_temperature_on_surface_behind_laser_is_half_space_solution(process):
    # Point source on the surface of a half-space: rise = eta P / (2 pi k r).
    r = 500e-6
    rise = rosenthal_temperature(-r, 0.0, 0.0, process) - process.preheat
    expected = TI64.absorptivity * process.power / (2 * np.pi * TI64.conductivity * r)
    assert rise == pytest.approx(expected)


def test_temperature_slope_agrees_with_cooling_rate(process):
    r = 300e-6
    xi = np.array([-r - 1e-9, -r + 1e-9])
    low, high = rosenthal_temperature(xi, 0.0, 0.0, process)
    slope = (high - low) / 2e-9
    temperature = rosenthal_temperature(-r, 0.0, 0.0, process)
    assert process.speed * slope == pytest.approx(
        cooling_rate(process, temperature=temperature), rel=1e-4)


def test_hottest_isotherm_width_agrees_with_melt_pool_size(process):
    # melt_pool_size is a high-speed approximation, hence the loose tolerance.
    width, _ = melt_pool_size(process)
    xi = np.linspace(-1e-3, 50e-6, 2000)[:, None]
    y = np.linspace(0, 150e-6, 600)[None, :]
    molten = rosenthal_temperature(xi, y, 0.0, process) >= TI64.liquidus
    assert 2 * y[0, molten.any(axis=0)].max() == pytest.approx(width, rel=0.15)


def test_temperature_symmetry_across_track_and_depth(process):
    reference = rosenthal_temperature(-1e-4, 3e-5, 0.0, process)
    assert rosenthal_temperature(-1e-4, -3e-5, 0.0, process) == pytest.approx(reference)
    assert rosenthal_temperature(-1e-4, 0.0, 3e-5, process) == pytest.approx(reference)


def test_temperature_is_higher_behind_than_ahead(process):
    assert (rosenthal_temperature(-1e-4, 0, 0, process)
            > rosenthal_temperature(1e-4, 0, 0, process))


def test_temperature_far_away_is_t0(process):
    assert rosenthal_temperature(0, 0.1, 0, process) == pytest.approx(process.preheat)
    assert rosenthal_temperature(0, 0.1, 0, process, t0=0.0) == pytest.approx(0.0)


def test_temperature_at_source_is_finite_and_arrays_broadcast(process):
    values = rosenthal_temperature(np.array([0.0, -1e-4, -2e-4]), 0.0, 0.0, process)
    assert values.shape == (3,)
    assert np.all(np.isfinite(values))
    assert values[0] > values[1] > values[2]
