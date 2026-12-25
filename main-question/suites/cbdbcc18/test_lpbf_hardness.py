import dataclasses

import numpy as np
import pytest

from lpbf_hardness import TI64, Process, Ridge, choose_penalty, rosenthal_temperature

CANDIDATES = (0.01, 0.1, 1.0, 10.0, 100.0)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 100, 10)


def noise_data(seed, n_specimens=8, n_rows=3, n_features=10):
    """Features unrelated to y: a model should be shrunk strongly."""
    rng = np.random.default_rng(seed)
    n = n_specimens * n_rows
    specimens = np.repeat([f"S{i}" for i in range(n_specimens)], n_rows)
    return rng.normal(size=(n, n_features)), rng.normal(size=n), specimens


def leave_one_specimen_out(x, y, specimens, penalty):
    total = 0.0
    for label in np.unique(specimens):
        out = specimens == label
        model = Ridge(penalty).fit(x[~out], y[~out])
        total += np.sum((y[out] - model.predict(x[out])) ** 2)
    return total


# Process

def test_from_machine_converts_to_si(process):
    assert process.power == 200
    assert process.speed == pytest.approx(1.0)
    assert process.hatch == pytest.approx(100e-6)
    assert process.layer == pytest.approx(30e-6)
    assert process.preheat == pytest.approx(373.15)
    assert process.layer_time == 10


def test_process_is_immutable(process):
    with pytest.raises(dataclasses.FrozenInstanceError):
        process.power = 300


# rosenthal_temperature

def test_behind_the_laser_on_the_axis_has_no_decay(process):
    # xi = -r, so the exponential is exactly 1
    r = 200e-6
    expected = 373.15 + 0.35 * 200 / (2 * np.pi * 25.0 * r)
    assert rosenthal_temperature(-r, 0, 0, process) == pytest.approx(expected)


def test_value_beside_the_laser(process):
    r = 50e-6
    alpha = 25.0 / (4200.0 * 750.0)
    expected = 373.15 + 70.0 / (2 * np.pi * 25.0 * r) * np.exp(-1.0 * r / (2 * alpha))
    assert rosenthal_temperature(0, r, 0, process) == pytest.approx(expected)


def test_hotter_behind_than_ahead(process):
    assert rosenthal_temperature(-1e-4, 0, 0, process) > rosenthal_temperature(1e-4, 0, 0, process)


def test_symmetric_across_track_and_between_y_and_z(process):
    t = rosenthal_temperature(-1e-4, 4e-5, 0, process)
    assert rosenthal_temperature(-1e-4, -4e-5, 0, process) == pytest.approx(t)
    assert rosenthal_temperature(-1e-4, 0, 4e-5, process) == pytest.approx(t)


def test_explicit_t0_replaces_preheat_even_when_zero(process):
    base = rosenthal_temperature(-1e-4, 0, 0, process)
    zero = rosenthal_temperature(-1e-4, 0, 0, process, TI64, t0=0.0)
    assert base - zero == pytest.approx(process.preheat)


def test_source_point_is_finite(process):
    assert np.isfinite(rosenthal_temperature(0, 0, 0, process))


def test_far_field_returns_to_preheat(process):
    assert rosenthal_temperature(1e-2, 0, 0, process) == pytest.approx(process.preheat)


def test_arrays_broadcast_and_match_scalars(process):
    xi = np.array([-2e-4, -1e-4, 1e-5])
    got = rosenthal_temperature(xi, 2e-5, 0, process)
    assert got.shape == (3,)
    assert got == pytest.approx([rosenthal_temperature(v, 2e-5, 0, process) for v in xi])


# choose_penalty

def test_returns_one_of_the_candidates():
    x, y, s = noise_data(0)
    assert choose_penalty(x, y, s, candidates=(0.3, 3.0, 30.0)) in (0.3, 3.0, 30.0)


def test_single_candidate():
    x, y, s = noise_data(0)
    assert choose_penalty(x, y, s, candidates=(7.0,)) == 7.0


def test_exact_linear_data_picks_smallest_penalty():
    x, _, s = noise_data(1, n_features=3)
    y = x @ np.array([3.0, -2.0, 1.0]) + 5.0
    assert choose_penalty(x, y, s, candidates=(100.0, 1.0, 0.01)) == 0.01


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_held_out_error_leaving_one_specimen_out(seed):
    # one fold per specimen, so the answer does not depend on the shuffle
    x, y, s = noise_data(seed)
    expected = min(CANDIDATES, key=lambda p: leave_one_specimen_out(x, y, s, p))
    assert choose_penalty(x, y, s, CANDIDATES, n_folds=8) == expected


def test_pure_noise_is_not_fitted_with_the_weakest_penalty():
    x, y, s = noise_data(0)
    assert choose_penalty(x, y, s, CANDIDATES) > min(CANDIDATES)
