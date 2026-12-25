import numpy as np
import pytest

from lpbf_hardness import TI64, Process, cooling_rate, rosenthal_temperature, split_by_specimen

P = Process(power=200.0, speed=1.0, hatch=100e-6, layer=30e-6, preheat=400.0, layer_time=10.0)
Q = TI64.absorptivity * P.power
K = TI64.conductivity


# cooling_rate
def test_cooling_rate_matches_hand_value_at_defaults():
    expected = 2 * np.pi * 25.0 * 1.0 * (1877.0 - 400.0) ** 2 / 70.0
    assert cooling_rate(P) == pytest.approx(expected)


def test_cooling_rate_explicit_temperature_and_t0():
    expected = 2 * np.pi * K * P.speed * (1000.0 - 500.0) ** 2 / Q
    assert cooling_rate(P, temperature=1000.0, t0=500.0) == pytest.approx(expected)


@pytest.mark.parametrize("temperature", [400.0, 300.0])
def test_cooling_rate_rejects_temperature_not_above_t0(temperature):
    with pytest.raises(ValueError):
        cooling_rate(P, temperature=temperature)


# rosenthal_temperature
def test_centre_line_behind_laser_is_pure_conduction():
    # Rosenthal: directly behind the source there is no exponential decay.
    d = np.array([100e-6, 500e-6, 2e-3])
    T = rosenthal_temperature(-d, 0.0, 0.0, P, TI64)
    np.testing.assert_allclose(T, P.preheat + Q / (2 * np.pi * K * d))


def test_hotter_behind_the_laser_than_ahead():
    behind = rosenthal_temperature(-200e-6, 0.0, 0.0, P, TI64)
    ahead = rosenthal_temperature(200e-6, 0.0, 0.0, P, TI64)
    assert behind > ahead


def test_cooling_rate_agrees_with_rosenthal_field():
    d = Q / (2 * np.pi * K * (TI64.solidus - P.preheat))  # solidus point behind the laser
    h = d * 1e-5
    T_plus = rosenthal_temperature(-d + h, 0.0, 0.0, P, TI64)
    T_minus = rosenthal_temperature(-d - h, 0.0, 0.0, P, TI64)
    rate = P.speed * (T_plus - T_minus) / (2 * h)
    assert rate == pytest.approx(cooling_rate(P), rel=1e-4)


def test_beside_the_source_value():
    r = 100e-6
    expected = P.preheat + Q / (2 * np.pi * K * r) * np.exp(-P.speed * r / (2 * TI64.diffusivity))
    assert rosenthal_temperature(0.0, r, 0.0, P, TI64) == pytest.approx(expected)


def test_symmetric_across_track_and_depth():
    ref = rosenthal_temperature(-1e-4, 5e-5, 0.0, P)
    assert rosenthal_temperature(-1e-4, -5e-5, 0.0, P) == pytest.approx(ref)
    assert rosenthal_temperature(-1e-4, 0.0, 5e-5, P) == pytest.approx(ref)


def test_finite_at_source_and_t0_far_away():
    assert np.isfinite(rosenthal_temperature(0.0, 0.0, 0.0, P))
    assert rosenthal_temperature(0.0, 1.0, 0.0, P, t0=700.0) == pytest.approx(700.0)
    assert rosenthal_temperature(0.0, 1.0, 0.0, P) == pytest.approx(P.preheat)


# split_by_specimen
SPECIMENS = np.repeat([f"S{i}" for i in range(12)], np.arange(1, 13))
SHUFFLED = np.random.default_rng(1).permutation(SPECIMENS)


def test_split_covers_every_row_once():
    train, test = split_by_specimen(SHUFFLED)
    np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(len(SHUFFLED)))


@pytest.mark.parametrize("seed", range(5))
def test_split_keeps_specimens_together(seed):
    train, test = split_by_specimen(SHUFFLED, 0.25, seed)
    assert not set(SHUFFLED[train]) & set(SHUFFLED[test])
    assert len(set(SHUFFLED[test])) == 3  # share of specimens, not of rows


def test_split_is_reproducible_and_depends_on_seed():
    np.testing.assert_array_equal(split_by_specimen(SHUFFLED, seed=3)[1], split_by_specimen(SHUFFLED, seed=3)[1])
    choices = {frozenset(SHUFFLED[split_by_specimen(SHUFFLED, seed=s)[1]]) for s in range(10)}
    assert len(choices) > 1


def test_split_has_at_least_one_test_specimen():
    _, test = split_by_specimen(SHUFFLED, test_fraction=0.01)
    assert len(set(SHUFFLED[test])) == 1
