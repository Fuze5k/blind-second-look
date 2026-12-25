import numpy as np
import pytest

import lpbf_hardness as lh
from lpbf_hardness import TI64, Process, Ridge, choose_penalty, thermal_features


def machine(preheat_c=200.0, power_w=200.0, speed_mm_s=1000.0, layer_time_s=15.0):
    return Process.from_machine(power_w, speed_mm_s, 100.0, 30.0, preheat_c, layer_time_s)


def kelvin_process(preheat=473.15, power=200.0, layer_time=15.0):
    """Built directly in SI units, so independent of from_machine."""
    return Process(power, 1.0, 100e-6, 30e-6, preheat, layer_time)


# Process

def test_from_machine_converts_lengths_speed_and_keeps_power_time():
    p = machine()
    assert (p.power, p.layer_time) == (200.0, 15.0)
    assert p.speed == pytest.approx(1.0)
    assert p.hatch == pytest.approx(100e-6)
    assert p.layer == pytest.approx(30e-6)


@pytest.mark.parametrize('celsius', [0.0, 25.0, 200.0])
def test_from_machine_converts_preheat_to_kelvin(celsius):
    assert machine(preheat_c=celsius).preheat == pytest.approx(celsius + 273.15)


def test_process_is_immutable():
    with pytest.raises(AttributeError):
        kelvin_process().power = 1.0


# thermal_features

def test_features_match_names_and_are_finite():
    f = thermal_features(kelvin_process(), 100)
    assert f.shape == (len(lh.FEATURE_NAMES),) == (4,)
    assert np.all(np.isfinite(f))


def test_first_layer_features_match_hand_calculation():
    p = kelvin_process()
    log_rate, energy, margin, start = thermal_features(p, 1)
    absorbed = 0.35 * 200.0
    rate = 2 * np.pi * 25.0 * 1.0 * (1877.0 - 473.15) ** 2 / absorbed
    width = np.sqrt(8 * absorbed / (np.pi * np.e * 4200 * 750 * (1923.0 - 473.15) * 1.0))
    assert start == pytest.approx(473.15)
    assert log_rate == pytest.approx(np.log10(rate))
    assert energy == pytest.approx(200.0 / (1000.0 * 0.1 * 0.03))  # J/mm^3
    assert margin == pytest.approx(1 - (100e-6 / width) ** 2 - (30e-6 / (width / 2)) ** 2)


def test_second_layer_start_temperature_matches_hand_calculation():
    p = kelvin_process(layer_time=2e-4)  # short enough for heat to remain
    heating = (0.35 * 200.0 / (100e-6 * 1.0)) / (4200 * 750 * 30e-6)
    tau = 4 * 30e-6 ** 2 / (np.pi ** 2 * TI64.diffusivity)
    expected = 473.15 + heating * np.exp(-2e-4 / tau)
    assert thermal_features(p, 2)[3] == pytest.approx(expected)


def test_heat_buildup_raises_temperature_and_lowers_cooling_rate():
    p = kelvin_process(layer_time=8.0)
    low, high = thermal_features(p, 200), thermal_features(p, 500)
    assert high[3] > low[3] > p.preheat
    assert high[0] < low[0]      # slower cooling
    assert high[2] > low[2]      # larger melt pool, more overlap
    assert high[1] == low[1]     # energy density does not depend on height


def test_longer_layer_time_gives_colder_start():
    short = thermal_features(kelvin_process(layer_time=8.0), 300)
    long = thermal_features(kelvin_process(layer_time=25.0), 300)
    assert long[3] < short[3]


def test_overheated_part_is_rejected():
    with pytest.raises(ValueError):
        thermal_features(kelvin_process(preheat=1900.0), 1)


# choose_penalty

def linear_data(noise, n_features=3, n_specimens=10, per=4, seed=1):
    rng = np.random.default_rng(seed)
    specimens = np.repeat([f'S{i}' for i in range(n_specimens)], per)
    x = rng.normal(size=(len(specimens), n_features))
    y = 350 + x @ np.full(n_features, 10.0) + rng.normal(0, noise, len(specimens))
    return x, y, specimens


def test_clean_linear_data_gets_smallest_penalty():
    x, y, s = linear_data(noise=0.0)
    assert choose_penalty(x, y, s, candidates=(100.0, 0.01, 1.0)) == 0.01


def test_pure_noise_gets_largest_penalty():
    rng = np.random.default_rng(0)
    s = np.repeat(np.arange(10), 2)
    x, y = rng.normal(size=(20, 12)), rng.normal(size=20)
    assert choose_penalty(x, y, s, candidates=(0.01, 1.0, 1e6)) == 1e6


def test_matches_leave_one_specimen_out_by_brute_force():
    x, y, s = linear_data(noise=25.0, n_specimens=8)
    candidates = (0.01, 0.1, 1.0, 10.0, 100.0)
    errors = []
    for penalty in candidates:
        errors.append(sum(
            np.sum((y[s == k] - Ridge(penalty).fit(x[s != k], y[s != k]).predict(x[s == k])) ** 2)
            for k in np.unique(s)))
    assert choose_penalty(x, y, s, candidates, n_folds=8) == candidates[int(np.argmin(errors))]


def test_specimen_is_never_split_between_training_and_held_out(monkeypatch):
    s = np.repeat(np.arange(7), 3)
    x = np.column_stack([s, np.arange(len(s))]).astype(float)
    trained_on = []

    class Spy(Ridge):
        def fit(self, x_train, y_train):
            trained_on.append(x_train.copy())
            return super().fit(x_train, y_train)

    monkeypatch.setattr(lh, 'Ridge', Spy)
    choose_penalty(x, np.arange(len(s), dtype=float), s, candidates=(1.0,), n_folds=3)
    assert len(trained_on) == 3
    held = []
    for part in trained_on:
        ids, counts = np.unique(part[:, 0], return_counts=True)
        assert np.all(counts == 3)
        held += sorted(set(range(7)) - set(ids.astype(int)))
    assert sorted(held) == list(range(7))  # each specimen held out exactly once


def test_same_seed_same_choice_and_inputs_untouched():
    x, y, s = linear_data(noise=40.0)
    before = x.copy(), y.copy(), s.copy()
    assert choose_penalty(x, y, s, seed=3) == choose_penalty(x, y, s, seed=3)
    for a, b in zip((x, y, s), before):
        np.testing.assert_array_equal(a, b)
