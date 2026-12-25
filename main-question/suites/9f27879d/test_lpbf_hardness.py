import numpy as np
import pytest

from lpbf_hardness import (TI64, Process, Ridge, choose_penalty,
                           layer_start_temperatures, vickers_hardness)

PROCESS = Process.from_machine(200, 1000, 100, 30, 150, 15)


def one_layer_rise(p):
    """Rise if one layer's absorbed energy stays in that one layer, K."""
    q = TI64.absorptivity * p.power / (p.hatch * p.speed)
    return q / (TI64.density * TI64.heat_capacity * p.layer)


# layer_start_temperatures

def test_first_layer_starts_at_preheat():
    t = layer_start_temperatures(5, PROCESS)
    assert t.shape == (5,)
    assert t[0] == pytest.approx(PROCESS.preheat)


def test_second_layer_matches_hand_calculation():
    h = PROCESS.layer
    tau = 4 * h**2 / (np.pi**2 * TI64.diffusivity)
    p = Process.from_machine(200, 1000, 100, 30, 150, tau)  # one time constant
    t = layer_start_temperatures(2, p)
    assert t[1] - p.preheat == pytest.approx(one_layer_rise(p) / np.e)


def test_longer_layer_time_gives_cooler_part():
    short = layer_start_temperatures(200, Process.from_machine(200, 1000, 100, 30, 150, 8))
    long = layer_start_temperatures(200, Process.from_machine(200, 1000, 100, 30, 150, 25))
    assert np.all(long[1:] <= short[1:])
    assert long[-1] < short[-1]


def test_very_long_layer_time_returns_to_preheat():
    p = Process.from_machine(200, 1000, 100, 30, 150, 1e7)
    np.testing.assert_allclose(layer_start_temperatures(100, p), p.preheat)


def test_earlier_layers_do_not_depend_on_build_height():
    np.testing.assert_allclose(layer_start_temperatures(50, PROCESS),
                               layer_start_temperatures(200, PROCESS)[:50])


def test_no_heat_loss_conserves_energy():
    # No time to cool: n-1 layers of energy spread over n-1 layers of metal.
    p = Process.from_machine(200, 1000, 100, 30, 150, 0)
    t = layer_start_temperatures(50, p)
    np.testing.assert_allclose(t[1:] - p.preheat, one_layer_rise(p))


# choose_penalty

def make_data(noise, n_specimens=20, n_each=5, seed=1):
    rng = np.random.default_rng(seed)
    specimens = np.repeat([f"S{i}" for i in range(n_specimens)], n_each)
    x = rng.normal(size=(len(specimens), 3))
    y = 300 + x @ np.array([20.0, -10.0, 5.0]) + rng.normal(0, noise, len(specimens))
    return x, y, specimens


def test_clean_linear_data_picks_smallest_penalty():
    x, y, s = make_data(noise=0)
    assert choose_penalty(x, y, s, candidates=(100.0, 0.01, 10.0)) == 0.01


def test_unrelated_target_picks_largest_penalty():
    x, _, s = make_data(noise=0)
    y = np.random.default_rng(5).normal(300, 10, len(s))
    assert choose_penalty(x, y, s, candidates=(0.01, 1.0, 1e6)) == 1e6


def test_folds_keep_specimens_together(monkeypatch):
    x, y, s = make_data(noise=1)
    x = np.column_stack([x, np.arange(len(s))])  # row number marks each row
    seen = []
    fit = Ridge.fit

    def spy(self, xx, yy):
        seen.append(set(s[xx[:, -1].astype(int)]))
        return fit(self, xx, yy)

    monkeypatch.setattr(Ridge, "fit", spy)
    choose_penalty(x, y, s, candidates=(1.0,), n_folds=5)
    assert len(seen) == 5
    held = [set(s) - train for train in seen]
    assert sorted(n for fold in held for n in fold) == sorted(set(s))
    for train in seen:
        rows_in_train = np.isin(s, list(train)).sum()
        assert rows_in_train == 5 * len(train)


def test_same_seed_same_choice():
    x, y, s = make_data(noise=30)
    assert choose_penalty(x, y, s, seed=3) == choose_penalty(x, y, s, seed=3)


# vickers_hardness

def test_matches_standard_formula():
    # HV = 1.8544 F[kgf] / d[mm]^2
    assert vickers_hardness(40, 40, 0.3) == pytest.approx(1.8544 * 0.3 / 0.04**2, rel=1e-3)


def test_uses_mean_diagonal():
    assert vickers_hardness(39.5, 40.5, 0.3) == pytest.approx(vickers_hardness(40, 40, 0.3))


def test_scales_with_load_and_diagonal():
    base = vickers_hardness(40, 40, 0.3)
    assert vickers_hardness(40, 40, 0.6) == pytest.approx(2 * base)
    assert vickers_hardness(80, 80, 0.3) == pytest.approx(base / 4)


def test_distorted_indents_are_nan_in_either_order():
    hv = vickers_hardness([40, 40, 44], [40, 44, 40], 0.3)
    assert np.isfinite(hv[0])
    assert np.isnan(hv[1:]).all()


def test_max_asymmetry_is_respected():
    assert np.isfinite(vickers_hardness(40, 44, 0.3, max_asymmetry=0.2))
    assert np.isnan(vickers_hardness(40, 40.5, 0.3, max_asymmetry=0.01))
