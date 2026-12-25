"""Tests for Ridge, choose_penalty and fusion_margin."""

from dataclasses import replace

import numpy as np
import pytest

from lpbf_hardness import TI64, Process, Ridge, choose_penalty, fusion_margin


def make_data(n=40, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal([5.0, 60.0, -2.0], [0.5, 10.0, 3.0], size=(n, 3))
    y = 300.0 + x @ np.array([8.0, -0.5, 2.0]) + rng.normal(0, noise, n)
    return x, y


def process():
    return Process.from_machine(200, 1000, 100, 30, 100, 10)


# Ridge

def test_ridge_zero_penalty_recovers_linear_relation():
    x, y = make_data()
    np.testing.assert_allclose(Ridge(0.0).fit(x, y).predict(x), y)


def test_ridge_matches_closed_form_for_one_feature():
    # z = x standardised, so z.z = n and w = z.y_centred / (n + penalty)
    x = np.array([[1.0], [2.0], [3.0], [6.0]])
    y = np.array([2.0, 3.0, 7.0, 8.0])
    z = (x[:, 0] - x.mean()) / x.std()
    expected = y.mean() + z * (z @ (y - y.mean())) / (len(y) + 2.5)
    np.testing.assert_allclose(Ridge(2.5).fit(x, y).predict(x), expected)


def test_ridge_large_penalty_gives_training_mean():
    x, y = make_data(noise=1.0)
    np.testing.assert_allclose(Ridge(1e12).fit(x, y).predict(x), y.mean())


def test_ridge_does_not_depend_on_feature_units():
    x, y = make_data(noise=1.0)
    scaled = x * [1000.0, 0.01, 5.0] + [3.0, -7.0, 100.0]
    np.testing.assert_allclose(
        Ridge(3.0).fit(scaled, y).predict(scaled), Ridge(3.0).fit(x, y).predict(x)
    )


def test_ridge_constant_feature_is_harmless():
    x, y = make_data()
    x = np.column_stack([x, np.full(len(y), 7.0)])
    predicted = Ridge(1.0).fit(x, y).predict(x)
    assert np.all(np.isfinite(predicted))


def test_ridge_prediction_of_a_row_does_not_depend_on_other_rows():
    x, y = make_data(noise=1.0)
    model = Ridge(1.0).fit(x, y)
    together = model.predict(x)
    np.testing.assert_allclose(model.predict(x[:5]), together[:5])


def test_ridge_predicts_new_shifted_rows():
    x, y = make_data()
    model = Ridge(0.0).fit(x, y)
    new = x[:4] + [1.0, 20.0, 5.0]
    expected = 300.0 + new @ np.array([8.0, -0.5, 2.0])
    np.testing.assert_allclose(model.predict(new), expected)


# choose_penalty

def grouped(n_specimens=10, per=4):
    return np.repeat([f"S{i}" for i in range(n_specimens)], per)


def test_choose_penalty_small_for_exact_linear_data():
    x, y = make_data()
    assert choose_penalty(x, y, grouped(), candidates=(100.0, 0.001, 10.0)) == 0.001


def test_choose_penalty_large_for_pure_noise():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 8))
    y = rng.normal(size=40)
    assert choose_penalty(x, y, grouped(), candidates=(1e-6, 1e6)) == 1e6


def test_choose_penalty_keeps_specimens_together(monkeypatch):
    # The first feature carries the specimen number, so we can see which
    # specimens each model was fitted on and which it was asked to predict.
    ids = np.repeat(np.arange(10), 4)
    x, y = make_data()
    x[:, 0] = ids
    fit, predict = Ridge.fit, Ridge.predict
    held_out = []

    def spy_fit(self, x, y):
        self.seen = set(x[:, 0])
        return fit(self, x, y)

    def spy_predict(self, x):
        assert self.seen.isdisjoint(x[:, 0])
        held_out.extend(x[:, 0])
        return predict(self, x)

    monkeypatch.setattr(Ridge, "fit", spy_fit)
    monkeypatch.setattr(Ridge, "predict", spy_predict)
    choose_penalty(x, y, ids, candidates=(1.0,), n_folds=5)
    assert sorted(held_out) == sorted(ids)


def test_choose_penalty_is_reproducible():
    x, y = make_data(noise=20.0)
    first = choose_penalty(x, y, grouped(), seed=4)
    assert first == choose_penalty(x, y, grouped(), seed=4)
    assert first in (0.01, 0.1, 1.0, 10.0, 100.0)


# fusion_margin

def test_fusion_margin_matches_hand_calculation():
    p = process()
    absorbed = 0.35 * 200
    heat = 4200 * 750 * (1923 - 373.15)
    width = np.sqrt(8 * absorbed / (np.pi * np.e * heat * 1.0))
    expected = 1 - (100e-6 / width) ** 2 - (30e-6 / (width / 2)) ** 2
    assert fusion_margin(p, TI64) == pytest.approx(expected)


def test_fusion_margin_sign_follows_hatch():
    p = replace(process(), hatch=60e-6)
    assert fusion_margin(p) > 0
    assert fusion_margin(replace(p, hatch=500e-6)) < 0


def test_fusion_margin_improves_with_power_and_part_temperature():
    p = process()
    assert fusion_margin(replace(p, power=250)) > fusion_margin(p)
    assert fusion_margin(p, t0=800.0) > fusion_margin(p)
    assert fusion_margin(p, t0=p.preheat) == pytest.approx(fusion_margin(p))
