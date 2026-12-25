"""Tests for cooling_rate, TI64 and Ridge."""

import dataclasses

import numpy as np
import pytest

from lpbf_hardness import TI64, Process, Ridge, cooling_rate, rosenthal_temperature


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 200, 10)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    x = rng.normal([6.0, 60.0, 0.5], [0.2, 10.0, 0.1], size=(40, 3))
    y = 350 + x @ np.array([20.0, -0.5, 30.0]) + rng.normal(0, 3, 40)
    return x, y


# TI64


def test_ti64_constants():
    assert dataclasses.astuple(TI64) == (25.0, 4200.0, 750.0, 1877.0, 1923.0, 0.35)
    assert TI64.diffusivity == pytest.approx(25.0 / (4200.0 * 750.0))


def test_ti64_cannot_be_changed():
    with pytest.raises(dataclasses.FrozenInstanceError):
        TI64.absorptivity = 0.5


# cooling_rate


def test_cooling_rate_hand_value(process):
    expected = 2 * np.pi * 25.0 * 1.0 * (1877.0 - 473.15) ** 2 / (0.35 * 200)
    assert cooling_rate(process) == pytest.approx(expected)


@pytest.mark.parametrize("temperature", [1877.0, 1200.0, 700.0])
def test_cooling_rate_matches_rosenthal_field(process, temperature):
    # On the centre line behind the laser T - T0 = Q / (2 pi k |xi|).
    distance = 0.35 * 200 / (2 * np.pi * 25.0 * (temperature - process.preheat))
    assert rosenthal_temperature(-distance, 0, 0, process, TI64) == pytest.approx(temperature)
    step = distance * 1e-5
    ahead, behind = rosenthal_temperature(
        np.array([-distance + step, -distance - step]), 0, 0, process, TI64
    )
    numerical = process.speed * (ahead - behind) / (2 * step)
    assert cooling_rate(process, temperature=temperature) == pytest.approx(numerical, rel=1e-6)


def test_cooling_rate_defaults(process):
    explicit = cooling_rate(process, TI64, temperature=TI64.solidus, t0=process.preheat)
    assert cooling_rate(process) == pytest.approx(explicit)


def test_cooling_rate_scaling(process):
    base = cooling_rate(process)
    fast = dataclasses.replace(process, speed=2 * process.speed)
    strong = dataclasses.replace(process, power=2 * process.power)
    assert cooling_rate(fast) == pytest.approx(2 * base)
    assert cooling_rate(strong) == pytest.approx(base / 2)


def test_cooling_rate_explicit_t0_overrides_preheat(process):
    ratio = cooling_rate(process, t0=877.0) / cooling_rate(process, t0=377.0)
    assert ratio == pytest.approx((1000.0 / 1500.0) ** 2)
    # zero is a value, not "use the default"
    assert cooling_rate(process, t0=0.0) / cooling_rate(process) == pytest.approx(
        (1877.0 / (1877.0 - process.preheat)) ** 2
    )


@pytest.mark.parametrize("temperature, t0", [(500.0, 500.0), (400.0, 500.0), (None, 2000.0)])
def test_cooling_rate_rejects_temperature_not_above_t0(process, temperature, t0):
    with pytest.raises(ValueError):
        cooling_rate(process, temperature=temperature, t0=t0)


# Ridge


@pytest.mark.parametrize("penalty", [0.01, 1.0, 100.0])
def test_ridge_minimises_documented_objective(data, penalty):
    x, y = data
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    design = np.column_stack([np.ones(len(y)), z])
    augmented = np.vstack([design, np.sqrt(penalty) * np.eye(4)])
    solution = np.linalg.lstsq(augmented, np.concatenate([y, np.zeros(4)]), rcond=None)[0]
    model = Ridge(penalty).fit(x, y)
    assert model.intercept == pytest.approx(solution[0])
    np.testing.assert_allclose(model.weights, solution[1:])
    np.testing.assert_allclose(model.predict(x), design @ solution)


def test_ridge_without_penalty_recovers_linear_data(data):
    x, _ = data
    y = 5.0 + x @ np.array([2.0, -0.3, 7.0])
    model = Ridge(0.0).fit(x[:30], y[:30])
    np.testing.assert_allclose(model.predict(x[30:]), y[30:])


def test_ridge_predict_uses_training_scaling(data):
    x, y = data
    model = Ridge().fit(x, y)
    one_by_one = [model.predict(row[None, :])[0] for row in x[:5]]
    np.testing.assert_allclose(one_by_one, model.predict(x)[:5])


def test_ridge_does_not_depend_on_feature_units(data):
    x, y = data
    factor, shift = np.array([1000.0, 0.01, 5.0]), np.array([3.0, -2.0, 100.0])
    a = Ridge().fit(x, y).predict(x)
    b = Ridge().fit(x * factor + shift, y).predict(x * factor + shift)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("value, n", [(2.0, 8), (0.1, 10), (473.15, 40)])
def test_ridge_ignores_constant_feature(value, n):
    # A setting held fixed in training (e.g. one start temperature) carries no information.
    x = np.column_stack([np.arange(n, dtype=float), np.full(n, value)])
    y = 300.0 + 2.0 * x[:, 0]
    model = Ridge().fit(x, y)
    changed = x + np.array([0.0, 1.0])
    np.testing.assert_allclose(model.predict(changed), model.predict(x), rtol=1e-6)
