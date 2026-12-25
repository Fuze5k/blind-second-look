import numpy as np
import pytest

from lpbf_hardness import TI64, Process, Ridge, energy_density, rosenthal_temperature


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 100, 10)


def data(n=40, offset=350.0):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, 3)) * [1.0, 10.0, 0.1] + [5.0, -20.0, 0.5]
    y = offset + x @ [2.0, 0.3, -15.0] + rng.normal(0, 0.5, n)
    return x, y


# Ridge

def test_ridge_zero_penalty_recovers_linear_relation():
    x, _ = data()
    y = 7.0 + x @ [2.0, 0.3, -15.0]
    np.testing.assert_allclose(Ridge(0.0).fit(x, y).predict(x), y)


@pytest.mark.parametrize('penalty', [0.1, 10.0, 100.0])
def test_ridge_matches_closed_form_with_unpenalised_intercept(penalty):
    x, y = data()
    z = (x - x.mean(0)) / x.std(0)
    w = np.linalg.solve(z.T @ z + penalty * np.eye(3), z.T @ (y - y.mean()))
    np.testing.assert_allclose(Ridge(penalty).fit(x, y).predict(x), y.mean() + z @ w)


def test_ridge_huge_penalty_predicts_mean():
    x, y = data()
    np.testing.assert_allclose(Ridge(1e12).fit(x, y).predict(x), y.mean(), rtol=1e-6)


def test_ridge_shifting_target_shifts_predictions():
    x, y = data()
    base = Ridge(10.0).fit(x, y).predict(x)
    moved = Ridge(10.0).fit(x, y + 1000.0).predict(x)
    np.testing.assert_allclose(moved - base, 1000.0)


def test_ridge_independent_of_feature_units():
    x, y = data()
    k = np.array([1000.0, 0.01, 5.0])
    a = Ridge(1.0).fit(x, y).predict(x)
    b = Ridge(1.0).fit(x * k + 3.0, y).predict(x * k + 3.0)
    np.testing.assert_allclose(a, b)


def test_ridge_constant_column_is_ignored():
    x, y = data()
    padded = np.column_stack([x, np.full(len(y), 4.0)])
    model = Ridge(1.0).fit(padded, y)
    assert np.isfinite(model.predict(padded)).all()
    assert model.weights[3] == pytest.approx(0.0, abs=1e-12)


# energy_density

def test_energy_density_value_in_j_per_mm3(process):
    # 200 W / (1000 mm/s * 0.1 mm * 0.03 mm)
    assert energy_density(process) == pytest.approx(200 / 3)


@pytest.mark.parametrize('field, factor', [('power', 2.0), ('speed', 0.5), ('hatch', 0.5), ('layer', 0.5)])
def test_energy_density_proportionality(process, field, factor):
    changed = Process(**{**vars(process), field: getattr(process, field) * factor})
    assert energy_density(changed) == pytest.approx(2 * energy_density(process))


# rosenthal_temperature

def test_rosenthal_value_behind_source(process):
    # directly behind the source r + xi = 0, so there is no exponential decay
    r = 2e-4
    expected = process.preheat + 0.35 * 200 / (2 * np.pi * 25.0 * r)
    assert rosenthal_temperature(-r, 0, 0, process) == pytest.approx(expected)


def test_rosenthal_value_beside_source(process):
    r = 5e-5
    alpha = 25.0 / (4200.0 * 750.0)
    rise = 0.35 * 200 / (2 * np.pi * 25.0 * r) * np.exp(-1.0 * r / (2 * alpha))
    assert rosenthal_temperature(0, r, 0, process, TI64) == pytest.approx(process.preheat + rise)


def test_rosenthal_hotter_behind_than_ahead_and_symmetric(process):
    behind = rosenthal_temperature(-1e-4, 3e-5, 2e-5, process)
    ahead = rosenthal_temperature(1e-4, 3e-5, 2e-5, process)
    assert behind > ahead
    assert rosenthal_temperature(-1e-4, -3e-5, 2e-5, process) == pytest.approx(behind)
    assert rosenthal_temperature(-1e-4, 2e-5, 3e-5, process) == pytest.approx(behind)


def test_rosenthal_explicit_t0_overrides_preheat(process):
    a = rosenthal_temperature(-1e-4, 0, 0, process)
    b = rosenthal_temperature(-1e-4, 0, 0, process, t0=0.0)
    assert a - b == pytest.approx(process.preheat)


def test_rosenthal_arrays_and_source_point_are_finite(process):
    xi = np.array([-1e-4, 0.0, 1e-4])
    t = rosenthal_temperature(xi, 0.0, 0.0, process)
    assert t.shape == (3,)
    assert np.isfinite(t).all()
