import numpy as np
import pytest

from lpbf_hardness import Process, Ridge, energy_density, vickers_hardness


def make_process(power=200.0, speed=1000.0, hatch=100.0, layer=30.0):
    return Process.from_machine(power, speed, hatch, layer, 100.0, 10.0)


# energy_density

def test_energy_density_known_value():
    # 200 W / (1000 mm/s * 0.1 mm * 0.03 mm) = 66.67 J/mm^3
    assert energy_density(make_process()) == pytest.approx(200.0 / 3.0)


@pytest.mark.parametrize("change, factor", [
    ({"power": 400.0}, 2.0),
    ({"speed": 2000.0}, 0.5),
    ({"hatch": 200.0}, 0.5),
    ({"layer": 60.0}, 0.5),
])
def test_energy_density_scaling(change, factor):
    base = energy_density(make_process())
    assert energy_density(make_process(**change)) == pytest.approx(factor * base)


# vickers_hardness

def test_vickers_standard_definition():
    # HV = 2 F sin(136 deg / 2) / d^2, F in kgf, d in mm (ISO 6507-1, ASTM E92)
    expected = 2.0 * 0.3 * np.sin(np.radians(68.0)) / 0.040 ** 2  # 347.7
    assert vickers_hardness(40.0, 40.0, 0.3) == pytest.approx(expected, rel=1e-4)


def test_vickers_scales_with_load_and_diagonal():
    base = vickers_hardness(40.0, 40.0, 0.3)
    assert vickers_hardness(40.0, 40.0, 0.6) == pytest.approx(2.0 * base)
    assert vickers_hardness(80.0, 80.0, 0.3) == pytest.approx(base / 4.0)


def test_vickers_uses_mean_diagonal_in_either_order():
    a = vickers_hardness(39.5, 40.5, 0.3)
    assert a == pytest.approx(vickers_hardness(40.5, 39.5, 0.3))
    assert a == pytest.approx(vickers_hardness(40.0, 40.0, 0.3))


def test_vickers_distorted_indent_is_nan_elementwise():
    result = vickers_hardness([40.0, 40.0, 44.0], [40.0, 44.0, 40.0], 0.3)
    assert np.isfinite(result[0])
    assert np.isnan(result[1:]).all()


def test_vickers_asymmetry_limit_is_adjustable():
    # |39 - 41| / 40 = 0.05
    assert np.isnan(vickers_hardness(39.0, 41.0, 0.3, max_asymmetry=0.049))
    assert np.isfinite(vickers_hardness(39.0, 41.0, 0.3, max_asymmetry=0.051))


# Ridge

@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 3)) * [1.0, 50.0, 0.01] + [5.0, -200.0, 0.3]
    y = 300.0 + x @ [4.0, 0.1, 200.0] + rng.normal(0, 1.0, 40)
    return x, y


def test_ridge_zero_penalty_matches_least_squares(data):
    x, y = data
    design = np.column_stack([np.ones(len(x)), x])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    assert Ridge(0.0).fit(x, y).predict(x) == pytest.approx(design @ coef)


def test_ridge_matches_augmented_least_squares(data):
    # penalty on standardized weights, none on the intercept
    x, y = data
    penalty = 7.0
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    design = np.vstack([
        np.column_stack([np.ones(len(x)), z]),
        np.column_stack([np.zeros(3), np.sqrt(penalty) * np.eye(3)]),
    ])
    coef = np.linalg.lstsq(design, np.concatenate([y, np.zeros(3)]), rcond=None)[0]
    predicted = Ridge(penalty).fit(x, y).predict(x)
    assert predicted == pytest.approx(coef[0] + z @ coef[1:])


def test_ridge_large_penalty_predicts_mean(data):
    x, y = data
    predicted = Ridge(1e12).fit(x, y).predict(x)
    assert predicted == pytest.approx(np.full(len(y), y.mean()))


def test_ridge_independent_of_feature_units(data):
    x, y = data
    factor, shift = np.array([1000.0, 0.001, 3.0]), np.array([10.0, -5.0, 273.15])
    a = Ridge(2.0).fit(x, y).predict(x)
    b = Ridge(2.0).fit(x * factor + shift, y).predict(x * factor + shift)
    assert b == pytest.approx(a)


def test_ridge_constant_feature(data):
    x, y = data
    wide = np.column_stack([x, np.full(len(x), 7.0)])
    model = Ridge(1.0).fit(wide, y)
    assert model.predict(wide) == pytest.approx(Ridge(1.0).fit(x, y).predict(x))


def test_ridge_predict_uses_training_statistics(data):
    x, y = data
    model = Ridge(1.0).fit(x, y)
    assert model.predict(x[:1]) == pytest.approx(model.predict(x)[:1])
