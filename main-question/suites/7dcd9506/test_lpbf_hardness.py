import numpy as np
import pytest

from lpbf_hardness import Process, Ridge, energy_density, error_report


def make_process(power=200.0, speed=1000.0, hatch=100.0, layer=30.0):
    return Process.from_machine(power, speed, hatch, layer, 200.0, 10.0)


def make_data(n=40, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal([5.0, 60.0, -2.0], [0.5, 10.0, 0.3], size=(n, 3))
    y = 350.0 + x @ np.array([4.0, -0.5, 7.0]) + rng.normal(0, 2.0, n)
    return x, y


# energy_density

def test_energy_density_value_in_joule_per_mm3():
    # 200 W / (1000 mm/s * 0.1 mm * 0.03 mm) = 66.67 J/mm^3
    assert energy_density(make_process()) == pytest.approx(200.0 / (1000.0 * 0.1 * 0.03))


@pytest.mark.parametrize('change, factor', [
    ({'power': 400.0}, 2.0),
    ({'speed': 2000.0}, 0.5),
    ({'hatch': 200.0}, 0.5),
    ({'layer': 60.0}, 0.5),
])
def test_energy_density_proportionality(change, factor):
    base = energy_density(make_process())
    assert energy_density(make_process(**change)) == pytest.approx(factor * base)


# error_report

def test_error_report_hand_computed():
    report = error_report([300, 310, 320, 330], [302, 306, 326, 330], ['a', 'a', 'b', 'b'])
    # errors: 2, -4, 6, 0; specimen maes: 3, 3
    assert report['mae'] == pytest.approx(3.0)
    assert report['rmse'] == pytest.approx(np.sqrt(14.0))
    assert report['bias'] == pytest.approx(1.0)
    assert report['r2'] == pytest.approx(1.0 - 56.0 / 500.0)
    assert report['mae_se'] == pytest.approx(0.0)


def test_error_report_standard_error_is_over_specimens():
    # specimen maes 1, 3, 8: the indents of one part are not independent
    report = error_report([0, 0, 0, 0, 0, 0], [1, -1, 3, -3, 8, -8], list('aabbcc'))
    assert report['mae_se'] == pytest.approx(np.std([1, 3, 8], ddof=1) / np.sqrt(3))
    assert report['worst_specimen'] == 'c'


def test_error_report_worst_specimen_uses_mean_not_sum_or_sign():
    # 'a' has the larger summed error, 'b' the larger mean (all under-predicted)
    report = error_report([10, 10, 10, 10, 10], [13, 13, 13, 5, 10], ['a', 'a', 'a', 'b', 'a'])
    assert report['worst_specimen'] == 'b'


def test_error_report_row_order_does_not_matter():
    measured = np.array([300.0, 310.0, 320.0, 330.0, 345.0])
    predicted = np.array([301.0, 315.0, 318.0, 340.0, 344.0])
    specimens = np.array(['S2', 'S10', 'S2', 'S1', 'S10'])
    order = [3, 0, 4, 2, 1]
    first = error_report(measured, predicted, specimens)
    second = error_report(measured[order], predicted[order], specimens[order])
    assert first['worst_specimen'] == second['worst_specimen'] == 'S1'
    for key in ('mae', 'rmse', 'bias', 'r2', 'mae_se'):
        assert first[key] == pytest.approx(second[key])


# Ridge

def test_ridge_zero_penalty_recovers_linear_law():
    x, _ = make_data()
    y = 2.0 + x @ np.array([3.0, -1.0, 0.5])
    model = Ridge(0.0).fit(x, y)
    new = np.array([[6.0, 90.0, -1.0], [4.0, 30.0, -3.0]])
    assert model.predict(new) == pytest.approx(2.0 + new @ np.array([3.0, -1.0, 0.5]))


def test_ridge_shrinkage_for_one_feature():
    # standardised feature has z'z = n, so the slope shrinks by n / (n + penalty)
    x = np.arange(5.0).reshape(-1, 1)
    y = 10.0 + 2.0 * x[:, 0]
    model = Ridge(5.0).fit(x, y)
    assert model.predict(x) == pytest.approx(14.0 + (y - 14.0) * 0.5)


def test_ridge_huge_penalty_predicts_training_mean():
    x, y = make_data()
    assert Ridge(1e12).fit(x, y).predict(x) == pytest.approx(np.full(len(y), y.mean()))


def test_ridge_independent_of_feature_units():
    x, y = make_data()
    factor, shift = np.array([1000.0, 0.001, 5.0]), np.array([1.0, -20.0, 300.0])
    first = Ridge(3.0).fit(x, y).predict(x)
    second = Ridge(3.0).fit(x * factor + shift, y).predict(x * factor + shift)
    assert second == pytest.approx(first)


def test_ridge_does_not_change_inputs():
    x, y = make_data()
    x0, y0 = x.copy(), y.copy()
    Ridge().fit(x, y).predict(x)
    assert np.array_equal(x, x0) and np.array_equal(y, y0)


@pytest.mark.parametrize('value, n', [(2.0, 10), (0.1, 7)])
def test_ridge_ignores_constant_feature(value, n):
    # a setting held fixed in training must not move predictions when it changes
    x = np.column_stack([np.arange(float(n)), np.full(n, value)])
    y = 300.0 + 5.0 * np.random.default_rng(0).normal(size=n)
    model = Ridge(1.0).fit(x, y)
    same = model.predict(np.array([[1.0, value]]))
    changed = model.predict(np.array([[1.0, value + 0.1]]))
    assert changed == pytest.approx(same, abs=1e-6)
