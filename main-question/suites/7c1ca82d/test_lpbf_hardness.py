import numpy as np
import pytest

import lpbf_hardness as lh


def linear_data(n=40, seed=1, noise=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal([5.0, 50.0, 0.5, 400.0], [0.2, 10.0, 0.1, 40.0], size=(n, 4))
    y = 300.0 + x @ np.array([20.0, -0.3, 15.0, 0.05]) + rng.normal(0, noise, n)
    return x, y


def reference_ridge(x_train, y_train, x_new, penalty):
    """Standardised ridge, unpenalised intercept, solved as augmented least squares."""
    mean, std = x_train.mean(0), x_train.std(0)
    z = (x_train - mean) / std
    a = np.vstack([z, np.sqrt(penalty) * np.eye(z.shape[1])])
    b = np.concatenate([y_train - y_train.mean(), np.zeros(z.shape[1])])
    w = np.linalg.lstsq(a, b, rcond=None)[0]
    return y_train.mean() + (x_new - mean) / std @ w


def process(**changes):
    settings = dict(power_w=200, speed_mm_s=1000, hatch_um=100, layer_um=30,
                    preheat_c=100, layer_time_s=12)
    return lh.Process.from_machine(**(settings | changes))


@pytest.fixture(scope="module")
def table():
    return lh.synthetic_indents()


@pytest.fixture(scope="module")
def study(table):
    return lh.hardness_study(table)


# Ridge

def test_ridge_recovers_linear_relation_on_training_data():
    x, y = linear_data()
    model = lh.Ridge(1e-10).fit(x, y)
    np.testing.assert_allclose(model.predict(x), y, rtol=1e-8)


@pytest.mark.parametrize("penalty", [0.01, 1.0, 100.0])
def test_ridge_matches_reference_on_new_data(penalty):
    x, y = linear_data(noise=2.0)
    new = x[:7] + np.array([0.3, 5.0, 0.05, 30.0])
    got = lh.Ridge(penalty).fit(x, y).predict(new)
    np.testing.assert_allclose(got, reference_ridge(x, y, new, penalty))


def test_ridge_prediction_of_a_row_does_not_depend_on_other_rows():
    x, y = linear_data(noise=2.0)
    model = lh.Ridge(0.1).fit(x, y)
    together = model.predict(x[:10])
    alone = np.array([model.predict(x[i:i + 1])[0] for i in range(10)])
    np.testing.assert_allclose(alone, together)


def test_ridge_large_penalty_gives_training_mean():
    x, y = linear_data(noise=2.0)
    model = lh.Ridge(1e12).fit(x, y)
    np.testing.assert_allclose(model.predict(x), y.mean())


def test_ridge_constant_column_is_ignored():
    x, y = linear_data()
    x[:, 2] = 0.5
    model = lh.Ridge(1.0).fit(x, y)
    assert model.weights[2] == pytest.approx(0.0)
    assert np.all(np.isfinite(model.predict(x)))


# thermal_features

def test_features_order_energy_density_and_first_layer():
    p = process()
    f = dict(zip(lh.FEATURE_NAMES, lh.thermal_features(p, 1)))
    assert len(lh.thermal_features(p, 1)) == 4
    assert f["energy_density"] == pytest.approx(200 / (1000 * 0.1 * 0.03))
    assert f["start_temperature"] == pytest.approx(373.15)
    assert f["fusion_margin"] == pytest.approx(lh.fusion_margin(p, t0=373.15))


def test_features_cooling_rate_agrees_with_temperature_field():
    p = process()
    log_rate, _, _, start = lh.thermal_features(p, 300)
    # on the track behind the laser: find where T = solidus, then dT/dt = -v dT/dxi
    q = lh.TI64.absorptivity * p.power
    xi = -q / (2 * np.pi * lh.TI64.conductivity * (lh.TI64.solidus - start))
    h = abs(xi) * 1e-5
    t = lh.rosenthal_temperature(np.array([xi - h, xi + h]), 0, 0, p, t0=start)
    rate = p.speed * (t[1] - t[0]) / (2 * h)
    assert 10 ** log_rate == pytest.approx(rate, rel=1e-6)


def test_features_higher_layer_starts_hotter_and_cools_slower():
    low = lh.thermal_features(process(), 10)
    high = lh.thermal_features(process(), 500)
    assert high[3] > low[3]
    assert low[3] >= 373.15
    assert high[0] < low[0]


def test_features_longer_layer_time_starts_colder():
    short = lh.thermal_features(process(layer_time_s=8), 300)
    long = lh.thermal_features(process(layer_time_s=60), 300)
    assert long[3] < short[3]


# hardness_study

def test_study_split_is_disjoint_by_specimen_and_complete(study):
    train, test = study["train"], study["test"]
    assert np.array_equal(np.sort(np.concatenate([train, test])),
                          np.arange(len(study["hardness"])))
    s = study["specimens"]
    assert not set(s[train]) & set(s[test])
    assert len(set(s[test])) == round(0.25 * len(set(s)))


def test_study_drops_distorted_indents(table, study):
    good = np.isfinite(lh.vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"]))
    assert 0 < good.sum() < len(good)
    assert len(study["hardness"]) == good.sum()
    np.testing.assert_array_equal(study["features"], table["features"][good])
    np.testing.assert_array_equal(study["specimens"], table["specimen"][good])


def test_study_report_matches_model_fitted_on_training_rows_only(study):
    x, y = study["features"], study["hardness"]
    train, test = study["train"], study["test"]
    predicted = reference_ridge(x[train], y[train], x[test], study["penalty"])
    report = study["report"]
    assert report["mae"] == pytest.approx(np.mean(np.abs(predicted - y[test])))
    assert report["bias"] == pytest.approx(np.mean(predicted - y[test]))
    assert report["baseline_mae"] == pytest.approx(np.mean(np.abs(y[test] - y[train].mean())))


def test_study_test_hardness_does_not_influence_the_model(table, study):
    changed = dict(table)
    test_names = np.unique(study["specimens"][study["test"]])
    mask = np.isin(table["specimen"], test_names)
    # same relative change of both diagonals: hardness changes, the kept rows do not
    for key in ("d1_um", "d2_um"):
        changed[key] = np.where(mask, table[key] * 0.9, table[key])
    other = lh.hardness_study(changed)
    assert other["penalty"] == study["penalty"]
    np.testing.assert_allclose(other["model"].weights, study["model"].weights)
    assert other["model"].intercept == pytest.approx(study["model"].intercept)


def test_study_is_repeatable(table, study):
    again = lh.hardness_study(table)
    assert again["report"] == study["report"]
    np.testing.assert_array_equal(again["test"], study["test"])
