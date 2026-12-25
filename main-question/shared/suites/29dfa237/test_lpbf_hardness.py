"""Tests for choose_penalty, hardness_study and thermal_features."""

import numpy as np
import pytest

from lpbf_hardness import (
    FEATURE_NAMES,
    TI64,
    Process,
    Ridge,
    choose_penalty,
    hardness_study,
    synthetic_indents,
    thermal_features,
)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 100, 10)


@pytest.fixture
def table():
    return synthetic_indents(n_specimens=20, n_indents=5, seed=1)


def grouped_data(noise, slope, n_specimens=20, n_indents=4, seed=0):
    rng = np.random.default_rng(seed)
    specimens = np.repeat([f"S{i}" for i in range(n_specimens)], n_indents)
    x = np.repeat(rng.normal(size=(n_specimens, 3)), n_indents, axis=0)
    y = 350 + slope * x[:, 0] + noise * rng.normal(size=len(specimens))
    return x, y, specimens


# thermal_features


def test_features_of_first_layer_match_hand_formulas(process):
    q = 0.35 * 200
    t0 = 373.15
    rate = 2 * np.pi * 25 * 1.0 * (1877 - t0) ** 2 / q
    width = np.sqrt(8 * q / (np.pi * np.e * 4200 * 750 * (1923 - t0) * 1.0))
    margin = 1 - (100e-6 / width) ** 2 - (30e-6 / (width / 2)) ** 2
    expected = [np.log10(rate), 200 / (1000 * 0.1 * 0.03), margin, t0]
    result = thermal_features(process, 1)
    assert result.shape == (len(FEATURE_NAMES),)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_second_layer_start_temperature(process):
    height = 30e-6
    heating = 0.35 * 200 / (100e-6 * 1.0) / (4200 * 750 * height)
    tau = 4 * height**2 / (np.pi**2 * TI64.diffusivity)
    expected = 373.15 + heating * np.exp(-10 / tau)
    assert thermal_features(process, 2)[3] == pytest.approx(expected)


def test_heat_build_up_changes_features():
    hot = Process.from_machine(250, 1000, 100, 30, 200, 2)
    low, high = thermal_features(hot, 1), thermal_features(hot, 500)
    assert high[3] > low[3]  # warmer part
    assert high[0] < low[0]  # slower cooling
    assert high[2] > low[2]  # larger melt pool
    assert high[1] == low[1]  # energy density is a machine setting


def test_very_long_layer_time_returns_to_preheat():
    slow = Process.from_machine(200, 1000, 100, 30, 100, 1e9)
    np.testing.assert_allclose(thermal_features(slow, 50), thermal_features(slow, 1))


def test_part_at_solidus_is_rejected():
    process = Process.from_machine(200, 1000, 100, 30, 1700, 10)
    with pytest.raises(ValueError):
        thermal_features(process, 1)


# choose_penalty


def test_clear_signal_gets_smallest_penalty():
    x, y, specimens = grouped_data(noise=0.01, slope=30)
    assert choose_penalty(x, y, specimens) == 0.01


def test_pure_noise_gets_largest_penalty():
    x, y, specimens = grouped_data(noise=10, slope=0)
    assert choose_penalty(x, y, specimens) == 100.0


def test_matches_explicit_leave_one_specimen_out():
    x, y, specimens = grouped_data(noise=8, slope=5, n_specimens=8)
    candidates = (0.01, 1.0, 10.0, 1000.0)
    errors = []
    for penalty in candidates:
        total = 0.0
        for label in np.unique(specimens):
            out = specimens == label
            model = Ridge(penalty).fit(x[~out], y[~out])
            total += np.sum((y[out] - model.predict(x[out])) ** 2)
        errors.append(total)
    best = candidates[int(np.argmin(errors))]
    assert choose_penalty(x, y, specimens, candidates, n_folds=8) == best


def test_folds_never_split_a_specimen(monkeypatch):
    specimens = np.repeat(np.arange(10), 3)
    x = np.column_stack([specimens, np.arange(30)]).astype(float)
    original_fit, original_predict = Ridge.fit, Ridge.predict
    trained, tested = [], []

    def fit(self, x_fit, y_fit):
        trained.append(set(x_fit[:, 0]))
        return original_fit(self, x_fit, y_fit)

    def predict(self, x_new):
        tested.append(set(x_new[:, 0]))
        return original_predict(self, x_new)

    monkeypatch.setattr(Ridge, "fit", fit)
    monkeypatch.setattr(Ridge, "predict", predict)
    choose_penalty(x, x[:, 1], specimens, candidates=(1.0,))
    assert len(tested) == 5
    assert all(not (a & b) for a, b in zip(trained, tested))
    assert sorted(s for fold in tested for s in fold) == list(range(10))


# hardness_study


def test_distorted_indents_are_dropped(table):
    table["d1_um"][0] = 2 * table["d2_um"][0]
    d1, d2 = table["d1_um"], table["d2_um"]
    keep = np.abs(d1 - d2) / ((d1 + d2) / 2) <= 0.05
    result = hardness_study(table)
    expected = 1.8544 * 0.3 / ((d1 + d2)[keep] / 2e3) ** 2
    np.testing.assert_allclose(result["hardness"], expected)
    np.testing.assert_array_equal(result["specimens"], table["specimen"][keep])
    np.testing.assert_array_equal(result["features"], table["features"][keep])


def test_split_is_by_specimen_and_complete(table):
    result = hardness_study(table)
    train, test, specimens = result["train"], result["test"], result["specimens"]
    assert not set(specimens[train]) & set(specimens[test])
    assert len(set(specimens[test])) == 5
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(specimens)))


def test_test_hardness_does_not_influence_the_fit(table):
    first = hardness_study(table)
    test_labels = first["specimens"][first["test"]]
    changed = dict(table)
    mask = np.isin(table["specimen"], test_labels)
    for key in ("d1_um", "d2_um"):
        changed[key] = np.where(mask, table[key] * 1.3, table[key])
    second = hardness_study(changed)
    assert second["penalty"] == first["penalty"]
    np.testing.assert_allclose(second["model"].weights, first["model"].weights)
    assert second["model"].intercept == pytest.approx(first["model"].intercept)


def test_report_agrees_with_returned_model(table):
    result = hardness_study(table)
    test = result["test"]
    measured = result["hardness"][test]
    error = result["model"].predict(result["features"][test]) - measured
    report = result["report"]
    assert report["mae"] == pytest.approx(np.mean(np.abs(error)))
    assert report["bias"] == pytest.approx(np.mean(error))
    assert result["model"].penalty == result["penalty"]
    # As documented in the docstring: the mean of the TEST rows.
    assert report["baseline_mae"] == pytest.approx(np.mean(np.abs(measured - measured.mean())))


def test_same_seed_same_result(table):
    a, b = hardness_study(table, seed=3), hardness_study(table, seed=3)
    assert a["report"] == b["report"]
    np.testing.assert_array_equal(a["test"], b["test"])
