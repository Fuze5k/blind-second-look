"""Tests for error_report, Process and Ridge."""

import dataclasses

import numpy as np
import pytest

from lpbf_hardness import Process, Ridge, error_report


def test_error_report_hand_computed_values():
    # errors (predicted - measured): +2, -4, +6, 0; one indent per specimen
    report = error_report([300, 310, 320, 330], [302, 306, 326, 330], ["a", "b", "c", "d"])
    assert set(report) == {"mae", "rmse", "bias", "r2", "mae_se", "worst_specimen"}
    assert report["mae"] == pytest.approx(3.0)
    assert report["rmse"] == pytest.approx(np.sqrt(14.0))
    assert report["bias"] == pytest.approx(1.0)
    assert report["r2"] == pytest.approx(1.0 - 56.0 / 500.0)
    assert report["mae_se"] == pytest.approx(np.std([2, 4, 6, 0], ddof=1) / 2.0)
    assert report["worst_specimen"] == "c"


def test_error_report_worst_specimen_is_by_mean_not_sum_or_single_indent():
    # A: many small errors (largest sum). B: one large and one zero (largest single).
    # C: largest mean.
    specimens = ["C", "A", "B", "A", "C", "A", "A", "A", "B", "A", "A"]
    errors = {"A": [3] * 7, "B": [9, 0], "C": [-6, 6]}
    queue = {k: iter(v) for k, v in errors.items()}
    measured = np.arange(300.0, 300.0 + len(specimens))
    predicted = measured + [next(queue[s]) for s in specimens]
    report = error_report(measured, predicted, specimens)
    assert report["worst_specimen"] == "C"


def test_error_report_mean_predictor_has_zero_r2_and_numeric_label_is_str():
    report = error_report([1.0, 2.0, 6.0], [3.0, 3.0, 3.0], [10, 2, 7])
    assert report["r2"] == pytest.approx(0.0)
    assert report["worst_specimen"] == "7"


@pytest.mark.xfail(
    strict=True,
    reason="mae_se counts indents as independent, contrary to the module's conventions",
)
def test_error_report_mae_se_does_not_shrink_when_indents_are_repeated():
    measured = np.array([300.0, 310.0, 320.0])
    predicted = np.array([301.0, 315.0, 329.0])
    specimens = np.array(["a", "b", "c"])
    once = error_report(measured, predicted, specimens)["mae_se"]
    repeated = error_report(
        np.repeat(measured, 8), np.repeat(predicted, 8), np.repeat(specimens, 8)
    )["mae_se"]
    assert repeated == pytest.approx(once)


def test_from_machine_converts_units():
    p = Process.from_machine(200, 1200, 100, 30, 150, 12)
    assert dataclasses.astuple(p) == pytest.approx((200, 1.2, 1e-4, 3e-5, 423.15, 12))


def test_from_machine_keywords_match_interface():
    p = Process.from_machine(
        layer_time_s=12, preheat_c=0, layer_um=30, hatch_um=100, speed_mm_s=1000, power_w=250
    )
    assert dataclasses.astuple(p) == pytest.approx((250, 1.0, 100e-6, 30e-6, 273.15, 12))


def test_process_is_frozen():
    p = Process(200, 1.0, 1e-4, 3e-5, 400.0, 10.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.power = 300


def _data(n=40, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal([5.0, 60.0, 0.3], [0.2, 10.0, 0.05], size=(n, 3))
    y = 350 + x @ np.array([20.0, -0.5, 40.0]) + rng.normal(0, 3, n)
    return x, y


def test_ridge_minimises_stated_objective():
    x, y = _data()
    model = Ridge(5.0).fit(x, y)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    # reference: least squares on rows augmented with sqrt(penalty), intercept unpenalised
    a = np.block([[np.ones((len(y), 1)), z], [np.zeros((3, 1)), np.sqrt(5.0) * np.eye(3)]])
    ref = np.linalg.lstsq(a, np.concatenate([y, np.zeros(3)]), rcond=None)[0]
    assert model.intercept == pytest.approx(ref[0])
    assert model.weights == pytest.approx(ref[1:])


def test_ridge_without_penalty_recovers_exact_linear_relation_on_new_rows():
    x, _ = _data()
    new, _ = _data(5, seed=2)
    coef = np.array([20.0, -0.5, 40.0])
    model = Ridge(0.0).fit(x, 100 + x @ coef)
    # one row at a time: scaling must come from the training rows
    for row in new:
        assert model.predict(row[None, :]) == pytest.approx([100 + row @ coef])


def test_ridge_large_penalty_predicts_training_mean():
    x, y = _data()
    assert Ridge(1e12).fit(x, y).predict(x) == pytest.approx(np.full(len(y), y.mean()))


def test_ridge_is_unaffected_by_feature_units_and_keeps_inputs():
    x, y = _data()
    x0, y0 = x.copy(), y.copy()
    factor, shift = np.array([1000.0, 0.01, 5.0]), np.array([3.0, -7.0, 100.0])
    a = Ridge(2.0).fit(x, y).predict(x)
    b = Ridge(2.0).fit(x * factor + shift, y).predict(x * factor + shift)
    assert b == pytest.approx(a)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(y, y0)


def test_ridge_ignores_exactly_constant_column():
    x, y = _data()
    padded = np.column_stack([x, np.full(len(y), 2.0)])
    model = Ridge(1.0).fit(padded, y)
    moved = padded.copy()
    moved[:, 3] = 3.0
    assert model.predict(moved) == pytest.approx(Ridge(1.0).fit(x, y).predict(x))


@pytest.mark.parametrize("value", [0.1, 0.7, 1877.3])
def test_ridge_ignores_constant_column_with_rounding_noise(value):
    # The mean of identical floats can differ from them by rounding, so std is not 0.
    x, y = _data(7)
    padded = np.column_stack([x, np.full(len(y), value)])
    model = Ridge(1.0).fit(padded, y)
    moved = padded.copy()
    moved[:, 3] = value * 1.1
    assert model.predict(moved) == pytest.approx(model.predict(padded), abs=1e-6)
