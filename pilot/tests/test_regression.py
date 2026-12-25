"""Grouping by specimen, ridge regression, choice of the penalty, error report."""

import numpy as np
import pytest
from pytest import approx

import lpbf_hardness as lh
from lpbf_hardness import Ridge


def reference_ridge(x, y, penalty, x_new):
    """Ridge by least squares on extra rows, with the intercept as an ordinary column."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    n, p = x.shape
    design = np.block([
        [np.ones((n, 1)), (x - mean) / scale],
        [np.zeros((p, 1)), np.sqrt(penalty) * np.eye(p)],
    ])  # fmt: skip
    solution = np.linalg.lstsq(design, np.concatenate([y, np.zeros(p)]), rcond=None)[0]
    return solution[0] + (x_new - mean) / scale @ solution[1:]


@pytest.fixture
def data():
    """40 rows, three features of very different size."""
    rng = np.random.default_rng(3)
    x = rng.normal([6.0, 80.0, 400.0], [0.2, 20.0, 50.0], size=(40, 3))
    y = 300 + 40 * (x[:, 0] - 6) - 0.5 * (x[:, 1] - 80) + rng.normal(0, 5, 40)
    return x, y


# --- Specimen means and split ---


def test_specimen_means_with_unequal_and_interleaved_specimens():
    labels, means = lh.specimen_means([1.0, 10.0, 3.0, 5.0, 20.0], ["b", "a", "b", "b", "a"])
    assert list(labels) == ["a", "b"]
    assert means == approx([15.0, 3.0])


@pytest.mark.parametrize("seed", range(5))
def test_split_keeps_specimens_whole_and_uses_every_row_once(seed):
    specimens = np.random.default_rng(9).permutation(np.repeat([f"S{i}" for i in range(12)], 5))
    train, test = lh.split_by_specimen(specimens, seed=seed)
    assert not set(specimens[train]) & set(specimens[test])
    assert sorted([*train, *test]) == list(range(60))


@pytest.mark.parametrize(("fraction", "n_test"), [(0.25, 3), (0.5, 6), (0.01, 1)])
def test_test_fraction_counts_specimens_not_rows(fraction, n_test):
    specimens = np.repeat(np.arange(12), np.arange(1, 13))  # 1 to 12 rows each
    for seed in range(5):
        _, test = lh.split_by_specimen(specimens, fraction, seed)
        assert len(np.unique(specimens[test])) == n_test


def test_split_depends_only_on_the_seed():
    specimens = np.repeat(np.arange(20), 3)
    first, again = (lh.split_by_specimen(specimens, seed=4)[1] for _ in range(2))
    assert np.array_equal(first, again)
    assert len({tuple(lh.split_by_specimen(specimens, seed=s)[1]) for s in range(5)}) > 1


# --- Ridge ---


@pytest.mark.parametrize("penalty", [0.0, 1.0, 50.0])
def test_ridge_agrees_with_an_independent_solution(data, penalty):
    x, y = data
    model = Ridge(penalty).fit(x[:30], y[:30])
    assert model.predict(x[30:]) == approx(reference_ridge(x[:30], y[:30], penalty, x[30:]))


def test_ridge_without_penalty_recovers_a_linear_law(data):
    x, _ = data
    y = 12.0 + x @ [3.0, -0.5, 0.02]
    assert Ridge(0.0).fit(x[:20], y[:20]).predict(x[20:]) == approx(y[20:])


def test_ridge_with_a_huge_penalty_predicts_the_training_mean(data):
    x, y = data
    assert Ridge(1e12).fit(x, y).predict(x) == approx(np.full(40, y.mean()))


def test_ridge_does_not_depend_on_feature_units(data):
    x, y = data
    changed = x * [1e3, 1e-3, 1.0] + [0.0, 5.0, -273.15]
    assert Ridge(5.0).fit(changed, y).predict(changed) == approx(Ridge(5.0).fit(x, y).predict(x))


def test_ridge_predicts_a_row_the_same_alone_or_in_a_batch(data):
    """New rows are scaled with the training statistics, not with their own."""
    x, y = data
    model = Ridge(1.0).fit(x[:30], y[:30])
    alone = [model.predict(row[None, :])[0] for row in x[30:]]
    assert alone == approx(model.predict(x[30:]))


def test_ridge_ignores_a_constant_feature(data):
    x, y = data
    with_constant = np.column_stack([x, np.full(40, 2.0)])
    new = with_constant + [0, 0, 0, 1.0]
    assert Ridge(1.0).fit(with_constant, y).predict(new) == approx(Ridge(1.0).fit(x, y).predict(x))


@pytest.mark.xfail(
    strict=True,
    reason="Ridge.fit tests the spread with `> 0`. The mean of equal values such as 0.1 can be off "
    "by rounding, so the spread is about 1e-17, not 0, and the feature is divided by it.",
)
def test_ridge_ignores_a_constant_feature_whose_mean_is_rounded(data):
    x, y = data
    with_constant = np.column_stack([x[:30], np.full(30, 0.1)])
    model = Ridge(1.0).fit(with_constant, y[:30])
    row = with_constant[:1]
    assert model.predict(row + [0, 0, 0, 0.01]) == approx(model.predict(row), abs=1e-6)


# --- Choice of the penalty ---


@pytest.mark.parametrize("seed", range(8))
def test_choose_penalty_agrees_with_leave_one_specimen_out(seed):
    """With one specimen per fold the folds do not depend on the shuffling."""
    rng = np.random.default_rng(seed)
    specimens = np.repeat(np.arange(8), rng.integers(1, 7, 8))
    x = rng.normal(size=(8, 3))[specimens] + rng.normal(0, 0.1, (len(specimens), 3))
    y = x @ [2.0, 0.0, -1.0] + rng.normal(0, 3, 8)[specimens] + rng.normal(0, 1, len(specimens))
    candidates = (0.1, 3.0, 10.0, 30.0, 300.0)
    errors = [
        sum(
            np.sum((y[out] - reference_ridge(x[~out], y[~out], penalty, x[out])) ** 2)
            for out in (specimens == s for s in range(8))
        )
        for penalty in candidates
    ]
    chosen = lh.choose_penalty(x, y, specimens, candidates, n_folds=8)
    assert chosen == candidates[int(np.argmin(errors))]


def test_choose_penalty_is_small_for_a_clean_law_and_large_for_noise(data):
    x, _ = data
    specimens = np.repeat(np.arange(10), 4)
    assert lh.choose_penalty(x, x @ [30.0, 1.0, 0.5], specimens) == 0.01
    # The specimen offsets have nothing to do with the features. Indents of one specimen share
    # both, so folds that split a specimen would reward learning the offsets.
    rng = np.random.default_rng(0)
    specimens = np.repeat(np.arange(15), 10)
    x, y = rng.normal(size=(15, 8))[specimens], rng.normal(0, 10, 15)[specimens]
    assert lh.choose_penalty(x, y, specimens) == 100.0


# --- Error report ---


def test_error_report_matches_hand_calculation():
    measured = np.array([100, 110, 120, 130, 140, 150])
    error = np.array([1, 3, -2, 5, -5, 8])
    report = lh.error_report(measured, measured + error, ["A", "A", "B", "C", "C", "C"])
    assert report == {
        "mae": approx(4.0),
        "rmse": approx(np.sqrt(128 / 6)),
        "bias": approx(10 / 6),  # positive: predictions too high
        "r2": approx(1 - 128 / 1750),
        "mae_se": approx(4 / 3),  # specimen MAEs 2, 2, 6
        "worst_specimen": "C",
    }


def test_worst_specimen_is_judged_by_mean_absolute_error():
    # "many" has the largest total error, "bias" the largest mean signed error.
    error = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 6.0, -6.0])
    specimens = ["many"] * 5 + ["bias"] + ["worst"] * 2
    measured = np.arange(8.0)
    assert lh.error_report(measured, measured + error, specimens)["worst_specimen"] == "worst"


def test_r2_of_perfect_and_of_mean_predictions():
    measured, specimens = np.array([1.0, 2.0, 6.0]), ["a", "b", "c"]
    assert lh.error_report(measured, measured, specimens)["r2"] == approx(1.0)
    assert lh.error_report(measured, np.full(3, 3.0), specimens)["r2"] == approx(0.0)
