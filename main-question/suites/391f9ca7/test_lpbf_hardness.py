import numpy as np
import pytest

from lpbf_hardness import Ridge, choose_penalty, error_report


def linear_data(n=40, level=350.0, slopes=(5.0, -3.0), noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, len(slopes)))
    y = level + x @ np.array(slopes) + rng.normal(0, noise, n)
    specimens = np.repeat([f"S{i}" for i in range(n // 4)], 4)
    return x, y, specimens


def closed_form(x, y, x_new, penalty):
    mean, std = x.mean(axis=0), x.std(axis=0)
    z = (x - mean) / std
    w = np.linalg.solve(z.T @ z + penalty * np.eye(x.shape[1]), z.T @ (y - y.mean()))
    return y.mean() + (x_new - mean) / std @ w


# error_report

def test_error_report_hand_computed():
    measured = [300, 310, 320, 330]
    predicted = [302, 306, 326, 330]  # errors 2, -4, 6, 0
    r = error_report(measured, predicted, ["a", "a", "b", "b"])
    assert r["mae"] == pytest.approx(3.0)
    assert r["rmse"] == pytest.approx(np.sqrt(14.0))
    assert r["bias"] == pytest.approx(1.0)  # predicted minus measured
    assert r["r2"] == pytest.approx(1 - 56 / 500)
    # specimen mae: a=3, b=3
    assert r["mae_se"] == pytest.approx(0.0)


def test_error_report_standard_error_is_between_specimens():
    r = error_report([300] * 6, [301, 301, 303, 303, 308, 308], list("aabbcc"))
    assert r["mae_se"] == pytest.approx(np.std([1, 3, 8], ddof=1) / np.sqrt(3))
    assert r["worst_specimen"] == "c"


def test_error_report_worst_specimen_uses_absolute_error_and_labels():
    # "S10" has errors that cancel in sign but are the largest in size
    r = error_report([350] * 4, [340, 360, 355, 355], ["S10", "S10", "S2", "S2"])
    assert r["worst_specimen"] == "S10"
    assert r["bias"] == pytest.approx(2.5)


def test_error_report_does_not_depend_on_row_order():
    measured = np.array([300.0, 320, 340, 360, 380, 390])
    predicted = measured + [1, -2, 3, -4, 5, -9]
    specimens = np.array(list("abcabc"))
    order = [5, 2, 0, 4, 1, 3]
    a = error_report(measured, predicted, specimens)
    b = error_report(measured[order], predicted[order], specimens[order])
    assert a.pop("worst_specimen") == b.pop("worst_specimen")
    assert a == pytest.approx(b)


def test_error_report_perfect_and_mean_predictions():
    y = [300.0, 320.0, 340.0, 360.0]
    perfect = error_report(y, y, list("aabb"))
    assert (perfect["mae"], perfect["r2"]) == (0.0, 1.0)
    assert error_report(y, [330.0] * 4, list("aabb"))["r2"] == pytest.approx(0.0)


# Ridge

@pytest.mark.parametrize("penalty", [0.1, 1.0, 10.0])
def test_ridge_matches_closed_form(penalty):
    x, y, _ = linear_data(noise=1.0)
    got = Ridge(penalty).fit(x, y).predict(x)
    np.testing.assert_allclose(got, closed_form(x, y, x, penalty))


def test_ridge_recovers_linear_relation_without_penalty():
    x, y, _ = linear_data()
    x_new = np.array([[0.5, 0.5], [-0.5, 0.2]])
    got = Ridge(0.0).fit(x, y).predict(x_new)
    np.testing.assert_allclose(got, 350 + x_new @ [5.0, -3.0])


def test_ridge_large_penalty_gives_training_mean():
    x, y, _ = linear_data(noise=1.0)
    np.testing.assert_allclose(Ridge(1e12).fit(x, y).predict(x), y.mean())


def test_ridge_does_not_depend_on_feature_units():
    x, y, _ = linear_data(noise=1.0)
    x2 = x * [1000.0, 0.001] + [500.0, -2.0]
    np.testing.assert_allclose(
        Ridge(3.0).fit(x2, y).predict(x2), Ridge(3.0).fit(x, y).predict(x)
    )


def test_ridge_constant_feature_is_ignored():
    x, y, _ = linear_data(noise=1.0)
    wide = np.column_stack([x, np.full(len(x), 7.0)])
    got = Ridge(1.0).fit(wide, y).predict(wide)
    np.testing.assert_allclose(got, Ridge(1.0).fit(x, y).predict(x))


@pytest.mark.parametrize("level", [250.0, 450.0])
def test_ridge_predicts_hardness_outside_300_to_400(level):
    x, y, _ = linear_data(level=level)
    np.testing.assert_allclose(Ridge(0.0).fit(x, y).predict(x), y)


# choose_penalty

def test_choose_penalty_small_for_clean_data_large_for_noise():
    candidates = (0.001, 1000.0)
    x, y, s = linear_data()
    assert choose_penalty(x, y, s, candidates) == 0.001
    x, y, s = linear_data(slopes=(0.0, 0.0), noise=5.0)
    assert choose_penalty(x, y, s, candidates) == 1000.0


def test_choose_penalty_holds_out_whole_specimens():
    # The feature only identifies the specimen; hardness is random per specimen.
    # Splitting by rows would reward a small penalty, splitting by specimen must not.
    rng = np.random.default_rng(3)
    n = 12
    x = np.repeat(np.eye(n), 6, axis=0)
    y = np.repeat(350 + rng.normal(0, 10, n), 6)
    s = np.repeat(np.arange(n), 6)
    assert choose_penalty(x, y, s, (0.001, 1000.0), n_folds=4) == 1000.0


def test_choose_penalty_works_outside_300_to_400():
    x, y, s = linear_data(level=450.0)
    assert choose_penalty(x, y, s, (1000.0, 0.001)) == 0.001
