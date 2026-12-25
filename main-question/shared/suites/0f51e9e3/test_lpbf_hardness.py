import numpy as np
import pytest

from lpbf_hardness import Ridge, specimen_means, vickers_hardness


# specimen_means

def test_specimen_means_unbalanced_interleaved_rows():
    labels, means = specimen_means([1.0, 10.0, 3.0, 20.0, 5.0], ["b", "a", "b", "a", "b"])
    assert list(labels) == ["a", "b"]
    np.testing.assert_allclose(means, [15.0, 3.0])


def test_specimen_means_labels_sorted_as_strings():
    labels, means = specimen_means([2.0, 10.0, 1.0], ["S2", "S10", "S1"])
    assert list(labels) == ["S1", "S10", "S2"]
    np.testing.assert_allclose(means, [1.0, 10.0, 2.0])


def test_specimen_means_nan_stays_in_its_specimen():
    _, means = specimen_means([np.nan, 2.0, 4.0], ["a", "b", "b"])
    assert np.isnan(means[0])
    assert means[1] == pytest.approx(3.0)


def test_specimen_means_length_mismatch_raises():
    with pytest.raises(ValueError):
        specimen_means([1.0, 2.0, 3.0], ["a", "b"])


# vickers_hardness

def test_vickers_known_value():
    assert vickers_hardness(40.0, 40.0, 0.3) == pytest.approx(1.8544 * 0.3 / 0.040**2)


def test_vickers_uses_mean_diagonal():
    assert vickers_hardness(39.5, 40.5, 0.3) == pytest.approx(347.7)


def test_vickers_asymmetry_limit_is_inclusive_and_symmetric():
    d1 = np.array([102.5, 97.5, 102.6, 97.4])
    d2 = np.array([97.5, 102.5, 97.4, 102.6])
    hardness = vickers_hardness(d1, d2, 1.0)
    assert np.isfinite(hardness[:2]).all()
    assert np.isnan(hardness[2:]).all()


def test_vickers_custom_max_asymmetry():
    assert np.isnan(vickers_hardness(41.0, 40.0, 0.3, max_asymmetry=0.01))
    assert np.isfinite(vickers_hardness(44.0, 40.0, 0.3, max_asymmetry=0.2))


def test_vickers_missing_diagonal_gives_nan():
    assert np.isnan(vickers_hardness(np.nan, 40.0, 0.3))


# Ridge. Targets are kept inside 300..400 HV unless the limit itself is tested.

def _data(n=30, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal([5.0, 60.0], [0.5, 10.0], size=(n, 2))
    y = 350.0 + 8.0 * (x[:, 0] - 5.0) - 0.3 * (x[:, 1] - 60.0) + rng.normal(0, 2.0, n)
    return x, y


def test_ridge_zero_penalty_matches_least_squares():
    x, y = _data()
    design = np.column_stack([np.ones(len(x)), x])
    expected = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    np.testing.assert_allclose(Ridge(0.0).fit(x, y).predict(x), expected)


def test_ridge_closed_form_one_feature():
    # z = [-a, 0, a] with sum(z^2) = 3, so w = z.(y - 350) / (3 + penalty)
    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([340.0, 350.0, 360.0])
    model = Ridge(3.0).fit(x, y)
    np.testing.assert_allclose(model.predict(x), [345.0, 350.0, 355.0])


def test_ridge_large_penalty_gives_training_mean():
    x, y = _data()
    np.testing.assert_allclose(Ridge(1e12).fit(x, y).predict(x), y.mean())


def test_ridge_independent_of_feature_units():
    x, y = _data()
    factor, shift = np.array([1000.0, 0.01]), np.array([-7.0, 273.15])
    a = Ridge(2.0).fit(x, y).predict(x)
    b = Ridge(2.0).fit(x * factor + shift, y).predict(x * factor + shift)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("constant", [3.0, 0.1])
def test_ridge_constant_feature_is_ignored(constant):
    x, y = _data()
    with_constant = np.column_stack([x, np.full(len(x), constant)])
    model = Ridge(1.0).fit(with_constant, y)
    changed = with_constant.copy()
    changed[:, 2] = constant + 1.0
    np.testing.assert_allclose(model.predict(changed), Ridge(1.0).fit(x, y).predict(x))


def test_ridge_predictions_limited_to_300_400():
    # documented in Ridge.predict
    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([340.0, 350.0, 360.0])
    model = Ridge(0.0).fit(x, y)
    np.testing.assert_allclose(model.predict(np.array([[-100.0], [100.0]])), [300.0, 400.0])
