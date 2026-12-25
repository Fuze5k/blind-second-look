import numpy as np
import pytest

from lpbf_hardness import Ridge, choose_penalty, specimen_means, vickers_hardness


# specimen_means

def test_means_sorted_labels_unequal_counts_interleaved():
    labels, means = specimen_means([10.0, 1.0, 20.0, 3.0, 30.0], ["b", "a", "b", "a", "b"])
    assert list(labels) == ["a", "b"]
    np.testing.assert_allclose(means, [2.0, 20.0])


def test_means_integer_values_are_not_truncated():
    _, means = specimen_means([1, 2], [7, 7])
    np.testing.assert_allclose(means, [1.5])


def test_means_length_mismatch_raises():
    with pytest.raises(ValueError):
        specimen_means([1.0, 2.0, 3.0], ["a", "b"])


# vickers_hardness

def test_hardness_known_value():
    # HV0.3 with 40 um diagonals: 1.8544 * 0.3 / 0.04**2
    assert float(vickers_hardness(40.0, 40.0, 0.3)) == pytest.approx(347.7)


def test_hardness_uses_mean_diagonal_and_arrays():
    hv = vickers_hardness([40.5, 50.0], [39.5, 50.0], 0.3)
    np.testing.assert_allclose(hv, [347.7, 1.8544 * 0.3 / 0.05**2])


def test_hardness_rejects_long_first_diagonal():
    assert np.isnan(vickers_hardness(44.0, 40.0, 0.3))


def test_hardness_rejects_long_second_diagonal():
    # Distortion does not depend on which diagonal was recorded first.
    assert np.isnan(vickers_hardness(40.0, 44.0, 0.3))


def test_hardness_asymmetry_threshold():
    # 41/39 is exactly 5 % of the mean; use values clearly on each side
    assert np.isfinite(vickers_hardness(40.98, 39.02, 0.3))  # 4.9 %
    assert np.isnan(vickers_hardness(41.02, 38.98, 0.3))  # 5.1 %
    assert np.isfinite(vickers_hardness(44.0, 40.0, 0.3, max_asymmetry=0.1))


# choose_penalty

def linear_data(noise, n_specimens=10, n_indents=4, seed=1):
    rng = np.random.default_rng(seed)
    x = np.repeat(rng.normal(size=(n_specimens, 2)), n_indents, axis=0)
    y = 350.0 + x @ np.array([20.0, -10.0]) + noise * rng.normal(size=len(x))
    return x, y, np.repeat([f"S{i}" for i in range(n_specimens)], n_indents)


def test_penalty_small_for_exact_linear_trend():
    x, y, s = linear_data(noise=0.0)
    assert choose_penalty(x, y, s, candidates=(100.0, 0.001, 10.0)) == 0.001


def test_penalty_large_when_features_carry_no_information():
    # Also guards the grouping: splitting single indents would reward a small penalty.
    rng = np.random.default_rng(3)
    s = np.repeat(np.arange(12), 4)
    x = np.repeat(rng.normal(size=(12, 6)), 4, axis=0)
    y = 350.0 + np.repeat(rng.normal(0, 10, 12), 4)
    assert choose_penalty(x, y, s, candidates=(0.01, 1e6)) == 1e6


def test_penalty_matches_leave_one_specimen_out_by_hand():
    x, y, s = linear_data(noise=15.0, n_specimens=6)
    candidates = (0.01, 1.0, 10.0, 100.0)
    errors = []
    for penalty in candidates:
        total = 0.0
        for label in np.unique(s):
            out = s == label
            model = Ridge(penalty).fit(x[~out], y[~out])
            total += np.sum((y[out] - model.predict(x[out])) ** 2)
        errors.append(total)
    chosen = choose_penalty(x, y, s, candidates=candidates, n_folds=6)
    assert chosen == candidates[int(np.argmin(errors))]


def test_penalty_reproducible_and_inputs_unchanged():
    x, y, s = linear_data(noise=10.0)
    before = x.copy(), y.copy(), s.copy()
    assert choose_penalty(x, y, s, seed=4) == choose_penalty(x, y, s, seed=4)
    for old, new in zip(before, (x, y, s)):
        np.testing.assert_array_equal(old, new)


def test_penalty_more_folds_than_specimens_is_leave_one_out():
    x, y, s = linear_data(noise=10.0, n_specimens=4)
    assert choose_penalty(x, y, s, n_folds=9) == choose_penalty(x, y, s, n_folds=4)
