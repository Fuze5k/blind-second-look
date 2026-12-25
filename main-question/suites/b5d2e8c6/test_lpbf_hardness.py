import numpy as np
import pytest

from lpbf_hardness import Ridge, specimen_means, vickers_hardness


# vickers_hardness

def test_vickers_known_value():
    # HV = 1.8544 * 0.3 kgf / (0.040 mm)^2
    assert vickers_hardness(40.0, 40.0, 0.3) == pytest.approx(347.7)


def test_vickers_uses_mean_diagonal():
    assert vickers_hardness(40.4, 39.6, 0.3) == pytest.approx(347.7)


def test_vickers_scales_with_load_and_diagonal():
    base = vickers_hardness(40.0, 40.0, 0.3)
    assert vickers_hardness(40.0, 40.0, 0.6) == pytest.approx(2 * base)
    assert vickers_hardness(80.0, 80.0, 0.3) == pytest.approx(base / 4)


@pytest.mark.parametrize("d1, d2", [(44.0, 40.0), (40.0, 44.0)])
def test_vickers_distorted_indent_is_nan_in_either_order(d1, d2):
    assert np.isnan(vickers_hardness(d1, d2, 0.3))


def test_vickers_max_asymmetry_is_respected():
    assert np.isfinite(vickers_hardness(44.0, 40.0, 0.3, max_asymmetry=0.2))
    assert np.isnan(vickers_hardness(40.4, 40.0, 0.3, max_asymmetry=0.005))


def test_vickers_arrays_reject_only_distorted_rows():
    hv = vickers_hardness([40.0, 44.0, 50.0], [40.0, 40.0, 50.0], 0.3)
    assert np.isnan(hv).tolist() == [False, True, False]
    assert hv[[0, 2]] == pytest.approx([347.7, 222.528])


# specimen_means

def test_specimen_means_interleaved_labels():
    labels, means = specimen_means([1.0, 10.0, 3.0, 20.0, 5.0], ["b", "a", "b", "a", "b"])
    assert labels.tolist() == ["a", "b"]
    assert means == pytest.approx([15.0, 3.0])


def test_specimen_means_single_indent_and_integer_values():
    labels, means = specimen_means([1, 2, 7], ["x", "x", "y"])
    assert labels.tolist() == ["x", "y"]
    assert means == pytest.approx([1.5, 7.0])


def test_specimen_means_length_mismatch_raises():
    with pytest.raises(ValueError):
        specimen_means([1.0, 2.0], ["a", "a", "b"])


# Ridge

@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    x = rng.normal([5.0, -200.0, 0.01], [2.0, 50.0, 0.003], size=(40, 3))
    y = 300.0 + x @ np.array([3.0, 0.1, 500.0]) + rng.normal(0, 1.0, 40)
    return x, y


def test_ridge_zero_penalty_matches_least_squares(data):
    x, y = data
    design = np.column_stack([np.ones(len(x)), x])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    assert Ridge(0.0).fit(x, y).predict(x) == pytest.approx(design @ coef)


def test_ridge_closed_form_one_feature():
    # standardised x has z'z = n = 2, so the slope shrinks by 2 / (2 + penalty)
    x = np.array([[0.0], [2.0]])
    y = np.array([10.0, 14.0])
    model = Ridge(2.0).fit(x, y)
    assert model.predict(np.array([[0.0], [1.0], [2.0]])) == pytest.approx([11.0, 12.0, 13.0])


def test_ridge_huge_penalty_predicts_mean(data):
    x, y = data
    assert Ridge(1e12).fit(x, y).predict(x) == pytest.approx(np.full(len(y), y.mean()))


def test_ridge_does_not_depend_on_feature_units(data):
    x, y = data
    factor, offset = np.array([1000.0, 0.01, 7.0]), np.array([3.0, -8.0, 100.0])
    x2 = x * factor + offset
    assert Ridge(5.0).fit(x2, y).predict(x2) == pytest.approx(Ridge(5.0).fit(x, y).predict(x))


def test_ridge_constant_column_is_ignored(data):
    x, y = data
    with_constant = np.column_stack([x, np.full(len(x), 4.0)])
    model = Ridge(1.0).fit(with_constant, y)
    assert model.predict(with_constant) == pytest.approx(Ridge(1.0).fit(x, y).predict(x))


def test_ridge_leaves_inputs_unchanged(data):
    x, y = data
    x0, y0 = x.copy(), y.copy()
    Ridge().fit(x, y).predict(x)
    assert np.array_equal(x, x0) and np.array_equal(y, y0)
