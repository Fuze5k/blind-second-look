import numpy as np
import pytest

from lpbf_hardness import (Ridge, error_report, hardness_study, split_by_specimen,
                           synthetic_indents, vickers_hardness)


@pytest.fixture(scope="module")
def table():
    return synthetic_indents(n_specimens=20, n_indents=6, seed=1)


# error_report

def test_error_report_hand_values():
    r = error_report([300, 310, 320, 330], [302, 308, 326, 334], ["a", "a", "b", "b"])
    assert r["mae"] == pytest.approx(3.5)
    assert r["rmse"] == pytest.approx(np.sqrt(15))
    assert r["bias"] == pytest.approx(2.5)  # predicted - measured
    assert r["r2"] == pytest.approx(1 - 60 / 500)
    assert r["mae_se"] == pytest.approx(1.5)  # specimen MAEs 2 and 5
    assert r["worst_specimen"] == "b"


def test_error_report_perfect_prediction():
    r = error_report([1, 2, 3], [1, 2, 3], ["a", "b", "c"])
    assert (r["mae"], r["rmse"], r["bias"], r["r2"], r["mae_se"]) == (0, 0, 0, 1, 0)


def test_error_report_row_order_does_not_matter():
    m = np.array([300.0, 311, 322, 333, 345])
    p = np.array([301.0, 309, 327, 333, 340])
    s = np.array(["a", "b", "a", "c", "b"])
    order = [4, 2, 0, 3, 1]
    a, b = error_report(m, p, s), error_report(m[order], p[order], s[order])
    assert a.pop("worst_specimen") == b.pop("worst_specimen")
    assert a == pytest.approx(b)


# Ridge

def test_ridge_zero_penalty_recovers_linear_law():
    x = np.random.default_rng(0).normal(size=(30, 3))
    y = 5 + x @ [2.0, -1.0, 0.5]
    assert Ridge(0.0).fit(x, y).predict(x) == pytest.approx(y)


def test_ridge_one_feature_closed_form():
    x = np.array([[0.0], [2.0]])
    y = np.array([10.0, 14.0])
    # z = -1, 1; weight = z'(y - 12) / (z'z + penalty) = 4 / (2 + 2)
    model = Ridge(2.0).fit(x, y)
    assert model.predict(x) == pytest.approx([11.0, 13.0])


def test_ridge_large_penalty_predicts_mean():
    x = np.arange(10.0).reshape(-1, 1)
    y = 3 * x[:, 0]
    assert Ridge(1e12).fit(x, y).predict(x) == pytest.approx(np.full(10, y.mean()))


def test_ridge_independent_of_feature_units():
    x = np.random.default_rng(1).normal(size=(20, 2))
    y = x @ [1.0, 3.0]
    factor, shift = np.array([1000.0, 0.01]), np.array([50.0, -2.0])
    x2 = x * factor + shift
    assert Ridge(5.0).fit(x2, y).predict(x2) == pytest.approx(Ridge(5.0).fit(x, y).predict(x))


def test_ridge_constant_column_is_harmless():
    x = np.column_stack([np.arange(8.0), np.full(8, 7.0)])
    y = 2 * x[:, 0] + 1
    pred = Ridge(1e-8).fit(x, y).predict(x)
    assert pred == pytest.approx(y)


# hardness_study

def test_study_split_keeps_specimens_apart(table):
    out = hardness_study(table, seed=2)
    s = out["specimens"]
    assert not set(s[out["train"]]) & set(s[out["test"]])
    assert sorted(np.r_[out["train"], out["test"]]) == list(range(len(s)))
    train, test = split_by_specimen(s, 0.25, 2)
    assert np.array_equal(train, out["train"]) and np.array_equal(test, out["test"])


def test_study_drops_distorted_indents(table):
    hv = vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"])
    keep = np.isfinite(hv)
    assert not keep.all()  # the fixture has some distorted indents
    out = hardness_study(table)
    assert np.array_equal(out["hardness"], hv[keep])
    assert np.array_equal(out["features"], table["features"][keep])
    assert np.array_equal(out["specimens"], table["specimen"][keep])


def test_study_model_and_report_use_the_right_rows(table):
    out = hardness_study(table)
    x, y, train, test = out["features"], out["hardness"], out["train"], out["test"]
    pred = Ridge(out["penalty"]).fit(x[train], y[train]).predict(x[test])
    assert out["model"].predict(x[test]) == pytest.approx(pred)
    expected = error_report(y[test], pred, out["specimens"][test])
    for key, value in expected.items():
        assert out["report"][key] == (value if isinstance(value, str) else pytest.approx(value))


def test_study_test_values_do_not_influence_the_fit(table):
    first = hardness_study(table)
    changed = dict(table)
    test_names = first["specimens"][first["test"]]
    rows = np.isin(table["specimen"], test_names)
    for key in ("d1_um", "d2_um"):
        changed[key] = np.where(rows, table[key] * 1.1, table[key])
    second = hardness_study(changed)
    assert second["penalty"] == first["penalty"]
    assert second["model"].predict(first["features"]) == pytest.approx(
        first["model"].predict(first["features"]))


def test_study_baseline_uses_training_mean_only(table):
    out = hardness_study(table)
    y = out["hardness"]
    expected = np.mean(np.abs(y[out["test"]] - y[out["train"]].mean()))
    assert out["report"]["baseline_mae"] == pytest.approx(expected)


def test_study_is_reproducible(table):
    a, b = hardness_study(table, seed=3), hardness_study(table, seed=3)
    assert a["report"] == b["report"]
    assert a["penalty"] == b["penalty"]
