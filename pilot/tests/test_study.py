"""The whole chain on synthetic data."""

import runpy

import numpy as np
import pytest
from pytest import approx

import lpbf_hardness as lh


@pytest.fixture(scope="module")
def table():
    return lh.synthetic_indents()


@pytest.fixture(scope="module")
def study(table):
    return lh.hardness_study(table)


def test_study_drops_exactly_the_distorted_indents(table, study):
    hardness = lh.vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"])
    keep = ~np.isnan(hardness)
    assert 0 < keep.sum() < len(keep)
    assert study["hardness"] == approx(hardness[keep])
    assert np.array_equal(study["features"], table["features"][keep])
    assert np.array_equal(study["specimens"], table["specimen"][keep])


def test_study_tests_on_specimens_the_model_has_not_seen(study):
    train, test, specimens = study["train"], study["test"], study["specimens"]
    assert not set(specimens[train]) & set(specimens[test])
    assert sorted([*train, *test]) == list(range(len(specimens)))


def test_study_report_describes_the_test_rows(study):
    x, y, train, test = (study[k] for k in ("features", "hardness", "train", "test"))
    report = dict(study["report"])
    # The baseline knows the training mean only.
    assert report.pop("baseline_mae") == approx(np.abs(y[test] - y[train].mean()).mean())
    predicted = study["model"].predict(x[test])
    assert report == approx(lh.error_report(y[test], predicted, study["specimens"][test]))


@pytest.mark.parametrize("seed", range(4))
def test_model_and_penalty_do_not_depend_on_the_test_specimens(seed):
    table = lh.synthetic_indents(seed=seed)
    before = lh.hardness_study(table, seed=seed)
    in_test = np.isin(table["specimen"], before["specimens"][before["test"]])
    changed = dict(table)
    # Stretching both diagonals alike changes the hardness but not which indents are distorted.
    factor = np.where(in_test, np.random.default_rng(seed).uniform(0.5, 2, len(in_test)), 1.0)
    changed["d1_um"], changed["d2_um"] = table["d1_um"] * factor, table["d2_um"] * factor
    changed["features"] = np.where(in_test[:, None], table["features"] * 3, table["features"])
    after = lh.hardness_study(changed, seed=seed)

    assert after["report"]["mae"] != approx(before["report"]["mae"])
    assert after["penalty"] == before["penalty"] == before["model"].penalty
    x = table["features"]
    assert after["model"].predict(x) == approx(before["model"].predict(x))


def test_study_passes_on_the_test_fraction_and_the_seed(table, study):
    half = lh.hardness_study(table, test_fraction=0.5)
    assert len(np.unique(half["specimens"][half["test"]])) == 15
    assert not np.array_equal(lh.hardness_study(table, seed=1)["test"], study["test"])


def test_model_beats_the_baseline_on_average():
    reports = [lh.hardness_study(lh.synthetic_indents(seed=s), seed=s)["report"] for s in range(6)]
    assert np.mean([r["mae"] for r in reports]) < 0.8 * np.mean([r["baseline_mae"] for r in reports])


def test_script_says_that_the_data_are_synthetic(capsys):
    runpy.run_path(lh.__file__, run_name="__main__")
    output = capsys.readouterr().out
    assert output.startswith("Synthetic data, not measurements.")
    assert "baseline_mae" in output
