"""Tests for vickers_hardness, energy_density and hardness_study."""

import numpy as np
import pytest

from lpbf_hardness import (
    Process,
    energy_density,
    hardness_study,
    synthetic_indents,
    vickers_hardness,
)


def test_vickers_known_value():
    # d = 0.040 mm, F = 0.3 kgf: HV = 1.8544 * 0.3 / 0.0016
    assert vickers_hardness(40.0, 40.0, 0.3) == pytest.approx(347.7)


def test_vickers_uses_mean_diagonal():
    assert vickers_hardness(39.5, 40.5, 0.3) == pytest.approx(347.7)


@pytest.mark.parametrize("d1, d2", [(38.0, 42.0), (42.0, 38.0)])
def test_vickers_distorted_indent_is_nan(d1, d2):
    assert np.isnan(vickers_hardness(d1, d2, 0.3))


def test_vickers_asymmetry_limit_is_relative_and_adjustable():
    # difference / mean = 2 / 40 = 0.05
    assert np.isfinite(vickers_hardness(39.0, 41.0, 0.3, max_asymmetry=0.051))
    assert np.isnan(vickers_hardness(39.0, 41.0, 0.3, max_asymmetry=0.049))


def test_vickers_arrays():
    result = vickers_hardness([40.0, 30.0], [40.0, 50.0], 0.3)
    assert result[0] == pytest.approx(347.7)
    assert np.isnan(result[1])


def test_energy_density_typical_ti64_settings():
    # 280 W / (1200 mm/s * 0.1 mm * 0.03 mm) = 77.8 J/mm^3
    process = Process.from_machine(280, 1200, 100, 30, 200, 10)
    assert energy_density(process) == pytest.approx(280 / (1200 * 0.1 * 0.03))


def test_energy_density_scaling():
    base = energy_density(Process.from_machine(200, 1000, 100, 30, 200, 10))
    assert energy_density(Process.from_machine(400, 1000, 100, 30, 200, 10)) == pytest.approx(2 * base)
    for args in [(200, 2000, 100, 30), (200, 1000, 200, 30), (200, 1000, 100, 60)]:
        assert energy_density(Process.from_machine(*args, 200, 10)) == pytest.approx(base / 2)


@pytest.fixture(scope="module")
def table():
    return synthetic_indents()


@pytest.fixture(scope="module")
def study(table):
    return hardness_study(table)


def test_study_drops_only_distorted_indents(table, study):
    hardness = vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"])
    keep = np.isfinite(hardness)
    assert 0 < keep.sum() < keep.size
    np.testing.assert_allclose(study["hardness"], hardness[keep])
    np.testing.assert_array_equal(study["specimens"], table["specimen"][keep])
    np.testing.assert_allclose(study["features"], table["features"][keep])


def test_study_split_is_by_specimen(study):
    train, test, specimens = study["train"], study["test"], study["specimens"]
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(specimens)))
    assert not set(specimens[train]) & set(specimens[test])
    assert len(set(specimens[test])) == round(0.25 * len(set(specimens)))


def test_study_test_data_does_not_influence_model(table, study):
    keep = np.isfinite(vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"]))
    rows = np.flatnonzero(keep)[study["test"]]
    changed = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in table.items()}
    # Smaller indents (much harder) and shifted features, on test rows only.
    changed["d1_um"][rows] *= 0.7
    changed["d2_um"][rows] *= 0.7
    changed["features"][rows] += 3.0
    other = hardness_study(changed)
    assert other["penalty"] == study["penalty"]
    assert other["model"].intercept == pytest.approx(study["model"].intercept)
    np.testing.assert_allclose(other["model"].weights, study["model"].weights)


def test_study_report_matches_model(study):
    x, y, test, train = study["features"], study["hardness"], study["test"], study["train"]
    error = study["model"].predict(x[test]) - y[test]
    report = study["report"]
    assert report["mae"] == pytest.approx(np.mean(np.abs(error)))
    assert report["rmse"] == pytest.approx(np.sqrt(np.mean(error**2)))
    assert report["bias"] == pytest.approx(error.mean())
    assert report["baseline_mae"] == pytest.approx(np.mean(np.abs(y[test] - y[train].mean())))
    assert report["worst_specimen"] in study["specimens"][test]


def test_study_beats_baseline_on_synthetic_trend(study):
    assert study["report"]["mae"] < study["report"]["baseline_mae"]


def test_study_is_reproducible(table, study):
    again = hardness_study(table)
    np.testing.assert_array_equal(again["test"], study["test"])
    assert again["report"] == study["report"]
