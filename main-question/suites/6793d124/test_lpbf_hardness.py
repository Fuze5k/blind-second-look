import dataclasses

import numpy as np
import pytest

from lpbf_hardness import (
    TI64,
    Process,
    cooling_rate,
    fusion_margin,
    hardness_study,
    melt_pool_size,
    rosenthal_temperature,
    synthetic_indents,
    vickers_hardness,
)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 200, 15)


@pytest.fixture(scope="module")
def table():
    return synthetic_indents()


@pytest.fixture(scope="module")
def study(table):
    return hardness_study(table)


# fusion_margin

def test_fusion_margin_matches_hand_calculation(process):
    t0 = 473.15
    width = np.sqrt(8 * 0.35 * 200 / (np.pi * np.e * 4200 * 750 * (1923 - t0) * 1.0))
    expected = 1 - (100e-6 / width) ** 2 - (30e-6 / (width / 2)) ** 2
    assert fusion_margin(process) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("angle", [0.3, 0.8, 1.2])
def test_fusion_margin_is_zero_on_the_overlap_ellipse(process, angle):
    width, depth = melt_pool_size(process)
    edge = dataclasses.replace(process, hatch=width * np.cos(angle), layer=depth * np.sin(angle))
    assert fusion_margin(edge) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("field", ["hatch", "layer"])
def test_fusion_margin_falls_with_wider_hatch_or_thicker_layer(process, field):
    larger = dataclasses.replace(process, **{field: 2 * getattr(process, field)})
    assert fusion_margin(larger) < fusion_margin(process)


def test_fusion_margin_negative_for_weak_fast_laser():
    weak = Process.from_machine(50, 2000, 150, 60, 20, 15)
    assert fusion_margin(weak) < 0


def test_fusion_margin_t0_defaults_to_preheat_and_hotter_helps(process):
    assert fusion_margin(process) == fusion_margin(process, t0=process.preheat)
    assert fusion_margin(process, t0=process.preheat + 300) > fusion_margin(process)


# cooling_rate

def test_cooling_rate_matches_hand_calculation(process):
    expected = 2 * np.pi * 25 * 1.0 * (1877 - 473.15) ** 2 / (0.35 * 200)
    assert cooling_rate(process) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("temperature, t0", [(1877.0, 473.15), (1200.0, 700.0)])
def test_cooling_rate_agrees_with_temperature_field(process, temperature, t0):
    # On the surface behind the source r = -xi, so T - t0 = AP / (2 pi k r).
    distance = 0.35 * process.power / (2 * np.pi * 25 * (temperature - t0))
    step = distance * 1e-4
    ahead, behind = (
        rosenthal_temperature(-distance + s, 0, 0, process, t0=t0) for s in (step, -step)
    )
    numeric = process.speed * (ahead - behind) / (2 * step)
    assert cooling_rate(process, temperature=temperature, t0=t0) == pytest.approx(numeric, rel=1e-6)


def test_cooling_rate_defaults(process):
    assert cooling_rate(process) == cooling_rate(process, TI64, TI64.solidus, process.preheat)


@pytest.mark.parametrize("temperature", [473.15, 300.0])
def test_cooling_rate_rejects_temperature_not_above_t0(process, temperature):
    with pytest.raises(ValueError):
        cooling_rate(process, temperature=temperature, t0=473.15)


# hardness_study

def test_study_splits_by_specimen(study):
    train, test = study["train"], study["test"]
    every_row = np.sort(np.concatenate([train, test]))
    assert np.array_equal(every_row, np.arange(len(study["hardness"])))
    assert not set(study["specimens"][train]) & set(study["specimens"][test])


def test_study_drops_distorted_indents(table, study):
    hardness = vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"])
    keep = np.isfinite(hardness)
    assert not keep.all()
    assert np.array_equal(study["hardness"], hardness[keep])
    assert np.array_equal(study["specimens"], table["specimen"][keep])
    assert np.array_equal(study["features"], table["features"][keep])


def test_study_reports_errors_on_test_rows(study):
    test = study["test"]
    error = study["model"].predict(study["features"][test]) - study["hardness"][test]
    report = study["report"]
    assert report["mae"] == pytest.approx(np.mean(np.abs(error)))
    assert report["rmse"] == pytest.approx(np.sqrt(np.mean(error ** 2)))
    assert report["bias"] == pytest.approx(np.mean(error))
    assert report["worst_specimen"] in set(study["specimens"][test])


def test_study_baseline_uses_training_mean_on_test_rows(study):
    y, train, test = study["hardness"], study["train"], study["test"]
    expected = np.mean(np.abs(y[test] - y[train].mean()))
    assert study["report"]["baseline_mae"] == pytest.approx(expected)


def test_study_model_and_penalty_ignore_test_hardness(table, study):
    test_names = np.unique(study["specimens"][study["test"]])
    changed = np.isin(table["specimen"], test_names)
    altered = dict(table)
    for name in ("d1_um", "d2_um"):
        altered[name] = np.where(changed, table[name] * 0.8, table[name])
    other = hardness_study(altered)
    assert other["penalty"] == study["penalty"]
    assert np.allclose(other["model"].weights, study["model"].weights)
    assert other["model"].intercept == pytest.approx(study["model"].intercept)


def test_study_is_reproducible(table, study):
    again = hardness_study(table)
    assert again["report"] == study["report"]
    assert np.array_equal(again["test"], study["test"])
