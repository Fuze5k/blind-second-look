import numpy as np
import pytest

from lpbf_hardness import (
    TI64,
    Process,
    cooling_rate,
    error_report,
    hardness_study,
    rosenthal_temperature,
    synthetic_indents,
    vickers_hardness,
)

PROCESS = Process.from_machine(200, 1000, 100, 30, 100, 10)


@pytest.fixture(scope="module")
def table():
    return synthetic_indents(n_specimens=20, n_indents=6, seed=1)


# cooling_rate


@pytest.mark.parametrize("temperature", [1877.0, 1200.0])
def test_cooling_rate_matches_derivative_of_rosenthal_field(temperature):
    t0 = PROCESS.preheat
    # On the centre line behind the source T - T0 = A P / (2 pi k r).
    r = TI64.absorptivity * PROCESS.power / (2 * np.pi * TI64.conductivity * (temperature - t0))
    step = r * 1e-4
    ahead = rosenthal_temperature(-r + step, 0, 0, PROCESS)
    behind = rosenthal_temperature(-r - step, 0, 0, PROCESS)
    numeric = PROCESS.speed * (ahead - behind) / (2 * step)
    assert rosenthal_temperature(-r, 0, 0, PROCESS) == pytest.approx(temperature)
    assert cooling_rate(PROCESS, temperature=temperature) == pytest.approx(numeric, rel=1e-5)


def test_cooling_rate_defaults_are_solidus_and_preheat():
    explicit = cooling_rate(PROCESS, temperature=TI64.solidus, t0=PROCESS.preheat)
    assert cooling_rate(PROCESS) == pytest.approx(explicit)


def test_cooling_rate_scales_with_speed_and_temperature_rise():
    fast = Process.from_machine(200, 2000, 100, 30, 100, 10)
    assert cooling_rate(fast) == pytest.approx(2 * cooling_rate(PROCESS))
    low = cooling_rate(PROCESS, temperature=1000, t0=500)
    high = cooling_rate(PROCESS, temperature=1500, t0=500)
    assert high == pytest.approx(4 * low)


@pytest.mark.parametrize("t0", [TI64.solidus, TI64.solidus + 1])
def test_cooling_rate_rejects_temperature_not_above_t0(t0):
    with pytest.raises(ValueError):
        cooling_rate(PROCESS, t0=t0)


# error_report


def test_error_report_hand_computed_values():
    measured = [300, 310, 320, 330, 340]
    predicted = [302, 306, 326, 330, 331]  # errors 2, -4, 6, 0, -9
    report = error_report(measured, predicted, ["a", "a", "b", "b", "c"])
    assert report["mae"] == pytest.approx(21 / 5)
    assert report["rmse"] == pytest.approx(np.sqrt(137 / 5))
    assert report["bias"] == pytest.approx(-1.0)
    assert report["r2"] == pytest.approx(1 - 137 / 1000)
    # specimen MAEs: 3, 3, 9
    assert report["mae_se"] == pytest.approx(np.std([3, 3, 9], ddof=1) / np.sqrt(3))
    assert report["worst_specimen"] == "c"


def test_error_report_does_not_depend_on_row_order():
    rng = np.random.default_rng(0)
    measured = rng.normal(350, 10, 30)
    predicted = measured + rng.normal(0, 5, 30)
    specimens = np.repeat(["S1", "S2", "S10"], 10)
    order = rng.permutation(30)
    first = error_report(measured, predicted, specimens)
    second = error_report(measured[order], predicted[order], specimens[order])
    assert second.pop("worst_specimen") == first.pop("worst_specimen")
    assert second == pytest.approx(first)


def test_error_report_perfect_prediction():
    report = error_report([300, 310, 320], [300, 310, 320], [1, 2, 3])
    assert report["mae"] == report["rmse"] == report["bias"] == report["mae_se"] == 0
    assert report["r2"] == 1


# hardness_study


def test_study_drops_distorted_indents(table):
    hardness = vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"])
    keep = np.isfinite(hardness)
    assert not keep.all()
    result = hardness_study(table)
    np.testing.assert_allclose(result["hardness"], hardness[keep])
    np.testing.assert_array_equal(result["features"], table["features"][keep])
    np.testing.assert_array_equal(result["specimens"], table["specimen"][keep])


def test_study_split_keeps_specimens_apart(table):
    result = hardness_study(table, test_fraction=0.25)
    train, test, specimens = result["train"], result["test"], result["specimens"]
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(specimens)))
    assert not set(specimens[train]) & set(specimens[test])
    assert len(set(specimens[test])) == 5


def test_study_report_agrees_with_returned_model(table):
    result = hardness_study(table)
    x, y, train, test = (result[k] for k in ("features", "hardness", "train", "test"))
    report = dict(result["report"])
    baseline = report.pop("baseline_mae")
    assert baseline == pytest.approx(np.mean(np.abs(y[test] - y[train].mean())))
    expected = error_report(y[test], result["model"].predict(x[test]), result["specimens"][test])
    assert report == pytest.approx(expected)
    assert result["model"].penalty == result["penalty"]


def test_study_test_specimens_do_not_influence_the_model(table):
    first = hardness_study(table)
    held_out = np.isin(table["specimen"], first["specimens"][first["test"]])
    changed = dict(table)
    changed["features"] = table["features"].copy()
    changed["features"][held_out] *= 3.0
    changed["d1_um"] = np.where(held_out, table["d1_um"] * 1.2, table["d1_um"])
    changed["d2_um"] = np.where(held_out, table["d2_um"] * 1.2, table["d2_um"])
    second = hardness_study(changed)
    assert second["penalty"] == first["penalty"]
    np.testing.assert_allclose(second["model"].weights, first["model"].weights)
    assert second["model"].intercept == pytest.approx(first["model"].intercept)


def test_study_is_reproducible_and_seed_changes_split(table):
    first, again, other = (hardness_study(table, seed=s) for s in (0, 0, 3))
    assert first["report"] == again["report"]
    assert set(first["specimens"][first["test"]]) != set(other["specimens"][other["test"]])


def test_study_beats_baseline_on_synthetic_trend():
    report = hardness_study(synthetic_indents())["report"]
    assert report["mae"] < report["baseline_mae"]
