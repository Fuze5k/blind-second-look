import dataclasses

import numpy as np
import pytest

from lpbf_hardness import TI64, Material, Process, error_report

# Unequal specimen sizes: mean over indents differs from mean over specimens.
MEASURED = [300.0, 310.0, 320.0, 330.0, 340.0, 350.0]
PREDICTED = [302.0, 306.0, 326.0, 331.0, 339.0, 341.0]  # errors +2 -4 +6 +1 -1 -9
SPECIMENS = ["B", "B", "B", "A", "A", "C"]  # specimen MAE: A 1, B 4, C 9


def report():
    return error_report(MEASURED, PREDICTED, SPECIMENS)


def test_report_keys_and_types():
    r = report()
    assert set(r) == {"mae", "rmse", "bias", "r2", "mae_se", "worst_specimen"}
    assert all(type(r[k]) is float for k in r if k != "worst_specimen")
    assert type(r["worst_specimen"]) is str


def test_pooled_errors_are_over_indents():
    r = report()
    assert r["mae"] == pytest.approx(23 / 6)
    assert r["rmse"] == pytest.approx(np.sqrt(139 / 6))
    assert r["bias"] == pytest.approx(-5 / 6)  # predicted minus measured


def test_r2_uses_spread_of_measured():
    assert report()["r2"] == pytest.approx(1 - 139 / 1750)


def test_mae_se_is_between_specimens():
    expected = np.std([1.0, 4.0, 9.0], ddof=1) / np.sqrt(3)
    assert report()["mae_se"] == pytest.approx(expected)


def test_worst_specimen_is_largest_mae():
    assert report()["worst_specimen"] == "C"


def test_report_does_not_depend_on_row_order():
    order = [5, 2, 0, 4, 1, 3]
    shuffled = error_report(*([v[i] for i in order] for v in (MEASURED, PREDICTED, SPECIMENS)))
    expected = report()
    assert shuffled.pop("worst_specimen") == expected.pop("worst_specimen")
    assert shuffled == pytest.approx(expected)


def test_perfect_prediction():
    r = error_report(MEASURED, MEASURED, SPECIMENS)
    assert (r["mae"], r["rmse"], r["bias"], r["mae_se"], r["r2"]) == (0, 0, 0, 0, 1)


def test_integer_specimen_labels():
    r = error_report(MEASURED, PREDICTED, [2, 2, 2, 10, 10, 7])
    assert r["worst_specimen"] == "7"


def test_ti64_melting_range_and_absorptivity():
    assert isinstance(TI64, Material)
    assert 1850 < TI64.solidus < TI64.liquidus < 1950
    assert 0 < TI64.absorptivity <= 1


def test_ti64_density_is_that_of_ti6al4v():
    # Handbook: about 4430 kg/m^3 at room temperature, lower when hot.
    assert 3900 <= TI64.density <= 4500


def test_ti64_diffusivity():
    expected = TI64.conductivity / (TI64.density * TI64.heat_capacity)
    assert TI64.diffusivity == pytest.approx(expected)


def test_from_machine_converts_units():
    p = Process.from_machine(200, 1200, 100, 30, 200, 12)
    assert dataclasses.astuple(p) == pytest.approx((200, 1.2, 100e-6, 30e-6, 473.15, 12))


def test_from_machine_keywords():
    p = Process.from_machine(
        layer_time_s=9, preheat_c=0, layer_um=60, hatch_um=80, speed_mm_s=500, power_w=150
    )
    assert p == Process(150, 500 * 1e-3, 80 * 1e-6, 60 * 1e-6, 273.15, 9)


def test_process_is_frozen():
    p = Process(200, 1.2, 1e-4, 3e-5, 473.15, 12)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.power = 100
