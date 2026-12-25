import dataclasses
import json

import numpy as np
import pytest

from lpbf_hardness import Process, error_report, vickers_hardness


# vickers_hardness

def test_vickers_hand_value():
    # d = 0.04 mm, F = 0.3 kgf: 1.8544 * 0.3 / 0.0016 = 347.7
    assert vickers_hardness(40.0, 40.0, 0.3) == pytest.approx(347.7)


def test_vickers_uses_mean_diagonal():
    assert vickers_hardness(39.5, 40.5, 0.3) == pytest.approx(347.7)


def test_vickers_scales_with_load_and_diagonal():
    base = vickers_hardness(40.0, 40.0, 0.3)
    assert vickers_hardness(40.0, 40.0, 0.6) == pytest.approx(2 * base)
    assert vickers_hardness(80.0, 80.0, 0.3) == pytest.approx(base / 4)


@pytest.mark.parametrize("d1, d2", [(38.0, 42.0), (42.0, 38.0)])
def test_vickers_distorted_indent_is_nan_in_either_order(d1, d2):
    assert np.isnan(vickers_hardness(d1, d2, 0.3))  # asymmetry 10 %


def test_vickers_asymmetry_limit():
    # (41 - 39) / 40 is exactly 0.05 in floating point: "more than" keeps it
    assert np.isfinite(vickers_hardness(39.0, 41.0, 0.3, max_asymmetry=0.05))
    assert np.isnan(vickers_hardness(38.9, 41.1, 0.3))
    assert np.isfinite(vickers_hardness(38.0, 42.0, 0.3, max_asymmetry=0.11))


def test_vickers_arrays_mark_only_distorted_rows():
    hv = vickers_hardness([40.0, 38.0, 50.0], [40.0, 42.0, 50.0], 0.3)
    assert hv.shape == (3,)
    assert np.isnan(hv[1])
    assert hv[[0, 2]] == pytest.approx([347.7, 222.528])


# Process

def test_from_machine_converts_to_si():
    p = Process.from_machine(200, 1200, 100, 30, 150, 12)
    assert dataclasses.astuple(p) == pytest.approx((200, 1.2, 100e-6, 30e-6, 423.15, 12))


def test_from_machine_keywords():
    p = Process.from_machine(
        layer_time_s=12, preheat_c=0, layer_um=30, hatch_um=100, speed_mm_s=1000, power_w=200
    )
    assert p == Process(200, 1.0, p.hatch, p.layer, 273.15, 12)
    assert (p.hatch, p.layer) == pytest.approx((1e-4, 3e-5))


def test_process_is_frozen():
    p = Process.from_machine(200, 1200, 100, 30, 150, 12)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.power = 300


# error_report

# Specimen B has one indent with error +10; A has three with errors +1, -1, +1.
MEASURED = [300.0, 310.0, 320.0, 350.0]
PREDICTED = [301.0, 309.0, 321.0, 360.0]
SPECIMENS = ["A", "A", "A", "B"]


def test_report_values():
    r = error_report(MEASURED, PREDICTED, SPECIMENS)
    assert set(r) == {"mae", "rmse", "bias", "r2", "mae_se", "worst_specimen"}
    assert r["mae"] == pytest.approx(13 / 4)  # over indents, not specimens
    assert r["rmse"] == pytest.approx(np.sqrt(103 / 4))
    assert r["bias"] == pytest.approx(11 / 4)  # predicted minus measured
    # specimen MAEs 1 and 10: std(ddof=1) = 9 / sqrt(2), divided by sqrt(2)
    assert r["mae_se"] == pytest.approx(4.5)
    assert r["worst_specimen"] == "B"


def test_report_r2_is_squared_correlation_and_ignores_offset():
    # as documented; this is not the coefficient of determination
    measured = np.array([300.0, 310.0, 320.0, 330.0])
    r = error_report(measured, measured + 100.0, [1, 1, 2, 2])
    assert r["r2"] == pytest.approx(1.0)
    assert r["mae"] == pytest.approx(100.0)


def test_report_does_not_depend_on_row_order():
    order = [3, 1, 0, 2]
    a = error_report(MEASURED, PREDICTED, SPECIMENS)
    b = error_report(*(np.array(v)[order] for v in (MEASURED, PREDICTED, SPECIMENS)))
    assert b.pop("worst_specimen") == a.pop("worst_specimen")
    assert b == pytest.approx(a)


def test_report_returns_plain_types_for_integer_labels():
    r = error_report(MEASURED, PREDICTED, [7, 7, 7, 12])
    assert r["worst_specimen"] == "12"
    json.dumps(r)
