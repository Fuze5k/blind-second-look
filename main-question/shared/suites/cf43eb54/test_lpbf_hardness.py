import dataclasses

import numpy as np
import pytest

from lpbf_hardness import Process, error_report, vickers_hardness

# Standard Vickers factor for F in kgf, d in mm: 2 sin(136 deg / 2) = 1.8544
HV_KGF = 2.0 * np.sin(np.radians(68.0))


@pytest.mark.parametrize("d_um, load", [(40.0, 0.3), (50.0, 0.5), (400.0, 30.0)])
def test_vickers_matches_definition(d_um, load):
    expected = HV_KGF * load / (d_um * 1e-3) ** 2
    assert vickers_hardness(d_um, d_um, load) == pytest.approx(expected, rel=1e-3)


def test_vickers_uses_mean_diagonal_and_is_symmetric():
    assert vickers_hardness(39.5, 40.5, 0.3) == pytest.approx(vickers_hardness(40, 40, 0.3))
    assert vickers_hardness(39.5, 40.5, 0.3) == pytest.approx(vickers_hardness(40.5, 39.5, 0.3))


def test_vickers_scales_with_load_and_diagonal():
    base = vickers_hardness(40, 40, 0.3)
    assert vickers_hardness(40, 40, 0.6) == pytest.approx(2 * base)
    assert vickers_hardness(80, 80, 0.3) == pytest.approx(base / 4)


def test_vickers_distorted_indents_are_nan_elementwise():
    hv = vickers_hardness([40, 40, 44], [40, 44, 40], 0.3)
    assert np.isfinite(hv[0])
    assert np.isnan(hv[1:]).all()


def test_vickers_asymmetry_limit():
    # difference / mean = 2 / 40 = 0.05 for 39 and 41
    assert np.isfinite(vickers_hardness(39.01, 40.99, 0.3))
    assert np.isnan(vickers_hardness(38.9, 41.1, 0.3))
    assert np.isfinite(vickers_hardness(38.9, 41.1, 0.3, max_asymmetry=0.1))


def test_error_report_values():
    # errors: +2, -4, +6, +8
    report = error_report([300, 310, 320, 330], [302, 306, 326, 338], ["a", "a", "b", "b"])
    assert report["mae"] == pytest.approx(5.0)
    assert report["rmse"] == pytest.approx(np.sqrt(30.0))
    assert report["bias"] == pytest.approx(3.0)
    assert report["r2"] == pytest.approx(1 - 120 / 500)
    # specimen MAEs 3 and 7
    assert report["mae_se"] == pytest.approx(2.0)
    assert report["worst_specimen"] == "b"


def test_error_report_unequal_unordered_specimens():
    # MAEs: z = 1 (three indents), a = 5 (one indent)
    report = error_report([1, 2, 3, 4], [2, -3, 4, 5], ["z", "a", "z", "z"])
    assert report["mae"] == pytest.approx(2.0)
    assert report["mae_se"] == pytest.approx(2.0)
    assert report["worst_specimen"] == "a"


def test_error_report_perfect_prediction():
    report = error_report([300, 320], [300, 320], [1, 2])
    assert (report["mae"], report["rmse"], report["bias"], report["mae_se"]) == (0, 0, 0, 0)
    assert report["r2"] == 1.0
    assert isinstance(report["worst_specimen"], str)


def test_error_report_predicting_the_mean_gives_zero_r2():
    report = error_report([1, 2, 3], [2, 2, 2], ["a", "b", "c"])
    assert report["r2"] == pytest.approx(0.0)


def test_process_from_machine_converts_units():
    p = Process.from_machine(200, 1200, 100, 30, 200, 15)
    assert dataclasses.astuple(p) == pytest.approx((200, 1.2, 100e-6, 30e-6, 473.15, 15))


def test_process_is_immutable():
    p = Process.from_machine(200, 1200, 100, 30, 200, 15)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.power = 100
