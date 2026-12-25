import numpy as np
import pytest

from lpbf_hardness import (
    TI64, Process, error_report, melt_pool_size, rosenthal_temperature, vickers_hardness,
)


def make_process(power=200.0, speed_mm_s=1200.0, preheat_c=100.0):
    return Process.from_machine(power, speed_mm_s, 100, 30, preheat_c, 15)


# vickers_hardness

def test_vickers_hand_computed_value():
    # 1.8544 * 0.3 kgf / (0.040 mm)^2 = 347.7
    assert vickers_hardness(40.0, 40.0, 0.3) == pytest.approx(347.7)


def test_vickers_uses_mean_diagonal():
    assert vickers_hardness(39.5, 40.5, 0.3) == pytest.approx(347.7)


def test_vickers_scales_with_load_and_diagonal():
    base = vickers_hardness(40.0, 40.0, 0.3)
    assert vickers_hardness(40.0, 40.0, 0.6) == pytest.approx(2 * base)
    assert vickers_hardness(80.0, 80.0, 0.3) == pytest.approx(base / 4)


@pytest.mark.parametrize("d1, d2", [(38.0, 42.0), (42.0, 38.0)])
def test_vickers_distorted_indent_is_nan_in_either_order(d1, d2):
    assert np.isnan(vickers_hardness(d1, d2, 0.3))


def test_vickers_max_asymmetry_is_respected():
    # asymmetry of 38 and 42 um is 10 %
    assert np.isfinite(vickers_hardness(38.0, 42.0, 0.3, max_asymmetry=0.11))
    assert np.isnan(vickers_hardness(38.0, 42.0, 0.3, max_asymmetry=0.09))


def test_vickers_arrays_mark_only_distorted_rows():
    result = vickers_hardness([40.0, 38.0, 50.0], [40.0, 42.0, 50.0], 0.3)
    np.testing.assert_allclose(result, [347.7, np.nan, 222.528])


# melt_pool_size

def test_melt_pool_hand_computed_value():
    # sqrt(8*70 W / (pi*e * 4200*750*(1923-373.15) J/m^3 * 1.2 m/s))
    width, depth = melt_pool_size(make_process())
    assert width == pytest.approx(1.0582e-4, rel=1e-3)
    assert depth == pytest.approx(width / 2)


def test_melt_pool_scales_with_power_over_speed():
    base = melt_pool_size(make_process())[0]
    assert melt_pool_size(make_process(power=800.0))[0] == pytest.approx(2 * base)
    assert melt_pool_size(make_process(speed_mm_s=4800.0))[0] == pytest.approx(base / 2)


def test_melt_pool_t0_defaults_to_preheat_and_overrides_it():
    process = make_process()
    assert melt_pool_size(process) == pytest.approx(melt_pool_size(process, t0=process.preheat))
    assert melt_pool_size(process, t0=900.0)[0] > melt_pool_size(process)[0]


def test_melt_pool_edge_agrees_with_rosenthal_field():
    # Width is a fast-scan approximation, so allow 10 % on the temperature rise.
    process = make_process()
    width, _ = melt_pool_size(process)
    xi = np.linspace(-10 * width, width, 20001)
    peak = rosenthal_temperature(xi, width / 2, 0.0, process).max()
    assert peak - process.preheat == pytest.approx(TI64.liquidus - process.preheat, rel=0.1)


# error_report

MEASURED = [300.0, 310.0, 320.0, 330.0]
PREDICTED = [302.0, 308.0, 326.0, 340.0]   # errors +2, -2, +6, +10
SPECIMENS = ["A", "A", "B", "B"]


def test_error_report_basic_metrics():
    report = error_report(MEASURED, PREDICTED, SPECIMENS)
    assert report["mae"] == pytest.approx(5.0)
    assert report["rmse"] == pytest.approx(6.0)
    assert report["bias"] == pytest.approx(4.0)


def test_error_report_specimen_statistics():
    # specimen mae: A = 2, B = 8; standard error = 3
    report = error_report(MEASURED, PREDICTED, SPECIMENS)
    assert report["mae_se"] == pytest.approx(3.0)
    assert report["worst_specimen"] == "B"


def test_error_report_perfect_prediction():
    report = error_report(MEASURED, MEASURED, SPECIMENS)
    assert report["mae"] == report["rmse"] == report["bias"] == 0.0
    assert report["r2"] == pytest.approx(1.0)


def test_error_report_r2_is_coefficient_of_determination():
    # 1 - SS_res/SS_tot = 1 - 144/500
    report = error_report(MEASURED, PREDICTED, SPECIMENS)
    assert report["r2"] == pytest.approx(0.712)


def test_error_report_r2_penalises_constant_offset():
    report = error_report(MEASURED, np.add(MEASURED, 100.0), SPECIMENS)
    assert report["r2"] < 0
