import numpy as np
import pytest

from lpbf_hardness import (
    FEATURE_NAMES, TI64, Process, cooling_rate, error_report, fusion_margin,
    layer_start_temperatures, rosenthal_temperature, thermal_features,
)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 150, 15)


# error_report

def test_error_report_hand_computed():
    # errors (predicted - measured): +2, -4, +6, +8
    report = error_report([300, 310, 320, 330], [302, 306, 326, 338], ['a', 'a', 'b', 'b'])
    assert report['mae'] == pytest.approx(5.0)
    assert report['rmse'] == pytest.approx(np.sqrt(30.0))
    assert report['bias'] == pytest.approx(3.0)
    assert report['r2'] == pytest.approx(1 - 120 / 500)
    # specimen MAEs 3 and 7: sample std sqrt(8), divided by sqrt(2)
    assert report['mae_se'] == pytest.approx(2.0)
    assert report['worst_specimen'] == 'b'


def test_error_report_worst_specimen_uses_absolute_error():
    # a: errors cancel but are large; b: small one-sided errors
    report = error_report([300, 300, 310, 310], [320, 280, 315, 315], ['a', 'a', 'b', 'b'])
    assert report['worst_specimen'] == 'a'


def test_error_report_does_not_depend_on_row_order():
    measured = np.array([300.0, 310, 320, 330, 340])
    predicted = np.array([301.0, 315, 317, 330, 349])
    specimens = np.array(['a', 'b', 'a', 'c', 'b'])
    order = [4, 2, 0, 3, 1]
    first = error_report(measured, predicted, specimens)
    second = error_report(measured[order], predicted[order], specimens[order])
    assert first['worst_specimen'] == second['worst_specimen']
    for key in ('mae', 'rmse', 'bias', 'r2', 'mae_se'):
        assert first[key] == pytest.approx(second[key])


def test_error_report_predicting_the_mean_gives_zero_r2():
    report = error_report([300, 320, 340], [320, 320, 320], ['a', 'b', 'c'])
    assert report['r2'] == pytest.approx(0.0)
    assert report['bias'] == pytest.approx(0.0)


# rosenthal_temperature

def test_rosenthal_hand_computed_point_beside_the_source(process):
    # xi = 0, r = y = 100 um
    alpha = 25.0 / (4200.0 * 750.0)
    rise = 0.35 * 200 / (2 * np.pi * 25.0 * 1e-4) * np.exp(-1.0 * 1e-4 / (2 * alpha))
    assert rosenthal_temperature(0.0, 1e-4, 0.0, process) == pytest.approx(423.15 + rise)


def test_rosenthal_centreline_behind_has_no_exponential_decay(process):
    xi = 5e-4
    expected = process.preheat + 0.35 * 200 / (2 * np.pi * 25.0 * xi)
    assert rosenthal_temperature(-xi, 0.0, 0.0, process) == pytest.approx(expected)


def test_rosenthal_symmetry_and_front_back(process):
    point = rosenthal_temperature(1e-5, 4e-5, 3e-5, process)
    assert rosenthal_temperature(1e-5, -4e-5, 3e-5, process) == pytest.approx(point)
    assert rosenthal_temperature(1e-5, 3e-5, 4e-5, process) == pytest.approx(point)
    assert rosenthal_temperature(-1e-4, 0, 0, process) > rosenthal_temperature(1e-4, 0, 0, process)


def test_rosenthal_t0_shifts_the_field(process):
    base = rosenthal_temperature(-1e-4, 2e-5, 0, process)
    shifted = rosenthal_temperature(-1e-4, 2e-5, 0, process, t0=process.preheat + 100)
    assert shifted - base == pytest.approx(100.0)


def test_rosenthal_arrays_and_source_point_are_finite(process):
    result = rosenthal_temperature(np.array([0.0, -1e-4, -1e-3]), 0.0, 0.0, process)
    assert result.shape == (3,)
    assert np.all(np.isfinite(result))
    assert result[0] > result[1] > result[2] > process.preheat


def test_rosenthal_agrees_with_cooling_rate(process):
    # where the centreline reaches the solidus, v * dT/dxi equals cooling_rate
    xi = -0.35 * 200 / (2 * np.pi * 25.0 * (TI64.solidus - process.preheat))
    step = abs(xi) * 1e-5
    slope = (rosenthal_temperature(xi + step, 0, 0, process)
             - rosenthal_temperature(xi - step, 0, 0, process)) / (2 * step)
    assert process.speed * slope == pytest.approx(cooling_rate(process), rel=1e-6)


# thermal_features

def test_thermal_features_first_layer(process):
    features = thermal_features(process, 1)
    assert features.shape == (len(FEATURE_NAMES),)
    named = dict(zip(FEATURE_NAMES, features))
    assert named['energy_density'] == pytest.approx(200 / (1000 * 0.1 * 0.03))
    assert named['start_temperature'] == pytest.approx(423.15)
    assert named['fusion_margin'] == pytest.approx(fusion_margin(process))


def test_thermal_features_cooling_rate_is_log10(process):
    rate = 2 * np.pi * 25.0 * 1.0 * (1877.0 - 423.15) ** 2 / (0.35 * 200)
    assert thermal_features(process, 1)[0] == pytest.approx(np.log10(rate))


def test_thermal_features_uses_start_temperature_of_measured_layer(process):
    features = thermal_features(process, 200)
    start = layer_start_temperatures(200, process)[-1]
    assert start > process.preheat
    assert features[3] == pytest.approx(start)
    assert features[2] == pytest.approx(fusion_margin(process, t0=start))
    assert features[2] > thermal_features(process, 1)[2]
    assert features[0] < thermal_features(process, 1)[0]
