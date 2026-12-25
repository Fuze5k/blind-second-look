import dataclasses

import numpy as np
import pytest

from lpbf_hardness import (
    FEATURE_NAMES, TI64, Process, cooling_rate, energy_density, fusion_margin,
    layer_start_temperatures, rosenthal_temperature, thermal_features,
)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 100, 15)


def expected_rate(p, temperature, t0):
    return (2 * np.pi * TI64.conductivity * p.speed * (temperature - t0) ** 2
            / (TI64.absorptivity * p.power))


def test_cooling_rate_defaults_to_solidus_and_preheat(process):
    assert cooling_rate(process) == pytest.approx(
        expected_rate(process, TI64.solidus, process.preheat))


@pytest.mark.parametrize("t0", [300.0, 600.0, 1200.0])
def test_cooling_rate_uses_given_t0(process, t0):
    assert cooling_rate(process, t0=t0) == pytest.approx(
        expected_rate(process, TI64.solidus, t0))


def test_cooling_rate_matches_rosenthal_field(process):
    """Independent check: differentiate the temperature field on the track."""
    t0, target = 700.0, TI64.solidus
    r = TI64.absorptivity * process.power / (2 * np.pi * TI64.conductivity * (target - t0))
    h = r * 1e-4
    ahead, behind = (rosenthal_temperature(x, 0, 0, process, t0=t0) for x in (-r + h, -r - h))
    numeric = process.speed * (ahead - behind) / (2 * h)
    assert cooling_rate(process, t0=t0) == pytest.approx(numeric, rel=1e-5)


@pytest.mark.parametrize("temperature", [500.0, 400.0])
def test_cooling_rate_rejects_temperature_not_above_t0(process, temperature):
    with pytest.raises(ValueError):
        cooling_rate(process, temperature=temperature, t0=500.0)


def test_first_layer_starts_at_preheat(process):
    np.testing.assert_allclose(layer_start_temperatures(1, process), [process.preheat])


def test_second_and_third_layer_by_hand(process):
    p = process
    q = TI64.absorptivity * p.power / (p.hatch * p.speed)
    excess = [0.0]
    for i in (1, 2):
        h = i * p.layer
        tau = 4 * h ** 2 / (np.pi ** 2 * TI64.diffusivity)
        rise = q / (TI64.density * TI64.heat_capacity * h)
        excess.append((excess[-1] + rise) * np.exp(-p.layer_time / tau))
    np.testing.assert_allclose(layer_start_temperatures(3, p), p.preheat + np.array(excess))


def test_layer_temperatures_shape_prefix_and_floor(process):
    long = layer_start_temperatures(200, process)
    assert long.shape == (200,)
    assert np.all(long >= process.preheat)
    np.testing.assert_allclose(layer_start_temperatures(50, process), long[:50])


def test_longer_layer_time_gives_cooler_part(process):
    slow = dataclasses.replace(process, layer_time=60.0)
    assert layer_start_temperatures(300, slow)[-1] < layer_start_temperatures(300, process)[-1]


def test_very_long_layer_time_returns_to_preheat(process):
    rested = dataclasses.replace(process, layer_time=1e9)
    np.testing.assert_allclose(layer_start_temperatures(100, rested), process.preheat)


def test_features_order_and_values(process):
    start = layer_start_temperatures(400, process)[-1]
    features = thermal_features(process, 400)
    assert features.shape == (len(FEATURE_NAMES),)
    assert features[1] == pytest.approx(energy_density(process))
    assert features[1] == pytest.approx(200 / (1000 * 0.1 * 0.03))
    assert features[2] == pytest.approx(fusion_margin(process, t0=start))
    assert features[3] == pytest.approx(start)


def test_features_cooling_rate_uses_layer_start_temperature(process):
    start = layer_start_temperatures(400, process)[-1]
    assert start > process.preheat + 1  # otherwise the test says nothing
    assert thermal_features(process, 400)[0] == pytest.approx(
        np.log10(expected_rate(process, TI64.solidus, start)), rel=1e-9)
