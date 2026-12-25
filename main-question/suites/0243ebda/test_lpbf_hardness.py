from dataclasses import replace

import numpy as np
import pytest

from lpbf_hardness import (TI64, Process, cooling_rate, layer_start_temperatures,
                           rosenthal_temperature, specimen_means)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 200, 15)


def heating_per_layer(p):
    """Temperature rise (K) if one layer's absorbed heat stays in that layer."""
    per_area = TI64.absorptivity * p.power / (p.hatch * p.speed)
    return per_area / (TI64.density * TI64.heat_capacity * p.layer)


# cooling_rate

def test_cooling_rate_hand_value(process):
    expected = 2 * np.pi * 25.0 * 1.0 * (1877.0 - 473.15) ** 2 / (0.35 * 200)
    assert cooling_rate(process) == pytest.approx(expected)


def test_cooling_rate_matches_rosenthal_field(process):
    # On the surface centre line behind the laser, cooling rate = speed * dT/dxi.
    absorbed = TI64.absorptivity * process.power
    xi = -absorbed / (2 * np.pi * TI64.conductivity * (TI64.solidus - process.preheat))
    h = abs(xi) * 1e-4
    ahead = rosenthal_temperature(xi + h, 0, 0, process)
    behind = rosenthal_temperature(xi - h, 0, 0, process)
    assert rosenthal_temperature(xi, 0, 0, process) == pytest.approx(TI64.solidus)
    assert cooling_rate(process) == pytest.approx(
        process.speed * (ahead - behind) / (2 * h), rel=1e-6)


def test_cooling_rate_explicit_temperature_and_t0(process):
    base = cooling_rate(process, temperature=1000.0, t0=500.0)
    assert cooling_rate(process, temperature=1500.0, t0=500.0) == pytest.approx(4 * base)


def test_cooling_rate_t0_zero_is_not_replaced_by_preheat(process):
    cold = replace(process, preheat=0.0)
    assert cooling_rate(process, t0=0.0) == pytest.approx(cooling_rate(cold))


@pytest.mark.parametrize("t0", [1877.0, 2000.0])
def test_cooling_rate_rejects_t0_at_or_above_temperature(process, t0):
    with pytest.raises(ValueError):
        cooling_rate(process, t0=t0)


# layer_start_temperatures

def test_first_layers(process):
    temps = layer_start_temperatures(2, process)
    tau = process.layer ** 2 / (np.pi ** 2 * TI64.diffusivity)
    assert temps[0] == process.preheat
    assert temps[1] == pytest.approx(
        process.preheat + heating_per_layer(process) * np.exp(-process.layer_time / tau))


def test_shorter_build_is_prefix_of_longer(process):
    long = layer_start_temperatures(500, process)
    assert long.shape == (500,)
    np.testing.assert_allclose(layer_start_temperatures(100, process), long[:100])


def test_zero_power_stays_at_preheat(process):
    temps = layer_start_temperatures(50, replace(process, power=0.0))
    np.testing.assert_allclose(temps, process.preheat)


def test_longer_layer_time_is_cooler(process):
    short = layer_start_temperatures(500, replace(process, layer_time=8.0))
    long = layer_start_temperatures(500, replace(process, layer_time=25.0))
    assert np.all(long[1:] <= short[1:])
    assert long[-1] < short[-1]


@pytest.mark.parametrize("n_layers", [2, 10, 500])
def test_no_cooling_does_not_create_energy(process, n_layers):
    # With no time to lose heat, n layers of heat sit in n layers of metal,
    # so the rise cannot exceed that of a single layer.
    temps = layer_start_temperatures(n_layers, replace(process, layer_time=0.0))
    assert temps[-1] - process.preheat <= heating_per_layer(process) * (1 + 1e-9)


# specimen_means

def test_means_of_interleaved_unequal_groups():
    labels, means = specimen_means([1, 10, 2, 20, 6], ["b", "a", "b", "a", "b"])
    assert list(labels) == ["a", "b"]
    np.testing.assert_allclose(means, [15.0, 3.0])


def test_labels_sorted_as_text_and_means_stay_aligned():
    labels, means = specimen_means([2.0, 10.0, 1.0], ["S2", "S10", "S1"])
    assert dict(zip(labels, means)) == {"S1": 1.0, "S2": 2.0, "S10": 10.0}
    assert list(labels) == ["S1", "S10", "S2"]


def test_means_reject_length_mismatch():
    with pytest.raises(ValueError):
        specimen_means([1.0, 2.0, 3.0], ["a", "b"])
