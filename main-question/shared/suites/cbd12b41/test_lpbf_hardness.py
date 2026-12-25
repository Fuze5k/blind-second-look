"""Tests for layer_start_temperatures, thermal_features and specimen_means."""

from dataclasses import replace

import numpy as np
import pytest

from lpbf_hardness import (
    FEATURE_NAMES,
    TI64,
    Process,
    layer_start_temperatures,
    specimen_means,
    thermal_features,
)

PROCESS = Process.from_machine(200, 1000, 100, 30, 150, 10)


def heat_per_area(process):
    """Absorbed J per m^2 of one scanned layer."""
    return TI64.absorptivity * process.power / (process.hatch * process.speed)


# layer_start_temperatures


def test_one_value_per_layer_and_first_at_preheat():
    t = layer_start_temperatures(50, PROCESS)
    assert t.shape == (50,)
    assert t[0] == pytest.approx(PROCESS.preheat)
    assert np.all(np.isfinite(t))
    assert np.all(t >= PROCESS.preheat)


def test_earlier_layers_do_not_depend_on_build_height():
    np.testing.assert_allclose(
        layer_start_temperatures(200, PROCESS)[:40], layer_start_temperatures(40, PROCESS)
    )


def test_very_long_pause_returns_to_preheat():
    t = layer_start_temperatures(20, replace(PROCESS, layer_time=1e6))
    np.testing.assert_allclose(t, PROCESS.preheat)


def test_longer_pause_gives_cooler_part():
    short = layer_start_temperatures(500, replace(PROCESS, layer_time=5.0))
    long = layer_start_temperatures(500, replace(PROCESS, layer_time=30.0))
    # Low layers cool completely in both cases, so they are equal there.
    assert np.all(long <= short)
    assert long[-1] < short[-1]


def test_excess_is_proportional_to_laser_power():
    one = layer_start_temperatures(100, PROCESS) - PROCESS.preheat
    two = layer_start_temperatures(100, replace(PROCESS, power=2 * PROCESS.power))
    np.testing.assert_allclose(two - PROCESS.preheat, 2 * one)


def test_second_layer_decays_with_slowest_mode_of_column():
    # Column held at the plate temperature below, insulated on top: the slowest
    # conduction mode is cos(pi z / 2H), so tau = 4 H^2 / (pi^2 a).
    process = replace(PROCESS, layer_time=1e-4)
    height = process.layer
    heating = heat_per_area(process) / (TI64.density * TI64.heat_capacity * height)
    tau = 4 * height**2 / (np.pi**2 * TI64.diffusivity)
    excess = layer_start_temperatures(2, process)[1] - process.preheat
    assert excess == pytest.approx(heating * np.exp(-process.layer_time / tau))


@pytest.mark.parametrize("n_layers", [2, 3, 100])
def test_part_holds_no_more_heat_than_was_put_in(n_layers):
    # No pause, so nothing has drained into the plate: the stored heat can at most
    # equal the heat of the layers scanned so far.
    process = replace(PROCESS, layer_time=0.0)
    built = n_layers - 1
    excess = layer_start_temperatures(n_layers, process)[-1] - process.preheat
    stored = TI64.density * TI64.heat_capacity * built * process.layer * excess
    assert stored <= built * heat_per_area(process) * (1 + 1e-9)


# thermal_features


@pytest.mark.parametrize("layer", [1, 2, 300])
def test_features_match_formulas_at_layer_start_temperature(layer):
    start = layer_start_temperatures(layer, PROCESS)[-1]
    q = TI64.absorptivity * PROCESS.power
    rate = 2 * np.pi * TI64.conductivity * PROCESS.speed * (TI64.solidus - start) ** 2 / q
    heat = TI64.density * TI64.heat_capacity * (TI64.liquidus - start)
    width = np.sqrt(8 * q / (np.pi * np.e * heat * PROCESS.speed))
    margin = 1 - (PROCESS.hatch / width) ** 2 - (PROCESS.layer / (width / 2)) ** 2
    energy = 200 / (1000 * 0.1 * 0.03)  # J/mm^3 from shop units

    features = thermal_features(PROCESS, layer)

    assert features.shape == (len(FEATURE_NAMES),)
    np.testing.assert_allclose(features, [np.log10(rate), energy, margin, start])


def test_features_use_the_given_material():
    other = replace(TI64, conductivity=12.0)
    features = thermal_features(PROCESS, 100, other)
    assert features[3] == pytest.approx(layer_start_temperatures(100, PROCESS, other)[-1])
    assert not np.allclose(features, thermal_features(PROCESS, 100))


def test_part_hotter_than_solidus_is_rejected():
    hot = replace(PROCESS, preheat=TI64.solidus + 1)
    with pytest.raises(ValueError):
        thermal_features(hot, 1)


# specimen_means


def test_means_of_unordered_unequal_groups():
    labels, means = specimen_means([4, 10, 6, 1, 8], ["b", "a", "b", "c", "b"])
    assert list(labels) == ["a", "b", "c"]
    np.testing.assert_allclose(means, [10.0, 6.0, 1.0])


def test_labels_sort_as_text_and_stay_paired_with_means():
    labels, means = specimen_means([2.0, 10.0, 1.0], ["S2", "S10", "S1"])
    assert list(labels) == ["S1", "S10", "S2"]
    np.testing.assert_allclose(means, [1.0, 10.0, 2.0])


def test_nan_indent_makes_only_its_specimen_nan():
    _, means = specimen_means([np.nan, 300.0, 400.0], ["a", "a", "b"])
    assert np.isnan(means[0])
    assert means[1] == pytest.approx(400.0)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        specimen_means([1.0, 2.0], ["a", "b", "c"])
