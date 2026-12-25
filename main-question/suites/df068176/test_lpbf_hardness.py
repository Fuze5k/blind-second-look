"""Tests for thermal_features, Process and TI64, checked against INTERFACE.md."""
import dataclasses

import numpy as np
import pytest

from lpbf_hardness import (FEATURE_NAMES, TI64, Material, Process, cooling_rate,
                           energy_density, fusion_margin, layer_start_temperatures,
                           thermal_features)


def make(power=200.0, speed=1000.0, hatch=100.0, layer=30.0, preheat=100.0, layer_time=15.0):
    """A Process from machine units."""
    return Process.from_machine(power, speed, hatch, layer, preheat, layer_time)


def test_from_machine_converts_every_unit():
    p = Process.from_machine(power_w=200, speed_mm_s=1200, hatch_um=100, layer_um=30,
                             preheat_c=200, layer_time_s=12)
    assert dataclasses.astuple(p) == pytest.approx((200, 1.2, 100e-6, 30e-6, 473.15, 12))


def test_process_fields_are_in_documented_order():
    assert [f.name for f in dataclasses.fields(Process)] == [
        'power', 'speed', 'hatch', 'layer', 'preheat', 'layer_time']


def test_process_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make().power = 1.0


def test_ti64_is_a_material_with_plausible_constants():
    assert isinstance(TI64, Material)
    assert 5 < TI64.conductivity < 40
    assert 4000 < TI64.density < 4500
    assert 500 < TI64.heat_capacity < 1000
    assert 1800 < TI64.solidus < TI64.liquidus < 2000
    assert 0 < TI64.absorptivity <= 1


def test_ti64_diffusivity():
    assert TI64.diffusivity == pytest.approx(25.0 / (4200.0 * 750.0))


def test_ti64_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        TI64.absorptivity = 0.5


def test_features_are_four_finite_numbers_matching_names():
    features = thermal_features(make(), 100)
    assert FEATURE_NAMES == ('log10_cooling_rate', 'energy_density',
                             'fusion_margin', 'start_temperature')
    assert features.shape == (4,)
    assert np.all(np.isfinite(features))


def test_energy_density_feature_in_j_per_mm3():
    # 200 W / (1000 mm/s * 0.1 mm * 0.03 mm)
    assert thermal_features(make(), 100)[1] == pytest.approx(200 / 3)


def test_first_layer_rate_and_margin_by_hand():
    features = thermal_features(make(preheat=100), 1)
    t0, absorbed = 373.15, 0.35 * 200
    rate = 2 * np.pi * 25 * 1.0 * (1877 - t0) ** 2 / absorbed
    width = np.sqrt(8 * absorbed / (np.pi * np.e * 4200 * 750 * (1923 - t0) * 1.0))
    margin = 1 - (100e-6 / width) ** 2 - (30e-6 / (width / 2)) ** 2
    assert features[0] == pytest.approx(np.log10(rate))
    assert features[2] == pytest.approx(margin)


def test_start_temperature_is_in_kelvin():
    # INTERFACE.md: "start temperature in K". Layer 1 starts at the preheat.
    assert thermal_features(make(preheat=100), 1)[3] == pytest.approx(373.15)


def test_features_use_start_temperature_of_measured_layer():
    p = make()
    start = layer_start_temperatures(200, p)[-1]
    features = thermal_features(p, 200)
    assert start > p.preheat
    assert features[0] == pytest.approx(np.log10(cooling_rate(p, t0=start)))
    assert features[2] == pytest.approx(fusion_margin(p, t0=start))


def test_heat_build_up_slows_cooling_and_widens_margin():
    low, high = thermal_features(make(), 1), thermal_features(make(), 500)
    assert high[3] > low[3]
    assert high[0] < low[0]
    assert high[2] > low[2]
    assert high[1] == pytest.approx(low[1])


def test_long_layer_time_removes_heat_build_up():
    p = make(layer_time=1e6)
    np.testing.assert_allclose(thermal_features(p, 50), thermal_features(p, 1))


def test_wide_hatch_gives_negative_fusion_margin():
    assert thermal_features(make(hatch=500), 1)[2] < 0


def test_material_argument_is_used():
    stronger = dataclasses.replace(TI64, absorptivity=0.7)
    base, other = thermal_features(make(), 1), thermal_features(make(), 1, stronger)
    assert other[0] == pytest.approx(base[0] - np.log10(2))
    assert other[2] > base[2]
    assert other[1] == pytest.approx(base[1])
