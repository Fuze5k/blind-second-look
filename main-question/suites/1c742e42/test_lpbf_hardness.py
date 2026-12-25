import dataclasses

import numpy as np
import pytest

from lpbf_hardness import (
    FEATURE_NAMES,
    TI64,
    Process,
    split_by_specimen,
    thermal_features,
)

# Several indents per specimen, unequal counts, rows of one specimen not adjacent.
SPECIMENS = np.random.default_rng(1).permutation(
    np.repeat([f"S{i}" for i in range(12)], [3, 4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8])
)
SEEDS = range(10)


def make_process(**changes):
    settings = dict(power_w=200, speed_mm_s=1000, hatch_um=100, layer_um=30,
                    preheat_c=100, layer_time_s=15)
    return Process.from_machine(**(settings | changes))


def features(process, layer):
    return dict(zip(FEATURE_NAMES, thermal_features(process, layer)))


# split_by_specimen

def test_split_uses_every_row_exactly_once():
    for seed in SEEDS:
        train, test = split_by_specimen(SPECIMENS, 0.25, seed)
        assert len(train) and len(test)
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(SPECIMENS)))


def test_split_never_puts_one_specimen_on_both_sides():
    for seed in SEEDS:
        train, test = split_by_specimen(SPECIMENS, 0.25, seed)
        assert set(SPECIMENS[train]).isdisjoint(SPECIMENS[test])


@pytest.mark.parametrize("fraction, expected", [(0.25, 3), (0.5, 6)])
def test_split_test_fraction_counts_specimens(fraction, expected):
    _, test = split_by_specimen(SPECIMENS, fraction, seed=0)
    assert len(set(SPECIMENS[test])) == expected


def test_split_small_fraction_still_holds_out_one_specimen():
    train, test = split_by_specimen(SPECIMENS, 0.01, seed=0)
    assert len(set(SPECIMENS[test])) == 1
    assert len(train)


def test_split_is_reproducible_and_seed_dependent():
    first = split_by_specimen(SPECIMENS, seed=3)
    again = split_by_specimen(SPECIMENS, seed=3)
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
    assert len({tuple(split_by_specimen(SPECIMENS, seed=s)[1]) for s in SEEDS}) > 1


# TI64

def test_ti64_constants_are_physically_plausible():
    assert 5 <= TI64.conductivity <= 35
    assert 3900 <= TI64.density <= 4500
    assert 500 <= TI64.heat_capacity <= 900
    assert 1850 <= TI64.solidus < TI64.liquidus <= 1950
    assert 0 < TI64.absorptivity <= 1


def test_ti64_diffusivity():
    assert TI64.diffusivity == pytest.approx(25.0 / (4200.0 * 750.0))


def test_ti64_cannot_be_changed_by_accident():
    with pytest.raises(dataclasses.FrozenInstanceError):
        TI64.absorptivity = 0.5


# thermal_features

def test_features_first_layer_match_hand_calculation():
    got = features(make_process(), 1)
    start = 373.15
    absorbed = 0.35 * 200
    rate = 2 * np.pi * 25 * 1.0 * (1877 - start) ** 2 / absorbed
    width = np.sqrt(8 * absorbed / (np.pi * np.e * 4200 * 750 * (1923 - start) * 1.0))
    margin = 1 - (100e-6 / width) ** 2 - (30e-6 / (width / 2)) ** 2
    assert got["start_temperature"] == pytest.approx(start)
    assert got["log10_cooling_rate"] == pytest.approx(np.log10(rate))
    assert got["energy_density"] == pytest.approx(200 / (1000 * 0.1 * 0.03))
    assert got["fusion_margin"] == pytest.approx(margin)


def test_features_second_layer_start_temperature():
    height = 30e-6
    heating = 0.35 * 200 / (100e-6 * 1.0) / (4200 * 750 * height)
    tau = 4 * height ** 2 / (np.pi ** 2 * TI64.diffusivity)
    # A short pause, so that the first layer has not cooled off completely.
    got = features(make_process(layer_time_s=0.001), 2)
    assert got["start_temperature"] == pytest.approx(373.15 + heating * np.exp(-0.001 / tau))


def test_features_heat_buildup_changes_features_consistently():
    process = make_process()
    low, high = features(process, 1), features(process, 500)
    assert high["start_temperature"] > low["start_temperature"]
    assert high["log10_cooling_rate"] < low["log10_cooling_rate"]
    assert high["fusion_margin"] > low["fusion_margin"]
    assert high["energy_density"] == low["energy_density"]


def test_features_use_the_material_given():
    other = dataclasses.replace(TI64, absorptivity=0.7)
    base = thermal_features(make_process(), 1)
    changed = thermal_features(make_process(), 1, other)
    assert changed[0] == pytest.approx(base[0] - np.log10(2))
    assert changed[2] > base[2]


def test_features_refuse_a_part_hotter_than_solidus():
    with pytest.raises(ValueError):
        thermal_features(make_process(preheat_c=1700), 1)
