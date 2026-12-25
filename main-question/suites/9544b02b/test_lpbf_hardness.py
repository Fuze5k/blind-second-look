"""Tests for TI64, melt_pool_size and specimen_means."""
import numpy as np
import pytest

from lpbf_hardness import (TI64, Material, Process, melt_pool_size,
                           rosenthal_temperature, specimen_means)


@pytest.fixture
def process():
    return Process.from_machine(280, 1200, 100, 30, 200, 10)


# TI64: expected ranges are handbook values for Ti-6Al-4V

def test_ti64_density_is_that_of_ti6al4v():
    # about 4430 kg/m^3 at room temperature, lower when hot
    assert 4100 <= TI64.density <= 4500


def test_ti64_melting_range():
    assert TI64.solidus == pytest.approx(1877, abs=15)
    assert TI64.liquidus == pytest.approx(1923, abs=15)
    assert TI64.solidus < TI64.liquidus


def test_ti64_thermal_and_optical_constants_are_plausible():
    # conductivity and heat capacity span room temperature to melting
    assert 6 <= TI64.conductivity <= 35
    assert 520 <= TI64.heat_capacity <= 900
    assert 0.2 <= TI64.absorptivity <= 0.8


def test_diffusivity_is_k_over_rho_c():
    material = Material(20.0, 4000.0, 500.0, 1800.0, 1900.0, 0.4)
    assert material.diffusivity == pytest.approx(1e-5)


# melt_pool_size

def test_melt_pool_matches_hand_calculation():
    material = Material(20.0, 4000.0, 500.0, 1800.0, 1900.0, 0.5)
    process = Process(power=200, speed=1.0, hatch=1e-4, layer=3e-5,
                      preheat=400, layer_time=10)
    # absorbed 100 W, volumetric heat to liquidus 3e9 J/m^3
    expected = np.sqrt(800 / (np.pi * np.e * 3e9))
    width, depth = melt_pool_size(process, material)
    assert width == pytest.approx(expected)
    assert depth == pytest.approx(expected / 2)


def test_melt_pool_is_in_metres_and_of_lpbf_size(process):
    width, depth = melt_pool_size(process)
    assert 50e-6 < width < 400e-6
    assert 20e-6 < depth < 200e-6


def test_melt_pool_scales_with_sqrt_of_power_over_speed(process):
    base = melt_pool_size(process)[0]
    more_power = Process(4 * process.power, process.speed, process.hatch,
                         process.layer, process.preheat, process.layer_time)
    faster = Process(process.power, 4 * process.speed, process.hatch,
                     process.layer, process.preheat, process.layer_time)
    assert melt_pool_size(more_power)[0] == pytest.approx(2 * base)
    assert melt_pool_size(faster)[0] == pytest.approx(base / 2)


def test_t0_defaults_to_preheat_and_can_be_overridden(process):
    assert melt_pool_size(process) == melt_pool_size(process, t0=process.preheat)
    assert melt_pool_size(process, t0=900)[0] > melt_pool_size(process)[0]


def test_melt_pool_agrees_with_rosenthal_isotherm():
    """At high speed the closed form tends to the exact liquidus isotherm."""
    process = Process.from_machine(280, 3000, 100, 30, 200, 10)
    width, depth = melt_pool_size(process)
    xi = np.linspace(-20 * width, width, 4001)

    def hottest(y):
        return rosenthal_temperature(xi, y, 0.0, process).max()

    low, high = 0.05 * width, 2 * width
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if hottest(mid) > TI64.liquidus else (low, mid)
    assert 2 * low == pytest.approx(width, rel=0.1)
    assert low == pytest.approx(depth, rel=0.1)


# specimen_means

def test_means_of_interleaved_specimens():
    labels, means = specimen_means([1, 10, 3, 20, 5], ['a', 'b', 'a', 'b', 'a'])
    assert list(labels) == ['a', 'b']
    assert means == pytest.approx([3, 15])


def test_labels_are_sorted_and_means_stay_aligned():
    labels, means = specimen_means([2.0, 10.0, 1.0], ['S2', 'S10', 'S1'])
    assert list(labels) == ['S1', 'S10', 'S2']
    assert means == pytest.approx([1, 10, 2])


def test_numeric_labels_with_gaps():
    labels, means = specimen_means([4.0, 6.0, 8.0], [70, 3, 70])
    assert list(labels) == [3, 70]
    assert means == pytest.approx([6, 6])


def test_nan_affects_only_its_own_specimen():
    _, means = specimen_means([np.nan, 2.0, 4.0], ['a', 'b', 'b'])
    assert np.isnan(means[0])
    assert means[1] == pytest.approx(3)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        specimen_means([1.0, 2.0], ['a', 'a', 'b'])
