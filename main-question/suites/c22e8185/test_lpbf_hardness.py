import numpy as np
import pytest

from lpbf_hardness import (TI64, Process, fusion_margin, melt_pool_size,
                           rosenthal_temperature, specimen_means)


def make_process(power=200.0, speed=1.0, hatch=100e-6, layer=30e-6, preheat=373.15):
    return Process(power=power, speed=speed, hatch=hatch, layer=layer,
                   preheat=preheat, layer_time=15.0)


def as_dict(result):
    labels, means = result
    assert len(labels) == len(means)
    return dict(zip(labels.tolist(), means.tolist()))


# melt_pool_size

def test_melt_pool_size_hand_value():
    # A P = 70 W; rho c (Tl - T0) = 4200*750*(1923-373.15) J/m^3
    expected = np.sqrt(8 * 70.0 / (np.pi * np.e * 4200 * 750 * 1549.85 * 1.0))
    width, depth = melt_pool_size(make_process(), TI64)
    assert width == pytest.approx(expected)
    assert depth == pytest.approx(expected / 2)
    assert 50e-6 < width < 300e-6  # metres


def test_melt_pool_size_matches_rosenthal_liquidus_isotherm():
    # Independent check at high speed: widest and deepest liquidus point
    process = make_process(speed=1.5)
    xi = -np.linspace(0, 1.5e-3, 3001)[:, None]
    across = np.linspace(1e-6, 150e-6, 600)[None, :]
    wide = rosenthal_temperature(xi, across, 0.0, process) >= TI64.liquidus
    deep = rosenthal_temperature(xi, 0.0, across, process) >= TI64.liquidus
    width, depth = melt_pool_size(process)
    assert width == pytest.approx(2 * across[0][wide.any(axis=0)].max(), rel=0.05)
    assert depth == pytest.approx(across[0][deep.any(axis=0)].max(), rel=0.05)


def test_melt_pool_size_scales_with_power_and_speed():
    base = melt_pool_size(make_process())[0]
    assert melt_pool_size(make_process(power=800.0))[0] == pytest.approx(2 * base)
    assert melt_pool_size(make_process(speed=4.0))[0] == pytest.approx(base / 2)


def test_melt_pool_size_t0_defaults_to_preheat_and_can_be_overridden():
    process = make_process()
    assert melt_pool_size(process) == melt_pool_size(process, t0=process.preheat)
    assert melt_pool_size(process, t0=900.0)[0] > melt_pool_size(process)[0]


def test_melt_pool_size_explicit_zero_t0_is_used():
    process = make_process()
    assert melt_pool_size(process, t0=0.0)[0] < melt_pool_size(process)[0]


# fusion_margin

def test_fusion_margin_matches_overlap_criterion():
    process = make_process()
    width, depth = melt_pool_size(process)
    expected = 1 - (100e-6 / width) ** 2 - (30e-6 / depth) ** 2
    assert fusion_margin(process) == pytest.approx(expected)


@pytest.mark.parametrize('scale, expected', [(0.99, 0.0199), (1.0, 0.0), (1.01, -0.0201)])
def test_fusion_margin_sign_at_the_boundary(scale, expected):
    width, depth = melt_pool_size(make_process())
    process = make_process(hatch=0.6 * width * scale, layer=0.8 * depth * scale)
    assert fusion_margin(process) == pytest.approx(expected, abs=1e-12)


def test_fusion_margin_passes_t0_through():
    process = make_process()
    assert fusion_margin(process, t0=900.0) > fusion_margin(process)


def test_fusion_margin_wider_hatch_lowers_margin():
    assert fusion_margin(make_process(hatch=150e-6)) < fusion_margin(make_process())


# specimen_means

def test_specimen_means_sorted_labels():
    result = specimen_means([1.0, 3.0, 10.0, 20.0], ['a', 'a', 'b', 'b'])
    assert as_dict(result) == {'a': 2.0, 'b': 15.0}


def test_specimen_means_unsorted_labels_keep_their_own_mean():
    result = specimen_means([10.0, 20.0, 1.0, 3.0], ['b', 'b', 'a', 'a'])
    assert as_dict(result) == {'a': 2.0, 'b': 15.0}


def test_specimen_means_numbered_specimens():
    names = ['S1', 'S2', 'S10']  # alphabetical order differs from this one
    result = specimen_means([100.0, 200.0, 300.0], names)
    assert as_dict(result) == {'S1': 100.0, 'S2': 200.0, 'S10': 300.0}


def test_specimen_means_interleaved_rows():
    result = specimen_means([1.0, 10.0, 3.0, 30.0], [1, 2, 1, 2])
    assert as_dict(result) == {1: 2.0, 2: 20.0}
