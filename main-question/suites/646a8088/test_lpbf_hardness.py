from dataclasses import replace

import numpy as np
import pytest

from lpbf_hardness import (TI64, Process, cooling_rate, energy_density,
                           rosenthal_temperature, specimen_means)

PROCESS = Process.from_machine(200, 1000, 100, 30, 100, 10)


# specimen_means

def test_means_per_specimen_with_interleaved_rows():
    labels, means = specimen_means([1.0, 10.0, 3.0, 20.0, 5.0], ['a', 'b', 'a', 'b', 'a'])
    assert list(labels) == ['a', 'b']
    np.testing.assert_allclose(means, [3.0, 15.0])


def test_means_stay_paired_with_labels_in_sorted_order():
    # Text labels sort as text: S10 comes before S2.
    labels, means = specimen_means([2.0, 10.0, 1.0], ['S2', 'S10', 'S1'])
    assert dict(zip(labels, means)) == {'S1': 1.0, 'S10': 10.0, 'S2': 2.0}
    assert list(labels) == ['S1', 'S10', 'S2']


def test_means_of_integer_values_are_not_truncated():
    _, means = specimen_means([1, 2], [7, 7])
    np.testing.assert_allclose(means, [1.5])


def test_nan_stays_within_its_own_specimen():
    _, means = specimen_means([np.nan, 2.0, 4.0], ['a', 'b', 'b'])
    assert np.isnan(means[0])
    assert means[1] == pytest.approx(3.0)


def test_means_reject_unequal_lengths():
    with pytest.raises(ValueError):
        specimen_means([1.0, 2.0, 3.0], ['a', 'b'])


# energy_density

def test_energy_density_hand_value():
    # 200 W / (1000 mm/s * 0.1 mm * 0.03 mm) = 66.67 J/mm^3
    assert energy_density(PROCESS) == pytest.approx(200 / (1000 * 0.1 * 0.03))


@pytest.mark.parametrize('field, factor', [('power', 2.0), ('speed', 0.5),
                                           ('hatch', 0.5), ('layer', 0.5)])
def test_energy_density_proportionality(field, factor):
    changed = replace(PROCESS, **{field: getattr(PROCESS, field) * factor})
    assert energy_density(changed) == pytest.approx(2.0 * energy_density(PROCESS))


# cooling_rate

@pytest.mark.parametrize('temperature, t0', [(TI64.solidus, None), (1200.0, 600.0)])
def test_cooling_rate_matches_rosenthal_field(temperature, t0):
    # Directly behind the laser (y = z = 0, xi < 0): T - t0 = A P / (2 pi k r).
    start = PROCESS.preheat if t0 is None else t0
    r = TI64.absorptivity * PROCESS.power / (2 * np.pi * TI64.conductivity * (temperature - start))
    step = r * 1e-4
    behind, here, ahead = (rosenthal_temperature(-r + d, 0, 0, PROCESS, TI64, t0)
                           for d in (-step, 0.0, step))
    assert here == pytest.approx(temperature)
    expected = PROCESS.speed * (ahead - behind) / (2 * step)
    assert cooling_rate(PROCESS, TI64, temperature, t0) == pytest.approx(expected, rel=1e-5)


def test_cooling_rate_defaults_are_solidus_and_preheat():
    assert cooling_rate(PROCESS) == pytest.approx(
        cooling_rate(PROCESS, TI64, TI64.solidus, PROCESS.preheat))


def test_cooling_rate_scaling_with_speed_power_and_temperature_rise():
    base = cooling_rate(PROCESS, temperature=1000.0, t0=500.0)
    assert base > 0
    faster = replace(PROCESS, speed=2 * PROCESS.speed)
    stronger = replace(PROCESS, power=2 * PROCESS.power)
    assert cooling_rate(faster, temperature=1000.0, t0=500.0) == pytest.approx(2 * base)
    assert cooling_rate(stronger, temperature=1000.0, t0=500.0) == pytest.approx(base / 2)
    assert cooling_rate(PROCESS, temperature=1500.0, t0=500.0) == pytest.approx(4 * base)


@pytest.mark.parametrize('temperature', [500.0, 400.0])
def test_cooling_rate_rejects_temperature_not_above_t0(temperature):
    with pytest.raises(ValueError):
        cooling_rate(PROCESS, temperature=temperature, t0=500.0)
