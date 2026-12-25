import numpy as np
import pytest

import lpbf_hardness as lh
from lpbf_hardness import (TI64, Process, hardness_study, layer_start_temperatures,
                           rosenthal_temperature, synthetic_indents)


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 150, 15)


@pytest.fixture(scope='module')
def table():
    return synthetic_indents()


def absorbed(p):
    return TI64.absorptivity * p.power


# rosenthal_temperature

def test_rosenthal_on_centreline_behind_laser_is_pure_conduction(process):
    # Moving point source: T - t0 = Q / (2 pi k r) exactly on the trailing centreline.
    r = np.array([1e-4, 3e-4, 1e-3])
    expected = process.preheat + absorbed(process) / (2 * np.pi * TI64.conductivity * r)
    np.testing.assert_allclose(rosenthal_temperature(-r, 0, 0, process), expected)


def test_rosenthal_is_hotter_behind_than_ahead(process):
    behind = rosenthal_temperature(-2e-4, 0, 0, process)
    ahead = rosenthal_temperature(2e-4, 0, 0, process)
    assert behind > ahead


def test_rosenthal_side_point_value(process):
    # At xi = 0 the direction of travel does not enter.
    r = 1e-4
    decay = np.exp(-process.speed * r / (2 * TI64.diffusivity))
    expected = 500 + absorbed(process) / (2 * np.pi * TI64.conductivity * r) * decay
    assert rosenthal_temperature(0, r, 0, process, t0=500) == pytest.approx(expected)


def test_rosenthal_symmetric_broadcasts_and_finite_at_source(process):
    y = np.array([-1e-4, 0.0, 1e-4])
    t = rosenthal_temperature(0, y, 0, process)
    assert t.shape == y.shape
    assert np.all(np.isfinite(t))
    assert t[0] == pytest.approx(t[2])
    assert t[2] == pytest.approx(rosenthal_temperature(0, 0, 1e-4, process))


def test_rosenthal_trailing_cooling_matches_cooling_rate(process):
    # Differentiate the field in time at the solidus and compare with cooling_rate.
    r = absorbed(process) / (2 * np.pi * TI64.conductivity * (TI64.solidus - process.preheat))
    h = r * 1e-4
    ahead, behind = rosenthal_temperature(np.array([-r + h, -r - h]), 0, 0, process)
    rate = process.speed * (ahead - behind) / (2 * h)
    assert rate == pytest.approx(lh.cooling_rate(process), rel=1e-4)


# layer_start_temperatures

def test_first_layers_match_hand_calculation(process):
    t = layer_start_temperatures(2, process)
    q = absorbed(process) / (process.hatch * process.speed)
    heating = q / (TI64.density * TI64.heat_capacity * process.layer)
    tau = 4 * process.layer ** 2 / (np.pi ** 2 * TI64.diffusivity)
    assert t[0] == process.preheat
    assert t[1] == pytest.approx(process.preheat + heating * np.exp(-process.layer_time / tau))


def test_layer_temperatures_length_and_above_preheat(process):
    t = layer_start_temperatures(300, process)
    assert t.shape == (300,)
    assert np.all(np.isfinite(t))
    assert np.all(t >= process.preheat)


def test_long_pause_returns_to_preheat():
    p = Process.from_machine(200, 1000, 100, 30, 150, 1e7)
    np.testing.assert_allclose(layer_start_temperatures(100, p), p.preheat)


@pytest.mark.parametrize('layer_time', [0.0, 1.0])
def test_part_never_holds_more_heat_than_the_laser_put_in(layer_time):
    # After i layers the part has at most i * q of heat per area over a height i * layer,
    # so its mean temperature rise cannot exceed q / (rho c layer).
    p = Process.from_machine(200, 1000, 100, 30, 150, layer_time)
    q = absorbed(p) / (p.hatch * p.speed)
    limit = q / (TI64.density * TI64.heat_capacity * p.layer)
    excess = layer_start_temperatures(500, p) - p.preheat
    assert excess.max() <= limit * (1 + 1e-9)


def test_shorter_pause_means_hotter_part():
    short = Process.from_machine(200, 1000, 100, 30, 150, 8)
    long = Process.from_machine(200, 1000, 100, 30, 150, 25)
    assert np.all(layer_start_temperatures(200, short)[1:] >= layer_start_temperatures(200, long)[1:])


# hardness_study

def test_split_keeps_specimens_apart(table):
    out = hardness_study(table)
    train, test = out['train'], out['test']
    assert not set(out['specimens'][train]) & set(out['specimens'][test])
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(out['hardness'])))


def test_distorted_indents_are_dropped(table):
    out = hardness_study(table)
    valid = np.isfinite(lh.vickers_hardness(table['d1_um'], table['d2_um'], table['load_kgf']))
    assert 0 < valid.sum() < len(valid)
    assert len(out['hardness']) == len(out['features']) == len(out['specimens']) == valid.sum()
    assert np.all(np.isfinite(out['hardness']))


def test_test_hardness_does_not_influence_the_fit(table):
    first = hardness_study(table)
    valid = np.isfinite(lh.vickers_hardness(table['d1_um'], table['d2_um'], table['load_kgf']))
    rows = np.flatnonzero(valid)[first['test']]
    changed = dict(table, d1_um=table['d1_um'].copy(), d2_um=table['d2_um'].copy())
    changed['d1_um'][rows] *= 0.8
    changed['d2_um'][rows] *= 0.8
    second = hardness_study(changed)
    assert second['penalty'] == first['penalty']
    np.testing.assert_allclose(second['model'].weights, first['model'].weights)
    assert second['model'].intercept == pytest.approx(first['model'].intercept)


def test_report_matches_returned_model(table):
    out = hardness_study(table)
    train, test = out['train'], out['test']
    error = out['model'].predict(out['features'][test]) - out['hardness'][test]
    assert out['report']['mae'] == pytest.approx(np.mean(np.abs(error)))
    assert out['report']['baseline_mae'] == pytest.approx(
        np.mean(np.abs(out['hardness'][test] - out['hardness'][train].mean())))


def test_study_is_reproducible_and_beats_baseline(table):
    a, b = hardness_study(table, seed=3), hardness_study(table, seed=3)
    assert a['report'] == b['report']
    assert a['report']['mae'] < a['report']['baseline_mae']
