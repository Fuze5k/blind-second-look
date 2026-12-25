import numpy as np
import pytest

from lpbf_hardness import TI64, Process, layer_start_temperatures, rosenthal_temperature


@pytest.fixture
def process():
    return Process.from_machine(200, 1000, 100, 30, 200, 10)


def with_(process, **changes):
    return Process(**(process.__dict__ | changes))


# TI64


def test_ti64_values_are_plausible_in_si_units():
    assert 5 < TI64.conductivity < 35
    assert 3900 < TI64.density < 4500
    assert 500 < TI64.heat_capacity < 1000
    assert 1800 < TI64.solidus < TI64.liquidus < 2000
    assert 0 < TI64.absorptivity <= 1


def test_ti64_diffusivity():
    assert TI64.diffusivity == pytest.approx(25.0 / (4200.0 * 750.0))


# rosenthal_temperature


def test_rosenthal_behind_source_on_centre_line(process):
    # there R + xi = 0, so the exponential is 1
    r = 200e-6
    expected = process.preheat + 0.35 * 200 / (2 * np.pi * 25.0 * r)
    assert rosenthal_temperature(-r, 0, 0, process) == pytest.approx(expected)


def test_rosenthal_ahead_of_source(process):
    r = 50e-6
    rise = 0.35 * 200 / (2 * np.pi * 25.0 * r) * np.exp(-1.0 * r / TI64.diffusivity)
    assert rosenthal_temperature(r, 0, 0, process) - process.preheat == pytest.approx(rise)


@pytest.mark.parametrize("point", [(-100e-6, 40e-6, 30e-6), (20e-6, 30e-6, 50e-6)])
def test_rosenthal_solves_moving_heat_equation(process, point):
    # a * laplacian(T) + v * dT/dxi = 0 away from the source
    h = 1e-7
    p = np.array(point)
    t = lambda q: rosenthal_temperature(*q, process) - process.preheat
    steps = np.eye(3) * h
    second = [(t(p + s) - 2 * t(p) + t(p - s)) / h**2 for s in steps]
    advection = process.speed * (t(p + steps[0]) - t(p - steps[0])) / (2 * h)
    scale = abs(advection) + TI64.diffusivity * sum(map(abs, second))
    assert abs(TI64.diffusivity * sum(second) + advection) < 1e-3 * scale


def test_rosenthal_heat_through_small_hemisphere_is_absorbed_power(process):
    r, h = 1.2e-6, 1e-9  # just outside R_MIN
    flux = -TI64.conductivity * (
        rosenthal_temperature(0, 0, r + h, process) - rosenthal_temperature(0, 0, r - h, process)
    ) / (2 * h)
    assert flux * 2 * np.pi * r**2 == pytest.approx(0.35 * 200, rel=1e-2)


def test_rosenthal_symmetry_arrays_and_source_point(process):
    y = np.array([-40e-6, 0.0, 40e-6])
    t = rosenthal_temperature(0.0, y, 0.0, process)
    assert t.shape == (3,)
    assert t[0] == pytest.approx(t[2])
    assert np.isfinite(t).all()
    assert t[1] == pytest.approx(float(rosenthal_temperature(1e-6, 0, 0, process)), rel=0.1)


def test_rosenthal_t0_shifts_field(process):
    point = (-100e-6, 20e-6, 10e-6)
    difference = rosenthal_temperature(*point, process, t0=900.0) - rosenthal_temperature(*point, process)
    assert difference == pytest.approx(900.0 - process.preheat)


# layer_start_temperatures


def test_layers_shape_and_first_layer(process):
    quick = with_(process, layer_time=0.1)  # short pause, so heat visibly builds up
    t = layer_start_temperatures(500, quick)
    assert t.shape == (500,)
    assert t[0] == process.preheat
    # thin columns cool completely, so low layers may equal the preheat exactly
    assert (t >= process.preheat).all()
    assert t[-1] > process.preheat


def test_second_layer_by_hand(process):
    height = process.layer
    heating = 0.35 * 200 / (100e-6 * 1.0) / (4200 * 750 * height)
    tau = 4 * height**2 / (np.pi**2 * TI64.diffusivity)
    short = with_(process, layer_time=tau)
    assert layer_start_temperatures(2, short)[1] - short.preheat == pytest.approx(heating / np.e)


def test_layers_do_not_depend_on_later_layers(process):
    np.testing.assert_allclose(
        layer_start_temperatures(20, process), layer_start_temperatures(100, process)[:20]
    )


def test_layers_long_pause_returns_to_preheat(process):
    t = layer_start_temperatures(30, with_(process, layer_time=1e6))
    np.testing.assert_allclose(t, process.preheat)


def test_layers_longer_pause_is_cooler_and_rise_scales_with_power(process):
    process = with_(process, layer_time=1.0)
    base = layer_start_temperatures(500, process) - process.preheat
    slow = layer_start_temperatures(500, with_(process, layer_time=2.0)) - process.preheat
    double = layer_start_temperatures(500, with_(process, power=400.0)) - process.preheat
    assert (slow[1:] <= base[1:]).all()
    assert slow[-1] < base[-1]
    np.testing.assert_allclose(double, 2 * base, atol=1e-9)  # K, rounding


@pytest.mark.parametrize("n", [2, 3, 10, 200])
def test_layers_conserve_energy_without_cooling(process, n):
    # With no time to lose heat, the column holds exactly what was put in.
    instant = with_(process, layer_time=0.0)
    scanned = n - 1
    put_in = scanned * 0.35 * instant.power / (instant.hatch * instant.speed)  # J/m^2
    rise = layer_start_temperatures(n, instant)[-1] - instant.preheat
    stored = TI64.density * TI64.heat_capacity * scanned * instant.layer * rise
    assert stored == pytest.approx(put_in)
