import numpy as np
import pytest

from lpbf_hardness import TI64, Process, melt_pool_size, rosenthal_temperature, split_by_specimen

PROCESS = Process(power=200.0, speed=1.0, hatch=1e-4, layer=3e-5, preheat=400.0, layer_time=10.0)
SPECIMENS = np.repeat([f"S{i}" for i in range(12)], 8)


def isotherm_half_width_and_depth(process, axis):
    """Largest extent of the liquidus isotherm of the full Rosenthal field along y or z."""
    xi = np.linspace(-1.5e-3, 5e-5, 3001)
    across = np.linspace(0.0, 2e-4, 801)
    grid_xi, grid_c = np.meshgrid(xi, across, indexing="ij")
    point = {"y": 0.0, "z": 0.0, axis: grid_c}
    t = rosenthal_temperature(grid_xi, point["y"], point["z"], process)
    return grid_c[t >= TI64.liquidus].max()


# rosenthal_temperature


def test_directly_behind_source_has_no_exponential_decay():
    r = 2e-4
    expected = 400.0 + 0.35 * 200.0 / (2 * np.pi * 25.0 * r)
    assert rosenthal_temperature(-r, 0.0, 0.0, PROCESS) == pytest.approx(expected)


def test_value_beside_source():
    r = 5e-5
    a = 25.0 / (4200.0 * 750.0)
    expected = 400.0 + 70.0 / (2 * np.pi * 25.0 * r) * np.exp(-1.0 * r / (2 * a))
    assert rosenthal_temperature(0.0, r, 0.0, PROCESS) == pytest.approx(expected)


def test_symmetric_across_track_and_between_y_and_z():
    t = rosenthal_temperature(-1e-4, 3e-5, 2e-5, PROCESS)
    assert rosenthal_temperature(-1e-4, -3e-5, 2e-5, PROCESS) == pytest.approx(t)
    assert rosenthal_temperature(-1e-4, 2e-5, 3e-5, PROCESS) == pytest.approx(t)


def test_hotter_behind_than_ahead():
    assert rosenthal_temperature(-1e-4, 0, 0, PROCESS) > rosenthal_temperature(1e-4, 0, 0, PROCESS)


def test_explicit_t0_shifts_field_including_zero():
    base = rosenthal_temperature(-1e-4, 0, 0, PROCESS)
    assert rosenthal_temperature(-1e-4, 0, 0, PROCESS, t0=0.0) == pytest.approx(base - 400.0)


def test_source_point_is_finite_and_arrays_broadcast():
    t = rosenthal_temperature(np.array([0.0, -1e-4, -1.0]), 0.0, 0.0, PROCESS)
    assert t.shape == (3,)
    assert np.all(np.isfinite(t))
    assert t[2] == pytest.approx(400.0, abs=0.5)


# melt_pool_size


def test_melt_pool_value():
    heat = 4200.0 * 750.0 * (1923.0 - 400.0)
    expected = np.sqrt(8 * 70.0 / (np.pi * np.e * heat * 1.0))
    width, depth = melt_pool_size(PROCESS)
    assert width == pytest.approx(expected)
    assert depth == pytest.approx(expected / 2)


def test_melt_pool_scales_with_power_over_speed():
    fast = Process(800.0, 4.0, 1e-4, 3e-5, 400.0, 10.0)
    strong = Process(800.0, 1.0, 1e-4, 3e-5, 400.0, 10.0)
    assert melt_pool_size(fast)[0] == pytest.approx(melt_pool_size(PROCESS)[0])
    assert melt_pool_size(strong)[0] == pytest.approx(2 * melt_pool_size(PROCESS)[0])


def test_melt_pool_grows_with_t0_and_default_is_preheat():
    assert melt_pool_size(PROCESS, t0=900.0)[0] > melt_pool_size(PROCESS)[0]
    assert melt_pool_size(PROCESS, t0=400.0) == pytest.approx(melt_pool_size(PROCESS))


@pytest.mark.parametrize("axis", ["y", "z"])
def test_melt_pool_agrees_with_full_rosenthal_field_when_fast(axis):
    fast = Process(800.0, 4.0, 1e-4, 3e-5, 400.0, 10.0)
    width, depth = melt_pool_size(fast)
    expected = width / 2 if axis == "y" else depth
    assert isotherm_half_width_and_depth(fast, axis) == pytest.approx(expected, rel=0.05)


# split_by_specimen


def test_split_is_a_partition_of_rows():
    train, test = split_by_specimen(SPECIMENS, 0.25, seed=1)
    assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(len(SPECIMENS)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_keeps_each_specimen_on_one_side(seed):
    train, test = split_by_specimen(SPECIMENS, 0.25, seed)
    shared = set(SPECIMENS[train]) & set(SPECIMENS[test])
    assert not shared, f"{len(shared)} specimens are in both train and test"


def test_split_is_reproducible_and_depends_on_seed():
    first = split_by_specimen(SPECIMENS, seed=3)[1]
    assert np.array_equal(first, split_by_specimen(SPECIMENS, seed=3)[1])
    assert not np.array_equal(first, split_by_specimen(SPECIMENS, seed=4)[1])


def test_split_tiny_fraction_still_gives_a_test_set():
    train, test = split_by_specimen(SPECIMENS, 0.001)
    assert len(test) >= 1 and len(train) >= 1
