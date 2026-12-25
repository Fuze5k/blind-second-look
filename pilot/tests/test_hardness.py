"""Vickers hardness and the synthetic indent table."""

import numpy as np
import pytest
from pytest import approx

import lpbf_hardness as lh


def test_vickers_hardness_matches_hand_calculation():
    # 1.8544 * 0.3 / 0.04^2 and 1.8544 * 1 / 0.1^2
    assert lh.vickers_hardness(40, 40, 0.3) == approx(347.7)
    assert lh.vickers_hardness(100, 100, 1.0) == approx(185.44)


def test_vickers_hardness_uses_the_mean_diagonal():
    assert lh.vickers_hardness(39.5, 40.5, 0.3) == approx(347.7)
    assert lh.vickers_hardness(40.5, 39.5, 0.3) == approx(347.7)


@pytest.mark.parametrize(
    ("d1", "d2", "distorted"),
    [
        (97.5, 102.5, False),  # exactly 5 % of the mean is still accepted
        (100, 105.1, False),  # 4.97 % of the mean, though 5.1 % of the shorter diagonal
        (100, 105.2, True),  # 5.07 % of the mean, though 4.9 % of the longer diagonal
        (105.2, 100, True),
    ],
)
def test_asymmetry_limit_is_relative_to_the_mean_diagonal(d1, d2, distorted):
    assert np.isnan(lh.vickers_hardness(d1, d2, 0.3)) == distorted


def test_asymmetry_limit_can_be_changed():
    assert np.isnan(lh.vickers_hardness(100, 103, 0.3, max_asymmetry=0.02))
    assert np.isfinite(lh.vickers_hardness(100, 110, 0.3, max_asymmetry=0.2))


def test_vickers_hardness_marks_only_the_distorted_rows():
    hardness = lh.vickers_hardness([40, 40, 100], [40, 50, 100], 1.0)
    assert hardness == approx([1159.0, np.nan, 185.44], nan_ok=True)


# --- Synthetic table ---


def test_synthetic_table_layout():
    table = lh.synthetic_indents(n_specimens=5, n_indents=3)
    assert list(table["specimen"]) == [f"S{s}" for s in range(1, 6) for _ in range(3)]
    assert table["features"].shape == (15, len(lh.FEATURE_NAMES))
    assert table["d1_um"].shape == table["d2_um"].shape == (15,)
    assert table["load_kgf"] == 0.3
    by_specimen = table["features"].reshape(5, 3, -1)
    assert np.all(by_specimen == by_specimen[:, :1])  # one set of features per specimen
    assert len(np.unique(by_specimen[:, 0, 0])) == 5


def test_synthetic_table_depends_only_on_the_seed():
    first, again, other = (lh.synthetic_indents(4, 3, seed=s) for s in (1, 1, 2))
    for name in ("specimen", "features", "d1_um", "d2_um"):
        assert np.array_equal(first[name], again[name])
    assert not np.array_equal(first["d1_um"], other["d1_um"])


def test_synthetic_table_has_about_one_distorted_indent_in_twenty():
    table = lh.synthetic_indents(n_specimens=100, n_indents=40)
    pair = np.array([table["d1_um"], table["d2_um"]])
    stretch = pair.max(axis=0) / pair.min(axis=0) - 1
    distorted = stretch > 0.04
    assert distorted.mean() == approx(0.05, abs=0.015)
    assert stretch[distorted].min() >= 0.06 - 1e-9
    assert stretch[distorted].max() <= 0.15 + 1e-9
    assert stretch[~distorted].max() <= 0.02 + 1e-9
    # Either diagonal can be the longer one, and the hardness function finds the same rows.
    assert (table["d1_um"] > table["d2_um"]).mean() == approx(0.5, abs=0.05)
    hardness = lh.vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"])
    assert np.array_equal(np.isnan(hardness), distorted)


def test_synthetic_hardness_rises_with_speed_over_power():
    table = lh.synthetic_indents(n_specimens=100)
    hardness = lh.vickers_hardness(table["d1_um"], table["d2_um"], table["load_kgf"], 1.0)
    # Hatch and layer are fixed, so speed / power is one over the energy density.
    speed_over_power = 1 / table["features"][:, lh.FEATURE_NAMES.index("energy_density")]
    assert np.corrcoef(np.log(speed_over_power), hardness)[0, 1] > 0.6
