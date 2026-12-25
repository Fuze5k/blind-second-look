import dataclasses

import numpy as np
import pytest

import lpbf_hardness as lh
from lpbf_hardness import Process, choose_penalty, vickers_hardness


# --- Process -----------------------------------------------------------------

def test_from_machine_converts_shop_units_to_si():
    p = Process.from_machine(200, 1200, 100, 30, 200, 12)
    assert dataclasses.astuple(p) == pytest.approx((200, 1.2, 100e-6, 30e-6, 473.15, 12))


def test_from_machine_keywords_match_interface():
    p = Process.from_machine(
        power_w=150, speed_mm_s=800, hatch_um=80, layer_um=40, preheat_c=0, layer_time_s=9
    )
    assert p == Process(150, 800 * 1e-3, 80 * 1e-6, 40 * 1e-6, 273.15, 9)


def test_process_is_immutable():
    p = Process(200, 1.2, 1e-4, 3e-5, 473.15, 12)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.power = 300


# --- vickers_hardness --------------------------------------------------------

@pytest.mark.parametrize("d_um, load", [(50.0, 1.0), (40.0, 0.3), (100.0, 10.0)])
def test_vickers_matches_standard_definition(d_um, load):
    # ISO 6507 / ASTM E92: HV = 2 F sin(136 deg / 2) / d^2, F in kgf, d in mm
    expected = 2 * load * np.sin(np.radians(68)) / (d_um * 1e-3) ** 2
    assert vickers_hardness(d_um, d_um, load) == pytest.approx(expected, rel=1e-4)


def test_vickers_scales_with_load_and_inverse_square_of_diagonal():
    base = vickers_hardness(40, 40, 0.3)
    assert vickers_hardness(40, 40, 0.6) == pytest.approx(2 * base)
    assert vickers_hardness(80, 80, 0.3) == pytest.approx(base / 4)


def test_vickers_uses_mean_diagonal_and_is_symmetric():
    value = vickers_hardness(39.5, 40.5, 0.3)
    assert value == pytest.approx(vickers_hardness(40, 40, 0.3))
    assert value == pytest.approx(vickers_hardness(40.5, 39.5, 0.3))


@pytest.mark.parametrize("d1, d2", [(103, 97), (97, 103)])
def test_vickers_distorted_indent_is_nan(d1, d2):
    assert np.isnan(vickers_hardness(d1, d2, 0.3))


def test_vickers_asymmetry_limit_is_inclusive_and_adjustable():
    # difference 2, mean 8: asymmetry exactly 0.25
    assert np.isfinite(vickers_hardness(9, 7, 0.3, max_asymmetry=0.25))
    assert np.isnan(vickers_hardness(9, 7, 0.3, max_asymmetry=0.24))


def test_vickers_arrays_mark_only_distorted_rows():
    out = vickers_hardness([40, 40, 41], [40, 50, 40], 0.3)
    assert out.shape == (3,)
    assert np.isnan(out).tolist() == [False, True, False]


# --- choose_penalty ----------------------------------------------------------

def _data(noise, slope, seed=1, n_specimens=10, n_indents=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_specimens * n_indents, 2))
    y = 350 + x @ np.array([slope, -slope]) + rng.normal(0, noise, len(x))
    specimens = np.repeat([f"S{i}" for i in range(n_specimens)], n_indents)
    return x, y, specimens


def test_clean_linear_data_gets_smallest_penalty():
    x, y, s = _data(noise=0.0, slope=10.0)
    assert choose_penalty(x, y, s, candidates=(100.0, 0.01, 1.0)) == 0.01


def test_unrelated_features_get_largest_penalty():
    x, y, s = _data(noise=10.0, slope=0.0)
    assert choose_penalty(x, y, s, candidates=(0.01, 1.0, 1e6)) == 1e6


def test_folds_never_split_a_specimen_and_each_is_held_out_once(monkeypatch):
    x, y, s = _data(noise=1.0, slope=5.0)
    x[:, 0] = np.arange(len(x))  # row id
    trained = []
    original = lh.Ridge.fit

    def spy(self, x_train, y_train):
        trained.append(x_train[:, 0].astype(int))
        return original(self, x_train, y_train)

    monkeypatch.setattr(lh.Ridge, "fit", spy)
    choose_penalty(x, y, s, candidates=(1.0,), n_folds=5)

    assert len(trained) == 5
    held_out_count = {label: 0 for label in s}
    for rows in trained:
        held = np.setdiff1d(np.arange(len(x)), rows)
        assert not set(s[rows]) & set(s[held])
        for label in set(s[held]):
            held_out_count[label] += 1
    assert set(held_out_count.values()) == {1}


def test_choose_penalty_is_reproducible_and_accepts_more_folds_than_specimens():
    x, y, s = _data(noise=5.0, slope=2.0, n_specimens=4)
    first = choose_penalty(x, y, s, n_folds=10, seed=3)
    assert first == choose_penalty(x, y, s, n_folds=10, seed=3)
    assert first in (0.01, 0.1, 1.0, 10.0, 100.0)
