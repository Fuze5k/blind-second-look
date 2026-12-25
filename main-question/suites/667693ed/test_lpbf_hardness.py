import numpy as np
import pytest

from lpbf_hardness import Process, energy_density, error_report, split_by_specimen

SPECIMENS = np.repeat([f"S{i}" for i in range(1, 9)], [3, 5, 2, 4, 6, 3, 4, 5])


# error_report

def test_error_report_hand_computed_values():
    r = error_report([300, 310, 320, 330], [302, 309, 323, 330], ["a", "a", "b", "b"])
    assert r["mae"] == pytest.approx(1.5)
    assert r["rmse"] == pytest.approx(np.sqrt(3.5))
    assert r["bias"] == pytest.approx(1.0)  # predicted minus measured
    assert r["r2"] == pytest.approx(1 - 14 / 500)


def test_error_report_perfect_prediction():
    r = error_report([300, 310, 320], [300, 310, 320], ["a", "b", "c"])
    assert (r["mae"], r["rmse"], r["bias"], r["r2"], r["mae_se"]) == (0, 0, 0, 1, 0)


def test_error_report_predicting_the_mean_gives_zero_r2():
    r = error_report([300, 310, 320], [310, 310, 310], ["a", "b", "c"])
    assert r["r2"] == pytest.approx(0.0)


def test_error_report_worst_specimen_uses_mean_absolute_error():
    # "b" has the largest summed error, "c" the largest mean signed error,
    # "a" the largest mean absolute error (its signs cancel).
    specimens = ["a", "a", "b", "b", "b", "b", "c"]
    error = np.array([10, -10, 6, 6, 6, 6, 8])
    measured = np.full(7, 300.0) + np.arange(7)
    assert error_report(measured, measured + error, specimens)["worst_specimen"] == "a"


def test_error_report_mae_se_with_one_indent_per_specimen():
    r = error_report([300, 310, 320, 330], [301, 312, 323, 336], list("abcd"))
    assert r["mae_se"] == pytest.approx(np.std([1, 2, 3, 6], ddof=1) / 2)


def test_error_report_mae_se_not_reduced_by_copied_indents():
    # Copies of an indent on the same part carry no new information,
    # so the uncertainty of the mae must not shrink.
    measured = np.array([300.0, 310, 320, 330])
    predicted = np.array([301.0, 312, 323, 336])
    specimens = np.array(list("abcd"))
    once = error_report(measured, predicted, specimens)
    many = error_report(*(np.repeat(v, 10) for v in (measured, predicted, specimens)))
    assert many["mae"] == pytest.approx(once["mae"])
    assert many["mae_se"] == pytest.approx(once["mae_se"])


# energy_density

def test_energy_density_in_joule_per_cubic_mm():
    process = Process.from_machine(200, 1000, 100, 30, 100, 10)
    assert energy_density(process) == pytest.approx(200 / (1000 * 0.1 * 0.03))


def test_energy_density_from_si_fields():
    process = Process(power=280, speed=1.2, hatch=140e-6, layer=30e-6, preheat=373, layer_time=10)
    assert energy_density(process) == pytest.approx(55.5555556)


@pytest.mark.parametrize("name, factor", [("power_w", 2), ("speed_mm_s", 0.5),
                                          ("hatch_um", 0.5), ("layer_um", 0.5)])
def test_energy_density_scaling(name, factor):
    base = dict(power_w=200, speed_mm_s=1000, hatch_um=100, layer_um=30,
                preheat_c=100, layer_time_s=10)
    changed = base | {name: base[name] * factor}
    assert energy_density(Process.from_machine(**changed)) == pytest.approx(
        2 * energy_density(Process.from_machine(**base)))


# split_by_specimen

@pytest.mark.parametrize("seed", range(3))
def test_split_keeps_specimens_whole_and_uses_every_row_once(seed):
    specimens = np.random.default_rng(99).permutation(SPECIMENS)
    train, test = split_by_specimen(specimens, 0.25, seed)
    assert not set(specimens[train]) & set(specimens[test])
    assert sorted([*train, *test]) == list(range(len(specimens)))
    assert len(set(specimens[test])) == 2


@pytest.mark.parametrize("fraction, n_test", [(0.01, 1), (0.5, 4), (0.75, 6)])
def test_split_fraction_counts_specimens(fraction, n_test):
    _, test = split_by_specimen(SPECIMENS, fraction)
    assert len(set(SPECIMENS[test])) == n_test


def test_split_is_reproducible_and_depends_on_seed():
    first = split_by_specimen(SPECIMENS, seed=3)
    again = split_by_specimen(SPECIMENS, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    chosen = {tuple(split_by_specimen(SPECIMENS, seed=s)[1]) for s in range(10)}
    assert len(chosen) > 1


def test_split_choice_does_not_depend_on_row_order():
    shuffled = np.random.default_rng(1).permutation(SPECIMENS)
    _, a = split_by_specimen(SPECIMENS, seed=2)
    _, b = split_by_specimen(shuffled, seed=2)
    assert set(SPECIMENS[a]) == set(shuffled[b])
