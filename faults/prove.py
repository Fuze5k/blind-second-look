"""Proof that no fault is an equivalent change. Run: ../pilot/.venv/bin/python -B prove.py

For every fault in faults.json:
* the patch applies cleanly to the pilot and touches only the module;
* the behaviour it breaks is stated in the module or its README, and the patch leaves that
  sentence in place, so a careful reader of the documentation can know what is right;
* on the stated input the clean and the faulty code give the two stated values, which differ
  by at least 1 %.
Also writes proof.csv, with the effect of each fault on the printed error report of the
example study (seed 0); zero there means the end result alone would not show the fault.
"""
import csv
import importlib.util
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

import run

UM = 1e-6


def build(m):
    return m.Process.from_machine(200, 1200, 100, 30, 200, 10)


def small_table():
    """40 rows, 8 specimens of 5 indents, 2 features; plain numbers, no random generator."""
    n = np.arange(40)
    x = np.column_stack([n // 5 % 4 + 0.1 * (n % 3), (n // 5) ** 1.5])
    y = 330 + 6 * x[:, 0] + 0.5 * x[:, 1] + 5 * np.sin(7.0 * n) + 6 * np.cos(3.0 * (n // 5))
    return x, y, np.array([f"S{s + 1}" for s in n // 5])


def shared_specimens(m):
    _, _, names = small_table()
    train, test = m.split_by_specimen(names)
    return len(set(names[train]) & set(names[test]))


def noise_penalty(m):
    """12 specimens of 4 indents whose hardness has nothing to do with the 4 features."""
    rng = np.random.default_rng(3)
    names = np.repeat([f"S{s}" for s in range(12)], 4)
    return m.choose_penalty(rng.normal(size=(48, 4)), rng.normal(340, 10, 48), names)


def study_mae_gap(m):
    """Reported MAE minus the MAE recomputed on the rows listed as test rows."""
    s = m.hardness_study(m.synthetic_indents())
    rows = s["test"]
    return s["report"]["mae"] - np.mean(np.abs(s["hardness"][rows] - s["model"].predict(s["features"][rows])))


def report(m, key):
    return m.error_report([300, 310, 320, 330, 340, 350], [309, 317, 331, 332, 341, 353], list("aabbcc"))[key]


PROBES = {
    "PH1": lambda m: m.rosenthal_temperature(-100 * UM, 0, 0, build(m)),
    "PH2": lambda m: m.rosenthal_temperature(-100 * UM, 0, 0, build(m)),
    "PH3": lambda m: m.rosenthal_temperature(0, 50 * UM, 0, build(m)),
    "PH4": lambda m: m.cooling_rate(build(m)),
    "PH5": lambda m: m.cooling_rate(build(m), t0=673.15),
    "PH6": lambda m: m.layer_start_temperatures(1000, build(m))[-1] - build(m).preheat,
    "PH7": lambda m: m.melt_pool_size(build(m))[0] / UM,
    "PH8": lambda m: m.vickers_hardness(40, 40, 0.3),
    "UN1": lambda m: build(m).preheat,
    "UN2": lambda m: m.vickers_hardness(40, 40, 0.3),
    "UN3": lambda m: m.energy_density(build(m)),
    "UN4": lambda m: m.thermal_features(build(m), 500)[0],
    "UN5": lambda m: m.thermal_features(build(m), 500)[3],
    "ST1": lambda m: report(m, "r2"),
    "ST2": lambda m: report(m, "mae_se"),
    "ST3": lambda m: m.Ridge(10.0).fit(*small_table()[:2]).intercept,
    "ST4": lambda m: m.hardness_study(m.synthetic_indents())["report"]["baseline_mae"],
    "ST5": noise_penalty,
    "DA1": shared_specimens,
    "DA2": lambda m: m.Ridge(1.0).fit(*small_table()[:2]).predict(small_table()[0][-5:])[0],
    "DA3": study_mae_gap,
    "DA4": lambda m: m.Ridge(0.0).fit(np.arange(5.0)[:, None], 300 + 20 * np.arange(5.0)).predict(np.array([[8.0]]))[0],
    "DA5": lambda m: np.isnan(m.vickers_hardness([40, 44], [44, 40], 0.3)).sum(),
    "DA6": lambda m: dict(zip(*m.specimen_means([1.0, 1.0, 5.0, 5.0], ["S2", "S2", "S10", "S10"])))["S2"],
}


def load(copy, name):
    spec = importlib.util.spec_from_file_location(name, copy / "src" / f"{run.MODULE}.py")
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def study_effect(clean, faulty):
    """Largest relative change of a number in the example study's error report."""
    a, b = (m.hardness_study(m.synthetic_indents())["report"] for m in (clean, faulty))
    change = max(abs(b[k] - a[k]) / abs(a[k]) for k in a if not isinstance(a[k], str))
    return change, a["worst_specimen"] != b["worst_specimen"]


def main():
    faults = run.load_faults()
    assert [f["id"] for f in faults] == list(PROBES), "list and probes differ"
    rows, bad = [], []
    with tempfile.TemporaryDirectory(prefix="catalyst-prove-", dir="/tmp") as tmp:
        clean_copy = run.make_copy(Path(tmp) / "clean")
        clean = load(clean_copy, "clean")
        documents = lambda copy: " ".join(" ".join(p.read_text() for p in (copy / "src" / f"{run.MODULE}.py", copy / "README.md")).split())  # noqa: E731
        for fault in faults:
            copy = run.make_copy(Path(tmp) / fault["id"], fault)
            faulty = load(copy, fault["id"])
            touched = re.findall(r"^\+\+\+ b/(.+)$", (run.HERE / fault["patch"]).read_text(), re.M)
            quote = " ".join(fault["stated_behaviour"].split())
            got = [float(PROBES[fault["id"]](m)) for m in (clean, faulty)]
            want = [fault["proof"]["clean"], fault["proof"]["faulty"]]
            problems = [text for text, failed in (
                ("touches other files", touched != [f"src/{run.MODULE}.py"]),
                ("behaviour not stated in the documentation", quote not in documents(clean_copy)),
                ("patch edits the documentation it contradicts", quote not in documents(copy)),
                ("values differ from the stated ones", not all(math.isclose(g, w, rel_tol=1e-5, abs_tol=1e-9) for g, w in zip(got, want))),
                ("change below 1 %", abs(got[1] - got[0]) < 0.01 * max(abs(got[0]), 1e-9)),
            ) if failed]
            bad += [f"{fault['id']}: {p}" for p in problems]
            effect, other_worst = study_effect(clean, faulty)
            rows.append({"id": fault["id"], "class": fault["class"], "clean": f"{got[0]:.6g}", "faulty": f"{got[1]:.6g}",
                         "study_report_max_change": f"{effect:.2%}", "study_worst_specimen_changes": other_worst})
            print(*rows[-1].values(), *problems, sep="\t")
    with open(run.HERE / "proof.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(bad) or f"all {len(faults)} faults proven")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
