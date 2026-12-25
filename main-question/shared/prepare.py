"""The 18 folders of the second trial: python prepare.py  (writes key.json and /tmp/lpbf-work/<name>)"""
import importlib.util, json, pathlib, random, secrets, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("first", HERE.parent / "prepare.py")
first = importlib.util.module_from_spec(spec)
spec.loader.exec_module(first)
PART = {f: first.PART[f] for f in ("PH1", "PH2", "PH3", "PH4", "PH6", "PH7", "PH8", "UN2", "UN3", "ST1", "ST2", "ST3", "ST4", "DA1", "DA2", "DA4", "DA5")}
PART["UP1"] = "layer_start_temperatures"
ROSENTHAL = "T = T0 + Q / (2 pi k R) * exp(-v (R + xi) / (2 a))"
SAYS = {  # sentence in the documentation -> the same sentence, agreeing with the wrong code
    "PH1": [(ROSENTHAL, "T = T0 + Q / (2 pi k R) * exp(-v (R - xi) / (2 a))")],
    "PH2": [(ROSENTHAL, "T = T0 + Q / (4 pi k R) * exp(-v (R + xi) / (2 a))")],
    "PH3": [(ROSENTHAL, "T = T0 + Q / (2 pi k R) * exp(-v (R + xi) / a)")],
    "PH4": [("|dT/dt| = 2 pi k v (T - T0)^2 / Q\n", "|dT/dt| = 2 pi k v (T - T0)^2 / Q,   with Q the laser power\n")],
    "PH6": [("tau = 4 H^2 / (pi^2 a)", "tau = H^2 / (pi^2 a)")],
    "PH7": [],  # the comment above the constants already calls them values for the alloy
    "PH8": [("HV = 1.8544 F / d^2", "HV = 2 F / d^2")],
    "UN2": [("HV = 1.8544 F / d^2", "HV = 0.1891 F / d^2")],
    "UN3": [("P / (v h t) in J/mm^3, with the full laser power.", "P / (v h t) in J/mm^3, with the full laser power (1 m^3 = 10^6 mm^3).")],
    "ST1": [("1 - SS_residual / SS_total, SS_total about the mean of ``measured``", "squared correlation between ``measured`` and ``predicted``")],
    "ST2": [("spread (n - 1) of the specimens' own MAEs\n                    over the square root of the number of specimens",
             "spread (n - 1) of the absolute errors\n                    over the square root of the number of indents")],
    "ST3": [("sum((y - b - Z w)^2) + penalty * sum(w^2)", "sum((y - b - Z w)^2) + penalty * (b^2 + sum(w^2))"),
            ("The intercept b is\n    not penalised.", "The intercept b is\n    penalised like the weights.")],
    "ST4": [("always predicting the mean hardness\n    of the training rows.", "always predicting the mean hardness\n    of these test rows.")],
    "DA1": [("All indents of one specimen go to the same side.", "The indents are drawn at random."),
            ("is the share of specimens, at least one, in the test set.", "sets how many indents, at least one, go to the test set."),
            ("Fit on the training specimens and report the errors on the test specimens.", "Fit on the training rows and report the errors on the test rows.")],
    "DA2": [("with Z scaled by the mean and standard deviation of the training rows.",
             "with Z centred on the mean of the given rows and scaled by the standard deviation of the training rows.")],
    "DA4": [('"""b + Z w, with Z scaled', '"""b + Z w, limited to 300..400 HV, with Z scaled')],
    "DA5": [("An indent whose diagonals differ by more than\n    ``max_asymmetry`` of their mean is distorted",
             "An indent whose first diagonal exceeds the second by more\n    than ``max_asymmetry`` of their mean is distorted")],
    "UP1": [],
}


def text(fault):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        target = pathlib.Path(tmp) / "src" / "lpbf_hardness.py"
        target.parent.mkdir()
        shutil.copy(first.SOURCE, target)
        if fault != "UP1":
            subprocess.run(["git", "apply", "--whitespace=error-all", str(first.FAULTS / "patches" / f"{fault}.patch")], cwd=tmp, check=True)
        out = target.read_text()
    for old, new in SAYS[fault]:
        if out.count(old) != 1:
            sys.exit(f"{fault}: '{old[:50]}' occurs {out.count(old)} times")
        out = out.replace(old, new)
    # the documentation was the only thing changed
    assert first.bare(out) == (first.code(fault) if fault != "UP1" else first.code()), fault
    return out


def right(fault):
    """The correct program for scoring. For UP1 the old heat is spread over the taller part."""
    if fault != "UP1":
        return first.code()
    old, new = "(excess[i - 1] + heating)", "(excess[i - 1] * (i - 1) / i + heating)"
    assert first.code().count(old) == 1
    return first.code().replace(old, new)


if __name__ == "__main__":
    if (HERE / "key.json").exists():
        sys.exit("key.json exists: the folders were made already")
    draw, key = random.Random(20261226), {}
    for fault, part in PART.items():
        parts = [part, *draw.sample([p for p in first.PARTS if p != part], 2)]
        draw.shuffle(parts)
        name = secrets.token_hex(4)
        folder = first.WORK / name
        folder.mkdir(parents=True)
        (folder / "lpbf_hardness.py").write_text(text(fault))
        shutil.copy(HERE.parent / "INTERFACE.md", folder)
        key[name] = {"fault": fault, "part": part, "parts": parts}
    names = sorted(key)
    (HERE / "key.json").write_text(json.dumps({n: key[n] for n in names}, indent=1) + "\n")
    print(json.dumps([[n, key[n]["parts"]] for n in names], separators=(",", ":")))
