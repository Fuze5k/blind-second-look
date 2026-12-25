"""Plant each mistake in a copy of Elasticipy; prove it matters, then run the tests the package ships.

    python trial.py prove PACKAGE_DIR      every mistake must change a stated result by at least 1 %
    python trial.py clean PACKAGE_DIR      all shipped tests on the correct code; notes which tests run each of the ten lines
    python trial.py run PACKAGE_DIR EL1    the shipped tests on the copy with that mistake

Rules, fixed before any mistake was tried: all shipped tests take part, none chosen. Tests that do not pass on the
correct code, or do not finish in 285 s, are set aside and named. A test file in which no test runs the changed line
cannot notice the mistake, so only the other files are run on the copy with the mistake. Caught = a test fails there
and passes again when it is repeated on the correct code. Missed = no such test. Missed mistakes are split into "no test
ran the changed line" and "a test ran it and noticed nothing". Nothing is changed after seeing a result.
(Earlier versions of this runner, see git, ran everything for every mistake or gave up on a file after one stuck test. They
were replaced on 2026-12-25, before any mistake was tried. The list of mistakes is the same file as in the first commit.)
"""
import hashlib, json, os, pathlib, shutil, subprocess, sys, tempfile, time
from mistakes import MISTAKES

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
PROOF = '''
import json, sys, numpy as np
from scipy.spatial.transform import Rotation
from elasticipy.tensors.elasticity import StiffnessTensor
from elasticipy.tensors.stress_strain import StressTensor
from elasticipy.tensors.finite_strain import DeformationGradient
from elasticipy.plasticity import JohnsonCook
from elasticipy.yield_criteria import DruckerPrager, HillCriterion
from elasticipy.spherical_function import SphericalFunction, uniform_spherical_distribution
cu = StiffnessTensor.cubic(C11=186, C12=134, C44=77)
jc = JohnsonCook(A=800, B=500, n=0.4, C=0.03, eps_dot_ref=1.0, m=1.0, T0=25, Tm=1600)
polar = SphericalFunction(lambda u: u[..., 2] ** 2)
u = uniform_spherical_distribution(200000, seed=1); u = u / np.linalg.norm(u, axis=1, keepdims=True)
print(json.dumps({
 "EL1": float(cu.shear_modulus.eval([1,0,0],[0,1,0])),
 "EL2": float(cu.Poisson_ratio.eval([1,1,0],[0,0,1])),
 "EL3": float(jc.flow_stress(0.1, T=400)),
 "EL4": float(StressTensor.tensile([1,0,0],1.).triaxiality()),
 "EL5": float(DeformationGradient(np.diag([1.1,1.,1.])).piola_kirchoff_1(StressTensor.tensile([1,0,0],100.)).C[0,0]),
 "EL6": float(DruckerPrager.from_cohesion_friction_angle(10., 30.).k),
 "EL7": float(jc.flow_stress(0.1, eps_dot=1000.)),
 "EL8": float(polar.mean()),
 "EL9": float(np.mean(np.max(np.abs(u), axis=1))),
 "EL10": float(HillCriterion.from_yield_stresses(100,110,120,50,60,70).yield_function(StressTensor.shear([0,1,0],[0,0,1],40.))),
}))
'''


def lock():
    for line in (HERE / "LOCK.txt").read_text().splitlines():
        digest, name = line.split("  ")
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"{name} changed after the lock, nothing was run")


def copy(package, target, mistake=None):
    shutil.copytree(package / "src", target / "src")
    shutil.copytree(package / "tests", target / "tests")
    if mistake:
        path, old, new = target / "src" / "elasticipy" / mistake[4], mistake[5], mistake[6]
        text = path.read_text()
        if text.count(old) != 1:
            sys.exit(f"{mistake[0]}: the line occurs {text.count(old)} times")
        path.write_text(text.replace(old, new))
    return target


def python(target, *args):
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG")}
    env |= {"PYTHONPATH": str(target / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg",
            "QT_QPA_PLATFORM": "offscreen", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
            "OUTCOMES": os.environ.get("OUTCOMES", "")}
    return subprocess.run([sys.executable, *args], cwd=target, env=env, capture_output=True, text=True, timeout=285)


PLUGIN = """
import os
def pytest_runtest_logstart(nodeid, location):
    with open(os.environ["OUTCOMES"], "a") as f:
        f.write(nodeid + "\\tnot finished\\n")
def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":
        with open(os.environ["OUTCOMES"], "a") as f:
            f.write(report.nodeid + "\\t" + report.outcome + "\\n")
"""
PROBE = """
import os
seen = set()
def hit(name):
    test = os.environ.get("PYTEST_CURRENT_TEST", "outside a test").rsplit(" ", 1)[0]
    if (name, test) not in seen:
        seen.add((name, test))
        with open(os.environ["OUTCOMES"] + ".hits", "a") as f:
            f.write(name + "\\t" + test + "\\n")
"""


def add_probes(target):
    """Before each of the ten lines, note its name and the current test. Nothing else changes."""
    for m in MISTAKES:
        path = target / "src" / "elasticipy" / m[4]
        text = path.read_text()
        at = text.index(m[5].strip())
        begin = text.rindex("\n", 0, at + 1) + 1
        line = text[begin:].split("\n")[0]
        indent = line[: len(line) - len(line.lstrip())]
        path.write_text(text[:begin] + f"{indent}__import__('line_probe').hit('{m[0]}')\n" + text[begin:])
    (target / "src" / "line_probe.py").write_text(PROBE)


def tests(target, name, *extra, known=None):
    """{test: outcome} for one test file or test. A file that runs out of time is continued without the test it stuck in."""
    (target / "src" / "outcomes_plugin.py").write_text(PLUGIN)
    seen = target / "outcomes.txt"
    seen.unlink(missing_ok=True)
    os.environ["OUTCOMES"] = str(seen)
    out, start = dict(known or {}), time.monotonic()
    while True:
        try:
            done = python(target, "-m", "pytest", name, "-q", "-o", "addopts=", "-p", "no:cacheprovider", "-p", "outcomes_plugin",
                          *extra, *(f"--deselect={t}" for t in out))
            if done.returncode not in (0, 1, 5):
                print(done.stdout[-800:], done.stderr[-800:])
            finished = True
        except subprocess.TimeoutExpired:
            finished = False
        before = len(out)
        for line in seen.read_text().splitlines() if seen.exists() else []:
            test, outcome = line.rsplit("\t", 1)
            if outcome != "not finished" or test not in out:
                out[test] = "failed" if "failed" in (outcome, out.get(test)) else outcome
        if finished or len(out) == before:
            break
    print(f"  {name}: {len(out)} tests, not passed: {[t.split('::', 1)[-1] for t, v in out.items() if v != 'passed']}, "
          f"{time.monotonic() - start:.0f} s", flush=True)
    return out


mode, package = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save():
    RESULTS.write_text(json.dumps(saved, indent=1) + "\n")


with tempfile.TemporaryDirectory(prefix="catalyst-", dir="/tmp") as tmp:
    tmp = pathlib.Path(tmp)
    if mode == "prove":
        values = {}
        for m in [None, *MISTAKES]:
            name = m[0] if m else "clean"
            done = python(copy(package, tmp / name, m), "-c", PROOF)
            if done.returncode:
                sys.exit(done.stderr[-1500:])
            values[name] = json.loads(done.stdout)
        for m in MISTAKES:
            clean, wrong = values["clean"][m[0]], values[m[0]][m[0]]
            print(f"{m[0]:5s} {clean:12.5g} -> {wrong:12.5g}   {'ok' if abs(wrong - clean) >= 0.01 * abs(clean) else 'TOO SMALL'}")
            saved.setdefault("proof", {})[m[0]] = [clean, wrong]
        save()
    elif mode == "clean":
        lock()
        target = copy(package, tmp / "clean")
        add_probes(target)
        for path in sorted((target / "tests").rglob("test_*.py")):
            name = str(path.relative_to(target))
            known = saved.get("clean", {}).get(name)
            if known is not None and "(the rest of the file)" not in known:
                continue
            outcomes = tests(target, name, known={t: o for t, o in (known or {}).items() if "::" in t})
            hits = target / "outcomes.txt.hits"
            lines = [l.split("\t") for l in hits.read_text().splitlines()] if hits.exists() else []
            hits.unlink(missing_ok=True)
            saved.setdefault("clean", {})[name] = outcomes
            for mistake, test in lines:
                reached = saved.setdefault("line_run_by", {}).setdefault(mistake, [])
                if test not in reached:
                    reached.append(test)
            save()
    else:
        lock()
        m = next(m for m in MISTAKES if m[0] == sys.argv[3])
        reached = saved.get("line_run_by", {}).get(m[0], [])
        target, fresh = copy(package, tmp / m[0], m), copy(package, tmp / "clean")
        verdict, by = "missed: a test ran the line and noticed nothing" if reached else "missed: no test ran the line", None
        for name in dict.fromkeys(t.split("::")[0] for t in reached):
            aside = [t for t, o in saved["clean"][name].items() if o != "passed" and "::" in t]
            bad = [t for t, o in tests(target, name, "-x", *(f"--deselect={t}" for t in aside)).items() if o == "failed"]
            if bad and tests(fresh, bad[0]).get(bad[0]) == "passed":
                verdict, by = "caught", bad[0]
                break
        saved.setdefault("runs", {})[m[0]] = {"verdict": verdict, "by": by}
        save()
        print(m[0], m[1], verdict.upper(), by or "", flush=True)
