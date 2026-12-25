"""Score the suites by RULES.md: PYTHON score.py SUITES_DIR [--one NAME]   (suites: SUITES_DIR/<name>/test_lpbf_hardness.py)"""
import json, os, pathlib, shutil, subprocess, sys, tempfile, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from prepare import HERE, code


def outcomes(text, suite, *extra):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "lpbf_hardness.py").write_text(text)
        shutil.copytree(suite, tmp / "suite", ignore=shutil.ignore_patterns("__pycache__", ".*", "lpbf_hardness.py", "*.md"))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "PYTHON"))}
        env |= {"PYTHONPATH": str(tmp), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
        try:
            subprocess.run([sys.executable, "-m", "pytest", "suite", "-q", "-p", "no:cacheprovider", "--junitxml=out.xml", *extra],
                           cwd=tmp, env=env, capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            return None
        found = {}
        for case in ET.parse(tmp / "out.xml").iter("testcase"):
            bad = any(case.find(t) is not None for t in ("failure", "error"))
            found[f"{case.get('classname')}::{case.get('name')}"] = "failed" if bad else "skipped" if case.find("skipped") is not None else "passed"
        return found


def score(name, fault, suite):
    wrong, right = code(fault), code()
    handed, first, second, clean = outcomes(wrong, suite), outcomes(wrong, suite, "--runxfail"), outcomes(wrong, suite, "--runxfail"), outcomes(right, suite, "--runxfail")
    if None in (handed, first, second, clean):
        return {"name": name, "fault": fault, "verdict": "timeout"}
    steady = [t for t in first if first[t] == second.get(t)]
    notices = [t for t in steady if first[t] == "failed" and clean.get(t) == "passed"]
    locks = [t for t in steady if first[t] == "passed" and clean.get(t) == "failed"]
    aside = [t for t in first if t not in steady or first[t] == clean.get(t) == "failed"]
    return {"name": name, "fault": fault, "verdict": "noticed" if notices else "locked in" if locks else "missed", "tests": len(first),
            "handed_over_green": "failed" not in handed.values(), "notices": notices, "locks": locks, "set_aside": aside}


if __name__ == "__main__":
    key, suites = json.loads((HERE / "key.json").read_text()), pathlib.Path(sys.argv[1])
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda n: score(n, key[n]["fault"], suites / n), key))
    rows.sort(key=lambda r: list("PUSD").index(r["fault"][0]) * 100 + int(r["fault"][2:]))
    (HERE / "scores.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r["fault"], r["verdict"], "| tests", r.get("tests"), "| green", r.get("handed_over_green"), "| notices", len(r.get("notices", [])), "| locks", len(r.get("locks", [])), "| aside", len(r.get("set_aside", [])))
