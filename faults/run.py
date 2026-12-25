"""Plant each fault in a copy of the pilot, run one test folder, table caught / missed.

    ../pilot/.venv/bin/python -B run.py TESTS_DIR --name ai-code-only

Rules, fixed before any test suite existed:
* The list in LOCK.txt must be unchanged, otherwise nothing runs.
* The tests first run twice on the clean code. A test that fails, errors or is skipped in
  either run is set aside and named in the output; it cannot catch anything.
* caught  = at least one remaining test fails, errors or disappears on the faulty copy.
* missed  = every remaining test still passes.
* timeout = the run did not finish; reported as such, neither caught nor missed.
One pytest process at a time. The pilot folder itself is never modified.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilot"
PYTHON = PILOT / ".venv" / "bin" / "python"
MODULE = "lpbf_hardness"

# Loaded into every pytest run: writes down which file the module under test came from.
GUARD = f"""
import os, sys
def pytest_sessionfinish(session):
    module = sys.modules.get("{MODULE}")
    with open(os.environ["GUARD_OUT"], "w") as out:
        out.write(os.path.realpath(module.__file__) if module else "")
"""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_lock():
    lines = (HERE / "LOCK.txt").read_text().splitlines()
    changed = [name for digest, name in (l.split("  ", 1) for l in lines) if sha256(HERE / name) != digest]
    if changed:
        sys.exit(f"LOCK.txt does not match, nothing was run: {', '.join(changed)}")


def load_faults():
    return json.loads((HERE / "faults.json").read_text())["faults"]


def make_copy(target, fault=None):
    """Clean copy of the pilot's code (no tests, no history), with one fault applied if given."""
    target.mkdir(parents=True)
    shutil.copytree(PILOT / "src", target / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "README.md"):
        shutil.copy(PILOT / name, target / name)
    if fault:
        subprocess.run(["git", "apply", "--whitespace=error-all", str(HERE / fault["patch"])], cwd=target, check=True)
    return target


def run_tests(copy, tests, timeout):
    """{test id: 'passed' | 'failed' | 'error' | 'skipped'}, or None on a timeout."""
    shutil.copytree(tests, copy / "tests", ignore=shutil.ignore_patterns("__pycache__", ".*"))
    (copy / "_guard").mkdir()
    (copy / "_guard" / "import_guard.py").write_text(GUARD)
    report, guard_out = copy / "report.xml", copy / "_guard" / "out.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "PYTHON"))}
    env |= {"PYTHONPATH": f"{copy / 'src'}:{copy / '_guard'}", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "GUARD_OUT": str(guard_out)}
    command = [PYTHON, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-p", "import_guard", f"--junitxml={report}"]
    try:
        done = subprocess.run(command, cwd=copy, env=env, timeout=timeout, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return None
    if not report.exists():
        sys.exit(f"pytest gave no report:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    loaded = guard_out.read_text() if guard_out.exists() else ""
    if loaded and not loaded.startswith(os.path.realpath(copy)):
        sys.exit(f"the tests imported {loaded}, not the copy under test; the result would be meaningless")
    results = {}
    for case in ET.parse(report).iter("testcase"):
        kinds = {child.tag for child in case}
        state = next((s for t, s in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")) if t in kinds), "passed")
        results[f"{case.get('classname')}::{case.get('name')}"] = state
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", type=Path, help="folder with test_*.py files")
    parser.add_argument("--name", help="name of this suite in the output (default: folder name)")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--timeout", type=float, default=120, help="seconds per pytest run")
    args = parser.parse_args()
    check_lock()
    tests, name = args.tests.resolve(), args.name or args.tests.resolve().name
    rows = []
    with tempfile.TemporaryDirectory(prefix="catalyst-run-", dir="/tmp") as tmp:
        tmp = Path(tmp)
        clean = [run_tests(make_copy(tmp / f"clean{i}"), tests, args.timeout) for i in (1, 2)]
        if None in clean:
            sys.exit("the tests time out on the clean code")
        every = sorted(clean[0].keys() | clean[1].keys())
        usable = [t for t in every if all(run.get(t) == "passed" for run in clean)]
        aside = [t for t in every if t not in usable]
        if not usable:
            sys.exit("no test passes on the clean code")
        print(f"{name}: {len(usable)} usable tests, {len(aside)} set aside")
        for fault in load_faults():
            start = time.monotonic()
            copy = make_copy(tmp / fault["id"], fault)
            result = run_tests(copy, tests, args.timeout)
            shutil.rmtree(copy)
            hits = [] if result is None else [t for t in usable if result.get(t) != "passed"]
            verdict = "timeout" if result is None else "caught" if hits else "missed"
            rows.append({"id": fault["id"], "class": fault["class"], "result": verdict, "tests_failing": len(hits),
                         "which": " ".join(hits), "seconds": round(time.monotonic() - start, 1)})
            print(f"  {fault['id']}  {fault['class']:14s} {verdict:8s} {len(hits)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    total = Counter(r["result"] for r in rows)
    by_class = {c: Counter(r["result"] for r in rows if r["class"] == c) for c in dict.fromkeys(r["class"] for r in rows)}
    lines = [f"# {name}", "", f"{len(usable)} usable tests; set aside: {', '.join(aside) or 'none'}", "",
             "| class | faults | caught | missed | timeout |", "| --- | --- | --- | --- | --- |"]
    for label, count in [*by_class.items(), ("all", total)]:
        lines.append(f"| {label} | {count.total()} | {count['caught']} | {count['missed']} | {count['timeout']} |")
    lines += ["", "| id | class | result | tests failing |", "| --- | --- | --- | --- |"]
    lines += [f"| {r['id']} | {r['class']} | {r['result']} | {r['tests_failing']} |" for r in rows]
    suite = hashlib.sha256("".join(f"{sha256(p)}  {p.relative_to(tests)}\n" for p in sorted(tests.rglob("*.py"))).encode())
    lines += ["", f"LOCK.txt {sha256(HERE / 'LOCK.txt')}", f"run.py {sha256(__file__)}", f"test files {suite.hexdigest()}", ""]
    (args.out / f"{name}.md").write_text("\n".join(lines))
    print(f"caught {total['caught']} of {total.total()}, timeouts {total['timeout']}; table in {args.out / name}.md")


if __name__ == "__main__":
    main()
