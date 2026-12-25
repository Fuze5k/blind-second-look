"""Score the second trial by the rules of the first: PYTHON score.py SUITES_DIR"""
import importlib.util, json, pathlib, sys
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
import prepare as second  # noqa: E402  (this folder's prepare.py)
sys.modules["prepare"] = second.first  # ../score.py imports the first trial's prepare
spec = importlib.util.spec_from_file_location("first_score", HERE.parent / "score.py")
first_score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(first_score)


def score(name, fault, suite):
    wrong, right = second.text(fault), second.right(fault)
    first_score.code = lambda f=None: wrong if f else right
    return first_score.score(name, fault, suite)


if __name__ == "__main__":
    key, suites = json.loads((HERE / "key.json").read_text()), pathlib.Path(sys.argv[1])
    rows = [score(n, key[n]["fault"], suites / n) for n in key]
    rows.sort(key=lambda r: list("PUSD").index(r["fault"][0]) * 100 + int(r["fault"][2:]) + 50 * (r["fault"] == "UP1"))
    (HERE / "scores.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r["fault"], r["verdict"], "| tests", r.get("tests"), "| green", r.get("handed_over_green"), "| notices", len(r.get("notices", [])), "| locks", len(r.get("locks", [])), "| aside", r.get("set_aside", []))
