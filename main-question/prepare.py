"""Make the 24 folders for the test writers: python prepare.py  (needs ../pilot, ../faults; writes key.json and /tmp/lpbf-work)"""
import ast, json, pathlib, random, secrets, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
WORK = pathlib.Path("/tmp/lpbf-work")
FAULTS = HERE.parent / "faults"
SOURCE = HERE.parent / "pilot" / "src" / "lpbf_hardness.py"
PART = {"PH1": "rosenthal_temperature", "PH2": "rosenthal_temperature", "PH3": "rosenthal_temperature", "PH4": "cooling_rate",
        "PH5": "cooling_rate", "PH6": "layer_start_temperatures", "PH7": "TI64", "PH8": "vickers_hardness",
        "UN1": "Process", "UN2": "vickers_hardness", "UN3": "energy_density", "UN4": "thermal_features", "UN5": "thermal_features",
        "ST1": "error_report", "ST2": "error_report", "ST3": "Ridge", "ST4": "hardness_study", "ST5": "choose_penalty",
        "DA1": "split_by_specimen", "DA2": "Ridge", "DA3": "hardness_study", "DA4": "Ridge", "DA5": "vickers_hardness",
        "DA6": "specimen_means"}
PARTS = ["TI64", "Process", "rosenthal_temperature", "cooling_rate", "melt_pool_size", "energy_density", "fusion_margin",
         "layer_start_temperatures", "thermal_features", "vickers_hardness", "specimen_means", "split_by_specimen", "Ridge",
         "choose_penalty", "error_report", "hardness_study"]


def bare(text):
    """The same program without docstrings and comments."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
    return ast.unparse(tree) + "\n"


def code(fault=None):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        target = pathlib.Path(tmp) / "src" / "lpbf_hardness.py"
        target.parent.mkdir()
        shutil.copy(SOURCE, target)
        if fault:
            subprocess.run(["git", "apply", "--whitespace=error-all", str(FAULTS / "patches" / f"{fault}.patch")], cwd=tmp, check=True)
        return bare(target.read_text())


if __name__ == "__main__":
    if (HERE / "key.json").exists():
        sys.exit("key.json exists: the folders were made already")
    draw, key = random.Random(20261225), {}
    for fault, part in PART.items():
        parts = [part, *draw.sample([p for p in PARTS if p != part], 2)]
        draw.shuffle(parts)
        name = secrets.token_hex(4)
        folder = WORK / name
        folder.mkdir(parents=True)
        (folder / "lpbf_hardness.py").write_text(code(fault))
        shutil.copy(HERE / "INTERFACE.md", folder)
        key[name] = {"fault": fault, "part": part, "parts": parts}
    names = sorted(key)
    (HERE / "key.json").write_text(json.dumps({n: key[n] for n in names}, indent=1) + "\n")
    print(json.dumps([{"folder": str(WORK / n), "parts": key[n]["parts"]} for n in names]))
