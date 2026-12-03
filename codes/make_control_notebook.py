"""Generate the Kaggle notebook for Amendment 10's C4e control."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_notebook as base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "control_notebook.ipynb"
RANDOM_NOTEBOOK = ROOT / "kaggle" / "random_control_notebook.ipynb"

MARKDOWN = r'''# Kaggle C4e template-wording control (Amendment 10)
Before running: Settings > Accelerator = GPU, Internet = On, Input = the private dataset with the repository bundle. Run All in a fresh session. This notebook runs only greedy C4e, with three fixed `(no passage)` slots and no retrieval or corpus use, on all 500 eval items per dataset. Each dataset runs in its own process; files are resumable and archived for download.'''

ENV_CONTROL = base.ENV_FULL.replace("/kaggle/working/full_run", "/kaggle/working/control_run")


def dataset_cell(name):
    return (
        'repo = Path("/kaggle/working/repo")\n'
        f'raw = Path("/kaggle/working/control_run/raw_{name}.jsonl")\n'
        'command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "' + name + '", '
        '"--conditions", "C4e", "--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", '
        '"--out", str(raw), "--backend", "llama"]\n'
        'code, output = run_streaming(command, cwd=repo, env=os.environ.copy())\n'
        'if code:\n'
        f'    raise RuntimeError("C4e control failed for {name}: see the output above")\n'
    )


MANIFEST = r'''
import hashlib
run_dir = Path("/kaggle/working/control_run")
files = {}
for path in sorted(run_dir.iterdir()):
    if not path.is_file() or path.name == "RAW_MANIFEST.json":
        continue
    if path.suffix != ".jsonl" and ".meta" not in path.name and path.name != "env.json":
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entry = {"bytes": path.stat().st_size, "sha256": digest}
    if path.suffix == ".jsonl":
        entry["rows"] = sum(1 for line in path.open(encoding="utf-8") if line.strip())
    files[path.name] = entry
manifest = {"description": "Amendment 10 C4e control outputs.", "files": files}
(run_dir / "RAW_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2))
'''

ZIP = r'''
archive = shutil.make_archive("/kaggle/working/control_run", "zip", root_dir="/kaggle/working/control_run")
print(archive)
print("DOWNLOAD: /kaggle/working/control_run.zip from the Output tab of the saved version.")
'''

PARTS = [
    ("markdown", None, MARKDOWN),
    ("code", "Helpers and preflight checks (one GPU, internet, disk).", base.HELPERS),
    ("code", "Find and unpack the repository bundle, then identify its commit.", base.UNPACK),
    ("code", "Install the pinned CUDA 12.4 GPU wheel and runtime; verify offload.", base.INSTALL),
    ("code", "Download the frozen model, check its SHA-256, and link it into the repo.", base.MODEL),
    ("code", "Run the unit suite before generation.", base.UNIT_TESTS),
    ("code", "Create resumable control output and record environment metadata.", ENV_CONTROL),
    ("code", "Run C4e on 500 TruthfulQA eval items in its own process.", dataset_cell("truthfulqa")),
    ("code", "Run C4e on 500 FEVER eval items in its own process.", dataset_cell("fever")),
    ("code", "Run C4e on 500 HaluEval eval items in its own process.", dataset_cell("halueval")),
    ("code", "Write row counts and SHA-256 values for raw, metadata, and environment files.", MANIFEST),
    ("code", "Archive every C4e control artifact for download.", ZIP),
]


def main():
    base.OUT_DIR.mkdir(parents=True, exist_ok=True)
    base.write_notebook(OUT, PARTS)
    random_doc = __import__("json").loads(RANDOM_NOTEBOOK.read_text(encoding="utf-8"))
    control_doc = __import__("json").loads(OUT.read_text(encoding="utf-8"))
    random_cells = [cell for cell in random_doc["cells"] if cell["cell_type"] == "code"]
    control_cells = [cell for cell in control_doc["cells"] if cell["cell_type"] == "code"]
    print("wrote", OUT.relative_to(ROOT))
    print("DIFF SUMMARY:")
    print(f"random-control code cells: {len(random_cells)}; C4e control code cells: {len(control_cells)}")
    print("C4r/C4ta/C4td runs replaced by three C4e-only dataset processes")
    print("corpus rebuild omitted because C4e performs no retrieval and uses no corpus")
    print("added control RAW_MANIFEST.json generation; output folder/archive renamed to control_run")


if __name__ == "__main__":
    main()
