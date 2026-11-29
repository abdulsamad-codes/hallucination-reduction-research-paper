"""Write kaggle/random_control_notebook.ipynb: the exploratory conditions C4r, C4ta and C4td (protocol Amendments 8 and 9).

Run:  python codes/make_random_notebook.py
It reuses the GPU setup, unpack, install, model, corpus and unit-test cells of codes/make_notebook.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_notebook as base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "random_control_notebook.ipynb"

MARKDOWN = r'''# Kaggle random-passage control notebook (protocol Amendments 8 and 9, exploratory and post hoc)
Before running: Settings > Accelerator = GPU, Internet = On, Input = the private dataset with the repository bundle. Then use Save Version > Save & Run All (Commit). The notebook runs only the exploratory conditions C4r (three random passages), C4ta and C4td (TF-IDF with a fixed tie order), all greedy, on the 500 eval items of each dataset, and stops with a plain message on the first problem.'''

ENV_RANDOM = base.ENV_FULL.replace("/kaggle/working/full_run", "/kaggle/working/random_run").replace("full-run output folder", "random-run output folder")


def dataset_cell(name):
    return (
        'repo = Path("/kaggle/working/repo")\n'
        f'raw = Path("/kaggle/working/random_run/raw_{name}.jsonl")\n'
        'command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "' + name + '", '
        '"--conditions", "C4r,C4ta,C4td", "--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", '
        '"--out", str(raw), "--backend", "llama"]\n'
        "code, output = run_streaming(command, cwd=repo, env=os.environ.copy())\n"
        "if code:\n"
        f'    raise RuntimeError("random-passage control failed for {name}: see the output above")\n'
    )


ZIP = r'''
archive = shutil.make_archive("/kaggle/working/random_run", "zip", root_dir="/kaggle/working/random_run")
print(archive)
print("DOWNLOAD: /kaggle/working/random_run.zip from the Output tab of the saved version.")
'''

PARTS = [
    ("markdown", None, MARKDOWN),
    ("code", "Helpers and preflight checks (GPU, internet, disk). Stops early with a clear message.", base.HELPERS),
    ("code", "Find and unpack the repository bundle, then identify its commit.", base.UNPACK),
    ("code", "Install dependencies, the pinned CUDA 12 llama.cpp wheel and the CUDA 12 runtime libraries; verify GPU offload in a fresh process.", base.INSTALL),
    ("code", "Download the frozen GGUF file, check its manifest SHA-256 and link it into the repository.", base.MODEL),
    ("code", "Rebuild corpora to a separate audit and compare all corpus hashes.", base.CORPORA),
    ("code", "Run the complete unit suite before any generation.", base.UNIT_TESTS),
    ("code", "Create the random-run output folder and record the software environment.", ENV_RANDOM),
    ("code", "Exploratory conditions C4r, C4ta and C4td on TruthfulQA (500 eval items, resumable).", dataset_cell("truthfulqa")),
    ("code", "Exploratory conditions C4r, C4ta and C4td on FEVER (500 eval items, resumable).", dataset_cell("fever")),
    ("code", "Exploratory conditions C4r, C4ta and C4td on HaluEval (500 eval items, resumable).", dataset_cell("halueval")),
    ("code", "Archive every random-control artifact.", ZIP),
]


def main():
    base.OUT_DIR.mkdir(parents=True, exist_ok=True)
    base.write_notebook(OUT, PARTS)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
