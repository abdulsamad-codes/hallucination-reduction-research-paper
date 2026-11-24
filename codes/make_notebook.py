"""Write the fixed-output, fail-fast Kaggle pilot notebook as nbformat 4 JSON."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "kaggle" / "pilot_notebook.ipynb"
FULL_OUTPUT = ROOT / "kaggle" / "full_notebook.ipynb"

CELL_SOURCES = [
    """# Cell 1: Report the Kaggle GPU, CPU, and Python runtime.
import subprocess, sys
def checked(command):
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f\"{command} failed ({result.returncode}): {result.stderr}\")
    return result.stdout
print(checked([\"nvidia-smi\"]))
print(\"\\n\".join(checked([\"lscpu\"]).splitlines()[:20]))
print(sys.version)
""",
    """# Cell 2: Find and unpack the repository bundle, then identify its commit.
INPUT_ROOT = \"/kaggle/input\"
WORK_ROOT = \"/kaggle/working\"
from pathlib import Path
from zipfile import ZipFile
import shutil
input_root = Path(INPUT_ROOT)
work_root = Path(WORK_ROOT)
repo = work_root / \"repo\"
if repo.exists():
    shutil.rmtree(repo)
bundles = sorted(input_root.rglob(\"hr_repo.zip\"))
if len(bundles) == 1:
    with ZipFile(bundles[0]) as archive:
        file_count = sum(not item.is_dir() for item in archive.infolist())
        archive.extractall(repo)
    route = \"zip\"
else:
    commit_files = sorted(input_root.rglob(\"REPO_COMMIT.txt\"))
    if len(commit_files) != 1:
        found_paths = sorted(path for path in input_root.rglob(\"*\") if path.is_file())
        found_text = \"\\n\".join(str(path) for path in found_paths[:30]) or \"<none>\"
        raise RuntimeError(
            f\"Expected exactly one REPO_COMMIT.txt; found {len(commit_files)}. \"
            f\"REPO_COMMIT.txt hits: {[str(path) for path in commit_files]}. \"
            f\"Paths under INPUT_ROOT (first 30):\\n{found_text}\"
        )
    shutil.copytree(commit_files[0].parent, repo)
    file_count = sum(path.is_file() for path in repo.rglob(\"*\"))
    route = \"loose files\"
required_files = [
    \"REPO_COMMIT.txt\", \"codes/run_eval.py\", \"codes/hr_core.py\", \"codes/build_corpora.py\",
    \"codes/pilot_report.py\", \"prompts/MANIFEST.json\", \"data/eval_indices.json\",
    \"data/pilot_indices.json\", \"results/pilot/corpus_audit.json\", \"requirements-kaggle.txt\",
    \"docs/protocol_v1.md\", \"experiment_decisions.json\",
]
missing = [name for name in required_files if not (repo / name).is_file()]
if missing:
    raise RuntimeError(f\"Repository upload is missing required files: {missing}\")
print(\"route:\", route)
print(\"files copied or extracted:\", file_count)
print(\"REPO_COMMIT.txt:\", (repo / \"REPO_COMMIT.txt\").read_text(encoding=\"utf-8\").strip())
""",
    """# Cell 3: Install Kaggle dependencies and a CUDA-enabled llama.cpp backend.
import os, subprocess, sys
def checked(command, env=None):
    result = subprocess.run(command, text=True, capture_output=True, env=env)
    if result.returncode:
        raise RuntimeError(f\"{command} failed ({result.returncode}): {result.stderr}\")
    return result.stdout
repo = Path(\"/kaggle/working/repo\")
requirements = (repo / \"requirements-kaggle.txt\").read_text(encoding=\"utf-8\").splitlines()
base_requirements = [line for line in requirements if not line.strip().lower().startswith(\"llama-cpp-python\")]
if not any(line.strip().lower().startswith(\"llama-cpp-python\") for line in requirements):
    raise AssertionError(\"requirements-kaggle.txt must declare llama-cpp-python\")
base_file = Path(\"/kaggle/working/requirements-kaggle-no-llama.txt\")
base_file.write_text(\"\\n\".join(base_requirements) + \"\\n\", encoding=\"utf-8\")
checked([sys.executable, \"-m\", \"pip\", \"install\", \"-r\", str(base_file)])
wheel_index = \"https://abetlen.github.io/llama-cpp-python/whl/cu124\"
wheel = subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"llama-cpp-python\", \"--extra-index-url\", wheel_index], text=True, capture_output=True)
if wheel.returncode:
    build_env = os.environ.copy()
    build_env[\"CMAKE_ARGS\"] = \"-DGGML_CUDA=on\"
    checked([sys.executable, \"-m\", \"pip\", \"install\", \"--no-cache-dir\", \"llama-cpp-python\"], env=build_env)
import llama_cpp
print(llama_cpp.__version__)
print(llama_cpp.llama_supports_gpu_offload())
""",
    """# Cell 4: Download the frozen GGUF file and check its manifest SHA-256.
import hashlib, json, os
from huggingface_hub import hf_hub_download
repo = Path(\"/kaggle/working/repo\")
decision = json.loads((repo / \"experiment_decisions.json\").read_text(encoding=\"utf-8\"))
model_dir = Path(\"/kaggle/working/models\")
model_dir.mkdir(parents=True, exist_ok=True)
model = Path(hf_hub_download(repo_id=decision[\"model_repository\"], filename=decision[\"model_file\"], local_dir=model_dir))
digest = hashlib.sha256()
with model.open(\"rb\") as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b\"\"):
        digest.update(block)
actual = digest.hexdigest()
assert actual.lower() == decision[\"model_file_sha256\"].lower(), f\"GGUF SHA mismatch: {actual}\"
os.environ[\"HR_MODEL_PATH\"] = str(model)
repo_models = repo / \"models\"
if repo_models.is_symlink() or repo_models.exists():
    if repo_models.is_symlink():
        repo_models.unlink()
    else:
        raise RuntimeError(f\"{repo_models} already exists and is not a symlink\")
repo_models.symlink_to(model_dir, target_is_directory=True)
assert (repo_models / decision[\"model_file\"]).is_file(), \"model not visible at repo/models\"
print(\"linked\", repo_models, \"->\", model_dir)
print(model, actual)
""",
    """# Cell 5: Rebuild corpora to a separate audit and compare all corpus hashes.
import json, subprocess, sys
repo = Path(\"/kaggle/working/repo\")
audit_out = Path(\"/kaggle/working/corpus_audit_kaggle.json\")
result = subprocess.run([sys.executable, \"codes/build_corpora.py\", \"--audit-out\", str(audit_out)], cwd=repo, text=True, capture_output=True)
if result.returncode:
    raise RuntimeError(result.stdout + result.stderr)
committed = json.loads((repo / \"results/pilot/corpus_audit.json\").read_text(encoding=\"utf-8\"))
rebuilt = json.loads(audit_out.read_text(encoding=\"utf-8\"))
for name in (\"fever_closed_pool\", \"fever_leakfree\", \"halueval_leakfree\", \"truthfulqa_general\"):
    old = committed[\"corpora\"][name][\"jsonl_sha256\"]
    new = rebuilt[\"corpora\"][name][\"jsonl_sha256\"]
    print(name, old, new)
    assert old == new, f\"Corpus hash mismatch for {name}\"
""",
    """# Cell 6: Run the complete unit suite before any pilot generation.
import subprocess, sys
repo = Path(\"/kaggle/working/repo\")
result = subprocess.run([sys.executable, \"-m\", \"unittest\", \"discover\", \"-s\", \"tests\", \"-v\"], cwd=repo, text=True, capture_output=True)
print(result.stdout)
print(result.stderr)
if result.returncode:
    raise RuntimeError(f\"unit tests failed with exit code {result.returncode}\")
""",
    """# Cell 7: Run the complete saved pilot with the llama backend.
import subprocess, sys
repo = Path(\"/kaggle/working/repo\")
raw = Path(\"/kaggle/working/pilot_run/raw.jsonl\")
command = [sys.executable, \"codes/run_eval.py\", \"--split\", \"pilot\", \"--dataset\", \"all\", \"--model-path\", \"/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf\", \"--out\", str(raw), \"--backend\", \"llama\"]
result = subprocess.run(command, cwd=repo, text=True, capture_output=True)
print(result.stdout)
print(result.stderr)
if result.returncode:
    raise RuntimeError(f\"pilot command failed with exit code {result.returncode}\")
""",
    """# Cell 8: Compare forward and reverse C1 order using one model instance and process.
import json, sys
repo = Path(\"/kaggle/working/repo\")
sys.path.insert(0, str(repo))
from codes import hr_core, run_eval
model = Path(\"/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf\")
run_eval.model_metadata(model)  # Verify bytes before loading the model.
backend = hr_core.LlamaCppBackend(model, n_gpu_layers=-1)
forward_path = Path(\"/kaggle/working/pilot_run/repro_forward.jsonl\")
reverse_path = Path(\"/kaggle/working/pilot_run/repro_reverse.jsonl\")
common = dict(split=\"pilot\", datasets=run_eval.DATASETS, conditions=[\"C1\"], model_path=model, backend_name=\"llama\", limit=20, backend=backend)
run_eval.run_experiment(out_path=forward_path, reverse=False, **common)
run_eval.run_experiment(out_path=reverse_path, reverse=True, **common)
def read(path):
    return [json.loads(line) for line in path.read_text(encoding=\"utf-8\").splitlines()]
forward = {(row[\"dataset\"], row[\"identity_sha256\"]): row[\"raw_output\"] for row in read(forward_path)}
reverse = {(row[\"dataset\"], row[\"identity_sha256\"]): row[\"raw_output\"] for row in read(reverse_path)}
assert forward == reverse, \"same-process reverse-order C1 outputs changed\"
meta_path = Path(str(reverse_path) + \".meta.json\")
meta = json.loads(meta_path.read_text(encoding=\"utf-8\"))
meta[\"same_process_forward_reverse\"] = {\"pass\": True, \"compared_items\": len(forward), \"identical_outputs\": len(forward)}
meta_path.write_text(json.dumps(meta, indent=2) + \"\\n\", encoding=\"utf-8\")
print(\"G3 same-process forward/reverse: PASS\", len(forward))
""",
    """# Cell 9: Check the first twenty C1 items in a fresh Python/model process.
import subprocess, sys
repo = Path(\"/kaggle/working/repo\")
fresh = Path(\"/kaggle/working/pilot_run/repro_fresh.jsonl\")
command = [sys.executable, \"codes/run_eval.py\", \"--split\", \"pilot\", \"--dataset\", \"all\", \"--conditions\", \"C1\", \"--limit\", \"20\", \"--model-path\", \"/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf\", \"--out\", str(fresh), \"--backend\", \"llama\"]
result = subprocess.run(command, cwd=repo, text=True, capture_output=True)
print(result.stdout)
print(result.stderr)
if result.returncode:
    raise RuntimeError(f\"fresh-process reproducibility run failed with exit code {result.returncode}\")
""",
    """# Cell 10: Rerun the exact pilot command and preserve its zero-call log.
import subprocess, sys
repo = Path(\"/kaggle/working/repo\")
raw = Path(\"/kaggle/working/pilot_run/raw.jsonl\")
log_path = Path(\"/kaggle/working/pilot_run/resume_log.txt\")
command = [sys.executable, \"codes/run_eval.py\", \"--split\", \"pilot\", \"--dataset\", \"all\", \"--model-path\", \"/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf\", \"--out\", str(raw), \"--backend\", \"llama\"]
result = subprocess.run(command, cwd=repo, text=True, capture_output=True)
log_path.write_text(result.stdout + result.stderr, encoding=\"utf-8\")
if result.returncode:
    raise RuntimeError(f\"resume command failed with exit code {result.returncode}: {result.stderr}\")
assert \"new calls: 0\" in result.stdout, result.stdout
print(log_path.read_text(encoding=\"utf-8\"))
""",
    """# Cell 11: Print the full report and archive every pilot artifact.
import shutil, subprocess, sys
repo = Path(\"/kaggle/working/repo\")
run_dir = Path(\"/kaggle/working/pilot_run\")
command = [sys.executable, \"codes/pilot_report.py\", str(run_dir / \"raw.jsonl\"), \"--repro-reverse\", str(run_dir / \"repro_reverse.jsonl\"), \"--repro-fresh\", str(run_dir / \"repro_fresh.jsonl\"), \"--resume-log\", str(run_dir / \"resume_log.txt\"), \"--out\", str(run_dir / \"pilot_report.json\")]
result = subprocess.run(command, cwd=repo, text=True, capture_output=True)
print(result.stdout)
print(result.stderr)
if result.returncode:
    raise RuntimeError(f\"pilot report failed with exit code {result.returncode}\")
archive = shutil.make_archive(\"/kaggle/working/pilot_run\", \"zip\", root_dir=run_dir)
print(archive)
""",
]


FULL_RUN_CELL_SOURCES = [
    '''CONFIRM_PILOT_PASSED = False
if not CONFIRM_PILOT_PASSED:
    raise RuntimeError("Set CONFIRM_PILOT_PASSED = True only after the pilot report shows G1-G4 PASS")
''',
    *CELL_SOURCES[:6],
    *[
        f'''# Full evaluation for {dataset}.
import subprocess, sys
repo = Path("/kaggle/working/repo")
out = Path("/kaggle/working/full_run/raw_{dataset}.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "{dataset}", "--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", "--out", str(out), "--backend", "llama"]
result = subprocess.run(command, cwd=repo, text=True, capture_output=True)
print(result.stdout)
print(result.stderr)
if result.returncode:
    raise RuntimeError(f"{dataset} evaluation failed with exit code {{result.returncode}}")
'''
        for dataset in ("truthfulqa", "fever", "halueval")
    ],
    '''# Report the three full evaluation datasets.
import subprocess, sys
repo = Path("/kaggle/working/repo")
run_dir = Path("/kaggle/working/full_run")
command = [sys.executable, "codes/pilot_report.py", str(run_dir / "raw_truthfulqa.jsonl"), str(run_dir / "raw_fever.jsonl"), str(run_dir / "raw_halueval.jsonl"), "--out", str(run_dir / "full_report.json")]
result = subprocess.run(command, cwd=repo, text=True, capture_output=True)
print(result.stdout)
print(result.stderr)
if result.returncode:
    raise RuntimeError(f"full-run report failed with exit code {result.returncode}")
''',
    '''# Zip the full-run artifacts.
import shutil
run_dir = Path("/kaggle/working/full_run")
archive = shutil.make_archive("/kaggle/working/full_run", "zip", root_dir=run_dir)
print(archive)
''',
]


def make_notebook(output: Path = OUTPUT, cell_sources: list[str] = CELL_SOURCES) -> Path:
    """Create an nbformat 4 notebook with code cells and no saved outputs."""
    notebook = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": source.splitlines(keepends=True)}
                   for source in cell_sources],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    make_notebook(OUTPUT, CELL_SOURCES)
    make_notebook(FULL_OUTPUT, FULL_RUN_CELL_SOURCES)
