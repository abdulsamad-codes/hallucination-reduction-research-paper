"""Write the two Kaggle notebooks (pilot and full run) as nbformat 4 JSON.

Every code cell is numbered automatically ("# Cell N: title"), so numbering has no gaps
and no duplicates. Run:  python codes/make_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "kaggle"

MARKDOWN_PILOT = r'''# Kaggle run notebook
Before running: Settings > Accelerator = GPU, Internet = On, Input = the private dataset with the repository bundle. Then Run > Restart session and Run All (or Save Version > Save & Run All). Every cell stops with a plain message on the first problem. Do not rerun single cells in a new session; the first code cell refuses to run if the kernel already used llama.cpp.'''

MARKDOWN_FULL = MARKDOWN_PILOT + r''' Set CONFIRM_PILOT_PASSED = True in the guard cell only after the pilot report shows G1-G4 PASS.'''

HELPERS = r'''
import os, sys, subprocess, shutil, json, glob, site, ctypes, re, time, gc, urllib.request
from pathlib import Path

if "llama_cpp" in sys.modules:
    raise RuntimeError("llama_cpp is already imported in this kernel. Use Run > Restart session, then Run All.")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # exactly one GPU, for reproducible timings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

def run_streaming(cmd, cwd=None, env=None, log_path=None):
    """Run a command, print its output as it arrives, and return (return_code, full_output)."""
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=1)
    lines = []
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
    code = proc.wait()
    proc.stdout.close()
    output = "".join(lines)
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(output, encoding="utf-8")
    return code, output

def run_checked(cmd, **kwargs):
    code, output = run_streaming(cmd, **kwargs)
    if code:
        raise RuntimeError(f"command failed with exit code {code}: {cmd}")
    return output

def cuda12_lib_dirs():
    """Find the pip-installed CUDA 12 runtime library folders."""
    roots = {p for p in sys.path if p.endswith(("site-packages", "dist-packages"))}
    roots |= set(site.getsitepackages()) | {site.getusersitepackages()}
    dirs = []
    for root in sorted(roots):
        for sub in ("cuda_runtime", "cublas"):
            dirs += glob.glob(f"{root}/nvidia/{sub}/lib")
    return sorted(set(dirs))

def prepare_cuda12_environment():
    """Make the CUDA 12 libraries visible to this kernel and to every subprocess."""
    dirs = cuda12_lib_dirs()
    if not dirs:
        raise RuntimeError("CUDA 12 runtime libraries not found. Run the install cell first.")
    os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    loaded = []
    for name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
        matches = [p for d in dirs for p in sorted(glob.glob(f"{d}/{name}*"))]
        if not matches:
            raise RuntimeError(f"{name} not found under {dirs}")
        ctypes.CDLL(matches[0], mode=ctypes.RTLD_GLOBAL)
        loaded.append(matches[0])
    return loaded

try:
    gpu_csv = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             text=True, capture_output=True, check=True).stdout
except (FileNotFoundError, subprocess.CalledProcessError) as exc:
    raise RuntimeError("No NVIDIA GPU found. In the notebook Settings choose Accelerator = GPU, then Restart session and Run All.") from exc
print("GPUs seen by the machine:\n" + gpu_csv)
free_gb = shutil.disk_usage("/kaggle/working").free / 1e9
assert free_gb >= 8, f"Only {free_gb:.1f} GB free in /kaggle/working; at least 8 GB are needed."
for url in ("https://huggingface.co", "https://pypi.org/simple/pip/"):
    try:
        urllib.request.urlopen(url, timeout=30).close()
    except Exception as exc:
        raise RuntimeError(f"No internet access to {url}. Turn Internet On in the notebook Settings. ({exc})") from exc
print("\n".join(subprocess.run(["lscpu"], text=True, capture_output=True).stdout.splitlines()[:20]))
print(sys.version)
GPU_CSV = gpu_csv.strip()
'''

GUARD = r'''
CONFIRM_PILOT_PASSED = False
if not CONFIRM_PILOT_PASSED:
    raise RuntimeError("Set CONFIRM_PILOT_PASSED = True only after the pilot report shows G1-G4 PASS")
'''

UNPACK = r'''
INPUT_ROOT = "/kaggle/input"
WORK_ROOT = "/kaggle/working"
from zipfile import ZipFile
input_root = Path(INPUT_ROOT)
work_root = Path(WORK_ROOT)
repo = work_root / "repo"
if repo.exists():
    shutil.rmtree(repo)
bundles = sorted(input_root.rglob("hr_repo.zip"))
if len(bundles) == 1:
    with ZipFile(bundles[0]) as archive:
        file_count = sum(not item.is_dir() for item in archive.infolist())
        archive.extractall(repo)
    route = "zip"
else:
    commit_files = sorted(input_root.rglob("REPO_COMMIT.txt"))
    if len(commit_files) != 1:
        found_paths = sorted(path for path in input_root.rglob("*") if path.is_file())
        found_text = "\n".join(str(path) for path in found_paths[:30]) or "<none>"
        raise RuntimeError(
            f"Expected exactly one REPO_COMMIT.txt; found {len(commit_files)}. "
            f"REPO_COMMIT.txt hits: {[str(path) for path in commit_files]}. "
            f"Paths under INPUT_ROOT (first 30):\n{found_text}"
        )
    shutil.copytree(commit_files[0].parent, repo)
    file_count = sum(path.is_file() for path in repo.rglob("*"))
    route = "loose files"
required_files = [
    "REPO_COMMIT.txt", "codes/run_eval.py", "codes/hr_core.py", "codes/build_corpora.py",
    "codes/pilot_report.py", "prompts/MANIFEST.json", "data/eval_indices.json",
    "data/pilot_indices.json", "results/pilot/corpus_audit.json", "requirements-kaggle.txt",
    "docs/protocol_v1.md", "experiment_decisions.json",
]
missing = [name for name in required_files if not (repo / name).is_file()]
if missing:
    raise RuntimeError(f"Repository upload is missing required files: {missing}")
print("route:", route)
print("files copied or extracted:", file_count)
print("REPO_COMMIT.txt:", (repo / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip())
'''

INSTALL = r'''
LLAMA_CPP_VERSION = "0.3.37"
CUDA_RUNTIME_PINS = ["nvidia-cuda-runtime-cu12==12.4.127", "nvidia-cublas-cu12==12.4.5.8"]
WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cu124"
repo = Path("/kaggle/working/repo")
requirements = (repo / "requirements-kaggle.txt").read_text(encoding="utf-8").splitlines()
base_requirements = [line for line in requirements if not line.strip().lower().startswith("llama-cpp-python")]
if not any(line.strip().lower().startswith("llama-cpp-python") for line in requirements):
    raise AssertionError("requirements-kaggle.txt must declare llama-cpp-python")
base_file = Path("/kaggle/working/requirements-kaggle-no-llama.txt")
base_file.write_text("\n".join(base_requirements) + "\n", encoding="utf-8")
run_checked([sys.executable, "-m", "pip", "install", "-r", str(base_file)])
run_checked([sys.executable, "-m", "pip", "install", *CUDA_RUNTIME_PINS])
run_checked([sys.executable, "-m", "pip", "install", "--no-deps", "--only-binary=:all:",
             f"llama-cpp-python=={LLAMA_CPP_VERSION}", "--index-url", WHEEL_INDEX,
             "--extra-index-url", "https://pypi.org/simple"])
run_checked([sys.executable, "-m", "pip", "install", "diskcache", "typing-extensions"])
PRELOADED_LIBS = prepare_cuda12_environment()
smoke = ("import numpy, sklearn, pandas, pyarrow, datasets, gguf, jinja2, huggingface_hub; "
         "print('imports ok', numpy.__version__, sklearn.__version__, datasets.__version__)")
code, out = run_streaming([sys.executable, "-c", smoke], env=os.environ.copy())
if code:
    raise RuntimeError("A required package failed to import after installation (see the message above). Restart the session and Run All; if it repeats, report the message.")
probe = ("import llama_cpp; print('LLAMA_CPP', llama_cpp.__version__, llama_cpp.llama_supports_gpu_offload())")
code, out = run_streaming([sys.executable, "-c", probe], env=os.environ.copy())
if code or f"LLAMA_CPP {LLAMA_CPP_VERSION} True" not in out:
    raise RuntimeError("GPU-enabled llama-cpp-python is not working: expected 'LLAMA_CPP " + LLAMA_CPP_VERSION + " True'. Check Settings > Accelerator = GPU and Internet = On, then Restart session and Run All. Do not continue on CPU.")
match = re.search(r"found (\d+) CUDA device", out)
if match and int(match.group(1)) != 1:
    raise RuntimeError(f"llama.cpp sees {match.group(1)} GPUs but exactly one is required (CUDA_VISIBLE_DEVICES=0 was not applied).")
print("GPU offload verified in a fresh process.")
'''

MODEL = r'''
import hashlib
from huggingface_hub import hf_hub_download
repo = Path("/kaggle/working/repo")
decision = json.loads((repo / "experiment_decisions.json").read_text(encoding="utf-8"))
model_dir = Path("/kaggle/working/models")
model_dir.mkdir(parents=True, exist_ok=True)
model = None
last_error = None
for attempt in range(1, 4):
    try:
        model = Path(hf_hub_download(repo_id=decision["model_repository"], filename=decision["model_file"], local_dir=model_dir))
        break
    except Exception as exc:
        last_error = exc
        print(f"download attempt {attempt} failed: {exc}")
        time.sleep(15)
if model is None:
    raise RuntimeError(f"model download failed after 3 attempts: {last_error}")
digest = hashlib.sha256()
with model.open("rb") as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(block)
actual = digest.hexdigest()
assert actual.lower() == decision["model_file_sha256"].lower(), f"GGUF SHA mismatch: {actual}"
os.environ["HR_MODEL_PATH"] = str(model)
repo_models = repo / "models"
if repo_models.is_symlink():
    repo_models.unlink()
elif repo_models.exists():
    raise RuntimeError(f"{repo_models} already exists and is not a symlink")
repo_models.symlink_to(model_dir, target_is_directory=True)
assert (repo_models / decision["model_file"]).is_file(), "model not visible at repo/models"
print("linked", repo_models, "->", model_dir)
print(model, actual)
'''

CORPORA = r'''
repo = Path("/kaggle/working/repo")
audit_out = Path("/kaggle/working/corpus_audit_kaggle.json")
code, output = run_streaming([sys.executable, "codes/build_corpora.py", "--audit-out", str(audit_out)], cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("corpus rebuild failed: see the output above")
committed = json.loads((repo / "results/pilot/corpus_audit.json").read_text(encoding="utf-8"))
rebuilt = json.loads(audit_out.read_text(encoding="utf-8"))
for name in ("fever_closed_pool", "fever_leakfree", "halueval_leakfree", "truthfulqa_general"):
    old = committed["corpora"][name]["jsonl_sha256"]
    new = rebuilt["corpora"][name]["jsonl_sha256"]
    print(name, old, new)
    assert old == new, f"Corpus hash mismatch for {name}"
'''

UNIT_TESTS = r'''
repo = Path("/kaggle/working/repo")
code, output = run_streaming([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError(f"unit tests failed with exit code {code}: see the output above")
'''

ENV_PILOT = r'''
import importlib.metadata as md
FRESH_START = True  # set False only to resume an interrupted pilot
run_dir = Path("/kaggle/working/pilot_run")
if FRESH_START and run_dir.exists():
    shutil.rmtree(run_dir)
run_dir.mkdir(parents=True, exist_ok=True)
versions = {}
for pkg in ("llama-cpp-python", "numpy", "scikit-learn", "pandas", "pyarrow", "datasets", "gguf", "jinja2",
            "huggingface-hub", "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"):
    try:
        versions[pkg] = md.version(pkg)
    except md.PackageNotFoundError:
        versions[pkg] = None
env_facts = {"python": sys.version, "gpus_seen_by_machine": GPU_CSV, "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
             "preloaded_cuda_libraries": PRELOADED_LIBS, "package_versions": versions,
             "repo_commit": (Path("/kaggle/working/repo") / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()}
(run_dir / "env.json").write_text(json.dumps(env_facts, indent=2) + "\n", encoding="utf-8")
print(json.dumps(env_facts, indent=2))
'''

ENV_FULL = r'''
import importlib.metadata as md
run_dir = Path("/kaggle/working/full_run")  # never deleted: the full run is resumable
run_dir.mkdir(parents=True, exist_ok=True)
versions = {}
for pkg in ("llama-cpp-python", "numpy", "scikit-learn", "pandas", "pyarrow", "datasets", "gguf", "jinja2",
            "huggingface-hub", "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"):
    try:
        versions[pkg] = md.version(pkg)
    except md.PackageNotFoundError:
        versions[pkg] = None
env_facts = {"python": sys.version, "gpus_seen_by_machine": GPU_CSV, "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
             "preloaded_cuda_libraries": PRELOADED_LIBS, "package_versions": versions,
             "repo_commit": (Path("/kaggle/working/repo") / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()}
(run_dir / "env.json").write_text(json.dumps(env_facts, indent=2) + "\n", encoding="utf-8")
print(json.dumps(env_facts, indent=2))
'''

PILOT_RUN = r'''
repo = Path("/kaggle/working/repo")
raw = Path("/kaggle/working/pilot_run/raw.jsonl")
command = [sys.executable, "codes/run_eval.py", "--split", "pilot", "--dataset", "all", "--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", "--out", str(raw), "--backend", "llama"]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("pilot run failed: see the output above")
'''

FORWARD_REVERSE = r'''
repo = Path("/kaggle/working/repo")
sys.path.insert(0, str(repo))
prepare_cuda12_environment()
import llama_cpp
assert llama_cpp.llama_supports_gpu_offload(), "GPU offload not available in the kernel process"
from codes import hr_core, run_eval
model = Path("/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf")
run_eval.model_metadata(model)  # Verify bytes before loading the model.
backend = hr_core.LlamaCppBackend(model, n_gpu_layers=-1)
forward_path = Path("/kaggle/working/pilot_run/repro_forward.jsonl")
reverse_path = Path("/kaggle/working/pilot_run/repro_reverse.jsonl")
common = dict(split="pilot", datasets=run_eval.DATASETS, conditions=["C1"], model_path=model, backend_name="llama", limit=20, backend=backend)
run_eval.run_experiment(out_path=forward_path, reverse=False, **common)
run_eval.run_experiment(out_path=reverse_path, reverse=True, **common)
def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
forward = {(row["dataset"], row["identity_sha256"]): row["raw_output"] for row in read(forward_path)}
reverse = {(row["dataset"], row["identity_sha256"]): row["raw_output"] for row in read(reverse_path)}
assert forward == reverse, "same-process reverse-order C1 outputs changed"
meta_path = Path(str(reverse_path) + ".meta.json")
meta = json.loads(meta_path.read_text(encoding="utf-8"))
meta["same_process_forward_reverse"] = {"pass": True, "compared_items": len(forward), "identical_outputs": len(forward)}
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("G3 same-process forward/reverse: PASS", len(forward))
del backend
gc.collect()
'''

FRESH = r'''
repo = Path("/kaggle/working/repo")
fresh = Path("/kaggle/working/pilot_run/repro_fresh.jsonl")
command = [sys.executable, "codes/run_eval.py", "--split", "pilot", "--dataset", "all", "--conditions", "C1", "--limit", "20", "--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", "--out", str(fresh), "--backend", "llama"]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("fresh-process reproducibility run failed: see the output above")
'''

RESUME = r'''
repo = Path("/kaggle/working/repo")
raw = Path("/kaggle/working/pilot_run/raw.jsonl")
log_path = Path("/kaggle/working/pilot_run/resume_log.txt")
command = [sys.executable, "codes/run_eval.py", "--split", "pilot", "--dataset", "all", "--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", "--out", str(raw), "--backend", "llama"]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy(), log_path=log_path)
if code:
    raise RuntimeError("resume check failed: see the output above")
assert "new calls: 0" in output, "resume check: the rerun made new model calls"
print("G4 resume check: PASS")
'''

REPORT_PILOT = r'''
repo = Path("/kaggle/working/repo")
run_dir = Path("/kaggle/working/pilot_run")
command = [sys.executable, "codes/pilot_report.py", str(run_dir / "raw.jsonl"), "--repro-reverse", str(run_dir / "repro_reverse.jsonl"), "--repro-fresh", str(run_dir / "repro_fresh.jsonl"), "--resume-log", str(run_dir / "resume_log.txt"), "--out", str(run_dir / "pilot_report.json")]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("pilot report failed: see the output above")
archive = shutil.make_archive("/kaggle/working/pilot_run", "zip", root_dir=run_dir)
print(archive)
print("DOWNLOAD: /kaggle/working/pilot_run.zip, and copy the JSON report printed above.")
'''


def dataset_cell(name):
    return (
        'repo = Path("/kaggle/working/repo")\n'
        f'raw = Path("/kaggle/working/full_run/raw_{name}.jsonl")\n'
        'command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "' + name + '", '
        '"--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", "--out", str(raw), "--backend", "llama"]\n'
        "code, output = run_streaming(command, cwd=repo, env=os.environ.copy())\n"
        "if code:\n"
        f'    raise RuntimeError("full run failed for {name}: see the output above")\n'
    )


REPORT_FULL = r'''
repo = Path("/kaggle/working/repo")
run_dir = Path("/kaggle/working/full_run")
command = [sys.executable, "codes/pilot_report.py", str(run_dir / "raw_truthfulqa.jsonl"), str(run_dir / "raw_fever.jsonl"), str(run_dir / "raw_halueval.jsonl"), "--out", str(run_dir / "full_report.json")]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("report failed: see the output above")
'''

ZIP_FULL = r'''
archive = shutil.make_archive("/kaggle/working/full_run", "zip", root_dir="/kaggle/working/full_run")
print(archive)
print("DOWNLOAD: /kaggle/working/full_run.zip, and copy the report printed above.")
'''

PILOT_PARTS = [
    ("markdown", None, MARKDOWN_PILOT),
    ("code", "Helpers and preflight checks (GPU, internet, disk). Stops early with a clear message.", HELPERS),
    ("code", "Find and unpack the repository bundle, then identify its commit.", UNPACK),
    ("code", "Install dependencies, the pinned CUDA 12 llama.cpp wheel and the CUDA 12 runtime libraries; verify GPU offload in a fresh process.", INSTALL),
    ("code", "Download the frozen GGUF file, check its manifest SHA-256 and link it into the repository.", MODEL),
    ("code", "Rebuild corpora to a separate audit and compare all corpus hashes.", CORPORA),
    ("code", "Run the complete unit suite before any pilot generation.", UNIT_TESTS),
    ("code", "Start the pilot output folder clean and record the software environment.", ENV_PILOT),
    ("code", "Run the complete saved pilot with the llama backend (resumable).", PILOT_RUN),
    ("code", "Compare forward and reverse C1 order using one model instance and process.", FORWARD_REVERSE),
    ("code", "Check the first twenty C1 items in a fresh Python/model process.", FRESH),
    ("code", "Rerun the exact pilot command and preserve its zero-call log.", RESUME),
    ("code", "Print the full report and archive every pilot artifact.", REPORT_PILOT),
]

FULL_PARTS = [
    ("markdown", None, MARKDOWN_FULL),
    ("code", "Helpers and preflight checks (GPU, internet, disk). Stops early with a clear message.", HELPERS),
    ("code", "Safety guard: confirm the pilot passed before any full run.", GUARD),
    ("code", "Find and unpack the repository bundle, then identify its commit.", UNPACK),
    ("code", "Install dependencies, the pinned CUDA 12 llama.cpp wheel and the CUDA 12 runtime libraries; verify GPU offload in a fresh process.", INSTALL),
    ("code", "Download the frozen GGUF file, check its manifest SHA-256 and link it into the repository.", MODEL),
    ("code", "Rebuild corpora to a separate audit and compare all corpus hashes.", CORPORA),
    ("code", "Run the complete unit suite before any generation.", UNIT_TESTS),
    ("code", "Create the full-run output folder and record the software environment.", ENV_FULL),
    ("code", "Full evaluation on TruthfulQA (resumable).", dataset_cell("truthfulqa")),
    ("code", "Full evaluation on FEVER (resumable).", dataset_cell("fever")),
    ("code", "Full evaluation on HaluEval (resumable).", dataset_cell("halueval")),
    ("code", "Print the descriptive report over the three raw result files.", REPORT_FULL),
    ("code", "Archive every full-run artifact.", ZIP_FULL),
]


def to_lines(text):
    return text.splitlines(keepends=True)


def build_notebook(parts):
    cells = []
    number = 0
    for kind, title, body in parts:
        if kind == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": to_lines(body.strip("\n"))})
        else:
            number += 1
            text = f"# Cell {number}: {title}\n" + body.strip("\n") + "\n"
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                          "source": to_lines(text)})
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path, parts):
    text = json.dumps(build_notebook(parts), indent=2, ensure_ascii=False) + "\n"
    path.write_bytes(text.encode("utf-8"))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_notebook(OUT_DIR / "pilot_notebook.ipynb", PILOT_PARTS)
    write_notebook(OUT_DIR / "full_notebook.ipynb", FULL_PARTS)
    print("wrote kaggle/pilot_notebook.ipynb and kaggle/full_notebook.ipynb")


if __name__ == "__main__":
    main()
