"""Write kaggle/cpu_latency_notebook.ipynb: the CPU-only latency subsample of protocol Amendment 6.

Run:  python codes/make_cpu_notebook.py
It reuses the unpack, model-download, corpus and unit-test cells of codes/make_notebook.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_notebook as base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "cpu_latency_notebook.ipynb"

MARKDOWN = r'''# Kaggle CPU latency notebook (protocol Amendment 6)
Before running: Settings > Accelerator = None (CPU only), Internet = On, Input = the private dataset with the repository bundle. Then use Save Version > Save & Run All (Commit). The notebook stops with a plain message on the first problem, and stops at once if a GPU is visible, because this notebook measures CPU latency only.'''

HELPERS_CPU = r'''
import os, sys, subprocess, shutil, json, re, time, gc, urllib.request
from pathlib import Path

if "llama_cpp" in sys.modules:
    raise RuntimeError("llama_cpp is already imported in this kernel. Use Run > Restart session, then Run All.")

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # no GPU may be used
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

try:
    smi = subprocess.run(["nvidia-smi", "-L"], text=True, capture_output=True)
    gpu_visible = smi.returncode == 0 and "GPU" in smi.stdout
except FileNotFoundError:
    gpu_visible = False
if gpu_visible:
    raise RuntimeError("A GPU is visible. This notebook measures CPU latency only: set Accelerator = None, then Restart session and Run All.")
free_gb = shutil.disk_usage("/kaggle/working").free / 1e9
assert free_gb >= 8, f"Only {free_gb:.1f} GB free in /kaggle/working; at least 8 GB are needed."
for url in ("https://huggingface.co", "https://pypi.org/simple/pip/"):
    try:
        urllib.request.urlopen(url, timeout=30).close()
    except Exception as exc:
        raise RuntimeError(f"No internet access to {url}. Turn Internet On in the notebook Settings. ({exc})") from exc
N_THREADS = os.cpu_count() or 1
LSCPU = subprocess.run(["lscpu"], text=True, capture_output=True).stdout
MEMORY = subprocess.run(["free", "-m"], text=True, capture_output=True).stdout
print("\n".join(LSCPU.splitlines()[:20]))
print(MEMORY)
print("logical CPUs / threads used:", N_THREADS)
print(sys.version)
'''

INSTALL_CPU = r'''
LLAMA_CPP_VERSION = "0.3.38"  # the prebuilt CPU wheel index has no 0.3.37 (the GPU runs used 0.3.37)
WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"
repo = Path("/kaggle/working/repo")
requirements = (repo / "requirements-kaggle.txt").read_text(encoding="utf-8").splitlines()
base_requirements = [line for line in requirements if not line.strip().lower().startswith("llama-cpp-python")]
if not any(line.strip().lower().startswith("llama-cpp-python") for line in requirements):
    raise AssertionError("requirements-kaggle.txt must declare llama-cpp-python")
base_file = Path("/kaggle/working/requirements-kaggle-no-llama.txt")
base_file.write_text("\n".join(base_requirements) + "\n", encoding="utf-8")
run_checked([sys.executable, "-m", "pip", "install", "-r", str(base_file)])
run_checked([sys.executable, "-m", "pip", "install", "--no-deps", "--only-binary=:all:",
             f"llama-cpp-python=={LLAMA_CPP_VERSION}", "--index-url", WHEEL_INDEX,
             "--extra-index-url", "https://pypi.org/simple"])
run_checked([sys.executable, "-m", "pip", "install", "diskcache", "typing-extensions"])
smoke = ("import numpy, sklearn, pandas, pyarrow, datasets, gguf, jinja2, huggingface_hub; "
         "print('imports ok', numpy.__version__, sklearn.__version__, datasets.__version__)")
code, out = run_streaming([sys.executable, "-c", smoke], env=os.environ.copy())
if code:
    raise RuntimeError("A required package failed to import after installation (see the message above). Restart the session and Run All; if it repeats, report the message.")
probe = "import llama_cpp; print('LLAMA_CPP', llama_cpp.__version__, llama_cpp.llama_supports_gpu_offload())"
code, out = run_streaming([sys.executable, "-c", probe], env=os.environ.copy())
if code or f"LLAMA_CPP {LLAMA_CPP_VERSION}" not in out:
    raise RuntimeError("CPU llama-cpp-python is not working: expected 'LLAMA_CPP " + LLAMA_CPP_VERSION + "'. Check that Internet is On, then Restart session and Run All.")
print("CPU llama.cpp verified in a fresh process.")
'''

ENV_CPU = r'''
import importlib.metadata as md
run_dir = Path("/kaggle/working/cpu_run")  # never deleted: the run is resumable
run_dir.mkdir(parents=True, exist_ok=True)
versions = {}
for pkg in ("llama-cpp-python", "numpy", "scikit-learn", "pandas", "pyarrow", "datasets", "gguf", "jinja2", "huggingface-hub"):
    try:
        versions[pkg] = md.version(pkg)
    except md.PackageNotFoundError:
        versions[pkg] = None
env_facts = {"python": sys.version, "accelerator": "none (CPU only)", "n_threads": N_THREADS,
             "lscpu_head": LSCPU.splitlines()[:25], "memory_mb": MEMORY, "package_versions": versions,
             "repo_commit": (Path("/kaggle/working/repo") / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()}
(run_dir / "env.json").write_text(json.dumps(env_facts, indent=2) + "\n", encoding="utf-8")
print(json.dumps(env_facts, indent=2))
'''

LOAD_TIME = r'''
repo = Path("/kaggle/working/repo")
load_probe = r"""
import inspect, json, sys, time
sys.path.insert(0, sys.argv[1])
from codes import hr_core
params = inspect.signature(hr_core.LlamaCppBackend.__init__).parameters
kwargs = {"n_gpu_layers": 0}
if "n_threads" in params:
    kwargs["n_threads"] = int(sys.argv[3])
started = time.perf_counter()
backend = hr_core.LlamaCppBackend(sys.argv[2], **kwargs)
print(json.dumps({"model_load_seconds": time.perf_counter() - started, "backend_kwargs": kwargs}))
"""
model_path = "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf"
code, output = run_streaming([sys.executable, "-c", load_probe, str(repo), model_path, str(N_THREADS)], cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("model load time measurement failed: see the output above")
load_info = json.loads(output.strip().splitlines()[-1])
(Path("/kaggle/working/cpu_run") / "load_time.json").write_text(json.dumps(load_info, indent=2) + "\n", encoding="utf-8")
print(load_info)
'''


def dataset_cell(name):
    return (
        'repo = Path("/kaggle/working/repo")\n'
        f'raw = Path("/kaggle/working/cpu_run/raw_{name}.jsonl")\n'
        'command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "' + name + '", '
        '"--conditions", "C1,C3,C4a,C4b,C5a,C5b", "--limit", "20", "--n-gpu-layers", "0", "--n-threads", str(N_THREADS), '
        '"--model-path", "/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf", "--out", str(raw), "--backend", "llama"]\n'
        "code, output = run_streaming(command, cwd=repo, env=os.environ.copy())\n"
        "if code:\n"
        f'    raise RuntimeError("CPU latency run failed for {name}: see the output above")\n'
    )


REPORT = r'''
repo = Path("/kaggle/working/repo")
run_dir = Path("/kaggle/working/cpu_run")
command = [sys.executable, "codes/analyze_results.py", "--raw", str(run_dir / "raw_truthfulqa.jsonl"), str(run_dir / "raw_fever.jsonl"), str(run_dir / "raw_halueval.jsonl"), "--out-dir", str(run_dir / "analysis")]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("time analysis failed: see the output above")
'''

ZIP = r'''
archive = shutil.make_archive("/kaggle/working/cpu_run", "zip", root_dir="/kaggle/working/cpu_run")
print(archive)
print("DOWNLOAD: /kaggle/working/cpu_run.zip from the Output tab of the saved version.")
'''

PARTS = [
    ("markdown", None, MARKDOWN),
    ("code", "Helpers and preflight checks (CPU only, internet, disk). Stops early with a clear message.", HELPERS_CPU),
    ("code", "Find and unpack the repository bundle, then identify its commit.", base.UNPACK),
    ("code", "Install dependencies and the pinned CPU llama.cpp wheel; verify it in a fresh process.", INSTALL_CPU),
    ("code", "Download the frozen GGUF file, check its manifest SHA-256 and link it into the repository.", base.MODEL),
    ("code", "Rebuild corpora to a separate audit and compare all corpus hashes.", base.CORPORA),
    ("code", "Run the complete unit suite before any generation.", base.UNIT_TESTS),
    ("code", "Create the CPU-run output folder and record the machine and software environment.", ENV_CPU),
    ("code", "Measure the model load time in a fresh process (cold start).", LOAD_TIME),
    ("code", "CPU latency subsample on TruthfulQA (first 20 eval items, resumable).", dataset_cell("truthfulqa")),
    ("code", "CPU latency subsample on FEVER (first 20 eval items, resumable).", dataset_cell("fever")),
    ("code", "CPU latency subsample on HaluEval (first 20 eval items, resumable).", dataset_cell("halueval")),
    ("code", "Time tables and paired time differences over the three raw result files.", REPORT),
    ("code", "Archive every CPU-run artifact.", ZIP),
]


def main():
    base.OUT_DIR.mkdir(parents=True, exist_ok=True)
    base.write_notebook(OUT, PARTS)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
