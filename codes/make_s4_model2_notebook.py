"""Generate the separate Qwen2.5-7B model-size Kaggle notebook."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_notebook as base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

MODEL2 = r'''from huggingface_hub import HfApi, hf_hub_download
MODEL2_REPOSITORY = "lmstudio-community/Qwen2.5-7B-Instruct-GGUF"
MODEL2_FILENAME = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
MODEL2_REVISION = HfApi(token=False).model_info(MODEL2_REPOSITORY).sha
model_path = Path(hf_hub_download(repo_id=MODEL2_REPOSITORY, filename=MODEL2_FILENAME,
                                  revision=MODEL2_REVISION,
                                  local_dir="/kaggle/working/models_model2", token=False))
assert model_path.name == MODEL2_FILENAME, model_path
model_digest = hashlib.sha256()
with model_path.open("rb") as model_stream:
    for block in iter(lambda: model_stream.read(8 * 1024 * 1024), b""):
        model_digest.update(block)
model_sha256 = model_digest.hexdigest()
os.environ["HR_MODEL_PATH"] = str(model_path)
print("MODEL2 source:", MODEL2_REPOSITORY, MODEL2_REVISION)
print("MODEL2 file:", model_path.name, "bytes:", model_path.stat().st_size)
print("MODEL2 SHA-256:", model_sha256)
'''

OUTPUT = r'''from datetime import datetime, timezone
import importlib.metadata as md
repo = Path("/kaggle/working/repo")
run_dir = Path("/kaggle/working/results_model2")
run_dir.mkdir(parents=True, exist_ok=True)
commit = (repo / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()
versions = {}
for package in ("llama-cpp-python", "numpy", "scikit-learn", "pandas", "datasets", "gguf", "jinja2", "huggingface-hub"):
    try: versions[package] = md.version(package)
    except md.PackageNotFoundError: versions[package] = None
input_root = Path("/kaggle/input")
resume_dirs = sorted({path.parent for path in input_root.rglob("model2_provenance.json")
                      if any(path.parent.glob("raw_*.jsonl"))}) if input_root.exists() else []
resume_archives = sorted(input_root.rglob("results_model2.zip")) if input_root.exists() else []
if len(resume_dirs) > 1 or (not resume_dirs and len(resume_archives) > 1):
    raise RuntimeError("Attach only one prior model2 output (folder or results_model2.zip)")
if resume_dirs:
    old_provenance = json.loads((resume_dirs[0] / "model2_provenance.json").read_text(encoding="utf-8"))
    if old_provenance.get("sha256") != model_sha256:
        raise RuntimeError("Resume output model SHA-256 differs from the downloaded 7B model")
    for old_raw in resume_dirs[0].glob("raw_*.jsonl*"):
        shutil.copy2(old_raw, run_dir / old_raw.name)
    print("RESUMED FROM EXTRACTED OUTPUTS", resume_dirs[0])
elif resume_archives:
    from zipfile import ZipFile
    from pathlib import PurePosixPath
    resume_dir = Path("/kaggle/working/model2_resume")
    if resume_dir.exists(): shutil.rmtree(resume_dir)
    resume_dir.mkdir(parents=True)
    with ZipFile(resume_archives[0]) as archive:
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe path in resume archive: {member.filename}")
        archive.extractall(resume_dir)
    old_provenance_path = resume_dir / "model2_provenance.json"
    if not old_provenance_path.is_file():
        raise RuntimeError("Resume archive is missing model2_provenance.json")
    old_provenance = json.loads(old_provenance_path.read_text(encoding="utf-8"))
    if old_provenance.get("sha256") != model_sha256:
        raise RuntimeError("Resume archive model SHA-256 differs from the downloaded 7B model")
    for old_raw in resume_dir.glob("raw_*.jsonl*"):
        shutil.copy2(old_raw, run_dir / old_raw.name)
    print("RESUMED FROM", resume_archives[0])
else:
    print("No prior results_model2.zip attached; starting new model2 outputs")
provenance = {"model": "Qwen2.5-7B-Instruct", "quantization": "Q4_K_M",
              "repository": MODEL2_REPOSITORY, "revision": MODEL2_REVISION,
              "filename": MODEL2_FILENAME, "sha256": model_sha256,
              "repo_commit": commit, "created_utc": datetime.now(timezone.utc).isoformat(),
              "llama_cpp_python": versions["llama-cpp-python"], "gpu": GPU_CSV,
              "n_ctx": 2048, "n_gpu_layers": -1}
(run_dir / "model2_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
(run_dir / "environment.json").write_text(json.dumps({"versions": versions, "gpu": GPU_CSV,
    "repo_commit": commit, "model_sha256": model_sha256}, indent=2) + "\n", encoding="utf-8")
'''

def run_cell(dataset: str, limit: int | None = None) -> str:
    limit_arg = f'"--limit", "{limit}", ' if limit is not None else ""
    return f'''raw = run_dir / "raw_{dataset}.jsonl"
command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "{dataset}",
           {limit_arg}"--model-path", str(model_path), "--expected-model-sha256", model_sha256,
           "--out", str(raw), "--backend", "llama", "--n-gpu-layers", "-1"]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code: raise RuntimeError("model2 {dataset} run failed: see the output above")
'''

VALIDATE = r'''from collections import Counter
expected = {
    "truthfulqa": {"C1": 500, "C2": 500, "C3": 2500, "C4a": 500, "C4b": 500, "C5a": 2500, "C5b": 2500},
    "fever": {"C1": 500, "C2": 500, "C3": 2500, "C4a": 500, "C4b": 500, "C5a": 2500, "C5b": 2500},
    "halueval": {"C1": 500, "C1s": 500, "C2": 500, "C3": 2500, "C4a": 500, "C4b": 500,
                 "C5a": 2500, "C5b": 2500, "C6": 500},
}
failures = []
for dataset, expected_counts in expected.items():
    raw = run_dir / f"raw_{dataset}.jsonl"
    counts = Counter()
    if raw.is_file():
        for line in raw.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("dataset") == dataset:
                    counts[row.get("condition")] += 1
    for condition, required in expected_counts.items():
        actual = counts[condition]
        passed = actual == required
        print(f"{dataset}\t{condition}\t{actual}/{required}\t{'PASS' if passed else 'FAIL'}")
        if not passed:
            failures.append((dataset, condition, actual, required))
if failures:
    raise AssertionError(f"Model2 output incomplete: {failures}")
print("MODEL2 OUTPUT VALIDATION: PASS")
'''

FINAL = r'''print("COMMIT", commit, "MODEL2 SHA-256", model_sha256, "GPU", GPU_CSV)
print("SOFTWARE VERSIONS", json.dumps(versions, sort_keys=True))
print("MODEL2 OUTPUT DIRECTORY", run_dir)
archive = shutil.make_archive("/kaggle/working/results_model2", "zip", root_dir=run_dir)
print("MODEL2 OUTPUT ZIP", archive)
'''

CORPUS_BUILD = r'''repo = Path("/kaggle/working/repo")
code, output = run_streaming([sys.executable, "codes/build_corpora.py"], cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("Corpus build failed; see the output above and check Kaggle Internet/data access")
required_corpora = ("truthfulqa_general.jsonl", "fever_leakfree.jsonl", "halueval_leakfree.jsonl")
missing = [name for name in required_corpora if not (repo / "data/corpora" / name).is_file()]
if missing:
    raise RuntimeError(f"Corpus build incomplete; missing {missing}. Rerun codes/build_corpora.py")
print("RETRIEVAL CORPORA: PASS", ", ".join(required_corpora))'''

PARTS = [
    ("markdown", None, "# S4 — Qwen2.5-7B-Instruct Q4_K_M model-size extension\nSeparate output directory: results_model2/. Do not combine with the 3B results. Runs the default evaluation conditions on the frozen 500 items per dataset."),
    ("code", "GPU and internet preflight helpers.", base.HELPERS),
    ("code", "Unpack hr_repo.zip and record its committed revision.", base.UNPACK),
    ("code", "Install the pinned CUDA 12 llama.cpp runtime and verify GPU offload.", base.INSTALL),
    ("code", "Run repository unit tests before model generation.", base.UNIT_TESTS),
    ("code", "Download the single-file 7B Q4_K_M model from a pinned source revision and record its SHA-256.", MODEL2),
    ("code", "Create the isolated results_model2 output directory and save provenance.", OUTPUT),
    ("code", "Build and verify the three retrieval corpora before any 7B retrieval condition.", CORPUS_BUILD),
    ("code", "Sanity run: three TruthfulQA C1 items; inspect output before continuing.", run_cell("truthfulqa", 3) + '''
rows = [json.loads(line) for line in (run_dir / "raw_truthfulqa.jsonl").read_text(encoding="utf-8").splitlines()]
print("SANITY RAW OUTPUT:", rows[0]["raw_output"] if rows else "<no rows>")
'''),
    ("code", "Full 500-item TruthfulQA run (resumable).", run_cell("truthfulqa")),
    ("code", "Full 500-item FEVER run (resumable).", run_cell("fever")),
    ("code", "Full 500-item HaluEval run (resumable).", run_cell("halueval")),
    ("code", "Validate expected condition row counts and archive the isolated 7B outputs.", VALIDATE + "\n" + FINAL),
]

if __name__ == "__main__":
    output = ROOT / "kaggle/s4_model2.ipynb"
    base.write_notebook(output, PARTS)
    print("wrote", output.relative_to(ROOT).as_posix())
