"""Generate the separate Qwen2.5-7B model-size Kaggle notebook."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_notebook as base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

MODEL2 = r'''import hashlib
from huggingface_hub import HfApi, hf_hub_download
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
MODEL2_TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
DATASET = "truthfulqa"  # Edit this value to truthfulqa, fever, or halueval before running this cell.
ALLOWED_DATASETS = ("truthfulqa", "fever", "halueval")
if DATASET not in ALLOWED_DATASETS:
    raise ValueError(f"DATASET must be one of {ALLOWED_DATASETS}; got {DATASET!r}")
SELECTED_DATASET = DATASET
EXPECTED_ROWS = {"truthfulqa": 9500, "fever": 9500, "halueval": 10500}[SELECTED_DATASET]
repo = Path("/kaggle/working/repo")
run_dir = Path("/kaggle/working/results_model2") / SELECTED_DATASET
run_dir.mkdir(parents=True, exist_ok=True)
commit = (repo / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()
def assert_selected_dataset(cell_name):
    print(f"DATASET {cell_name}: {DATASET.upper()}")
    if DATASET != SELECTED_DATASET:
        raise RuntimeError(f"Dataset changed after Cell 6: selected={SELECTED_DATASET}, current={DATASET}; rerun Cell 6 before any model call")
    if run_dir.name != SELECTED_DATASET:
        raise RuntimeError(f"Output directory dataset mismatch: {run_dir}")

def assert_selected_provenance():
    provenance_path = run_dir / "model2_provenance.json"
    if not provenance_path.is_file():
        raise RuntimeError(f"Missing dataset provenance: {provenance_path}")
    saved = json.loads(provenance_path.read_text(encoding="utf-8"))
    if saved.get("dataset") != SELECTED_DATASET:
        raise RuntimeError(f"Refusing to archive dataset={saved.get('dataset')!r} under selected dataset={SELECTED_DATASET!r}")
    selected_prefixes = (f"raw_{SELECTED_DATASET}_", f"raw_{SELECTED_DATASET}.jsonl")
    wrong_raw = [p.name for p in run_dir.glob("raw_*.jsonl*")
                 if not p.name.startswith(selected_prefixes)]
    if wrong_raw:
        raise RuntimeError(f"Refusing to package raw files for another dataset: {wrong_raw}")

expected_raw_names = (f"raw_{SELECTED_DATASET}_sanity.jsonl", f"raw_{SELECTED_DATASET}.jsonl")
print(f"DATASET SELECTED: {SELECTED_DATASET.upper()}")
print("EXPECTED ROW COUNT:", EXPECTED_ROWS)
print("OUTPUT FILES:", ", ".join(expected_raw_names), "model2_provenance.json")
versions = {}
for package in ("llama-cpp-python", "numpy", "scikit-learn", "pandas", "datasets", "gguf", "jinja2", "huggingface-hub"):
    try: versions[package] = md.version(package)
    except md.PackageNotFoundError: versions[package] = None
input_root = Path("/kaggle/input")
resume_dirs = []
resume_archives = []
if input_root.exists():
    for provenance_file in sorted(input_root.rglob("model2_provenance.json")):
        saved = json.loads(provenance_file.read_text(encoding="utf-8"))
        if saved.get("dataset") != SELECTED_DATASET:
            print(f"IGNORING PRIOR OUTPUT FOR OTHER DATASET: {saved.get('dataset')!r} at {provenance_file.parent}")
        elif any(provenance_file.parent.glob(f"raw_{SELECTED_DATASET}*.jsonl")):
            resume_dirs.append(provenance_file.parent)
    from zipfile import ZipFile
    for archive_path in sorted(input_root.rglob("results_model2*.zip")):
        with ZipFile(archive_path) as archive:
            provenance_names = [name for name in archive.namelist() if name.endswith("model2_provenance.json")]
            if len(provenance_names) != 1:
                print(f"IGNORING PRIOR OUTPUT WITHOUT UNIQUE DATASET PROVENANCE: {archive_path}")
                continue
            saved = json.loads(archive.read(provenance_names[0]).decode("utf-8"))
        if saved.get("dataset") != SELECTED_DATASET:
            print(f"IGNORING PRIOR OUTPUT FOR OTHER DATASET: {saved.get('dataset')!r} at {archive_path}")
        else:
            resume_archives.append(archive_path)
resume_archives = [path for path in resume_archives if path.name == f"results_model2_{SELECTED_DATASET}.zip"]
if len(resume_dirs) > 1 or (not resume_dirs and len(resume_archives) > 1):
    raise RuntimeError(f"Attach only one prior {SELECTED_DATASET} model2 output (folder or results_model2_{SELECTED_DATASET}.zip)")
if resume_dirs:
    old_provenance = json.loads((resume_dirs[0] / "model2_provenance.json").read_text(encoding="utf-8"))
    if old_provenance.get("sha256") != model_sha256:
        raise RuntimeError("Resume output model SHA-256 differs from the downloaded 7B model")
    if old_provenance.get("chat_template_sha256") != MODEL2_TEMPLATE_SHA256:
        raise RuntimeError("Resume output is missing the pinned 7B chat-template identity")
    if old_provenance.get("dataset") != SELECTED_DATASET:
        raise RuntimeError("Resume output belongs to a different dataset")
    for old_raw in resume_dirs[0].glob(f"raw_{SELECTED_DATASET}*.jsonl*"):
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
    if old_provenance.get("chat_template_sha256") != MODEL2_TEMPLATE_SHA256:
        raise RuntimeError("Resume archive is missing the pinned 7B chat-template identity")
    if old_provenance.get("dataset") != SELECTED_DATASET:
        raise RuntimeError("Resume archive belongs to a different dataset")
    for old_raw in resume_dir.glob(f"raw_{SELECTED_DATASET}*.jsonl*"):
        shutil.copy2(old_raw, run_dir / old_raw.name)
    print("RESUMED FROM", resume_archives[0])
else:
    print("No prior results_model2.zip attached; starting new model2 outputs")
provenance = {"model": "Qwen2.5-7B-Instruct", "quantization": "Q4_K_M",
              "repository": MODEL2_REPOSITORY, "revision": MODEL2_REVISION,
              "filename": MODEL2_FILENAME, "sha256": model_sha256,
              "chat_template_sha256": MODEL2_TEMPLATE_SHA256,
              "expected_chat_template_sha256": MODEL2_TEMPLATE_SHA256,
              "observed_chat_template_sha256": None,
              "dataset": SELECTED_DATASET,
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
           "--expected-template-sha256", MODEL2_TEMPLATE_SHA256,
           "--model-repository", MODEL2_REPOSITORY,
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
seen_rows = set()
for dataset, expected_counts in expected.items():
    raw = run_dir / f"raw_{dataset}.jsonl"
    counts = Counter()
    if raw.is_file():
        for line in raw.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("dataset") == dataset:
                    row_key = (row.get("dataset"), row.get("condition"),
                               row.get("identity_sha256"), row.get("sample_index"))
                    if row_key in seen_rows:
                        failures.append((dataset, row.get("condition"), "duplicate row key"))
                    seen_rows.add(row_key)
                    counts[row.get("condition")] += 1
                    if row.get("model_sha256") != model_sha256:
                        failures.append((dataset, row.get("condition"), "model_sha256 mismatch"))
                    if row.get("chat_template_sha256") != MODEL2_TEMPLATE_SHA256:
                        failures.append((dataset, row.get("condition"), "chat_template_sha256 mismatch"))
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
archive = shutil.make_archive(f"/kaggle/working/results_model2_{DATASET}", "zip", root_dir=run_dir)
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
    ("code", "Choose one dataset and restore only its isolated results_model2 outputs.", OUTPUT),
    ("code", "Build and verify the three retrieval corpora before any 7B retrieval condition.", CORPUS_BUILD),
    ("code", "Sanity run: three C1 items for the selected dataset; inspect output before continuing.", '''
assert_selected_dataset("Cell 8 sanity")
sanity_raw = run_dir / f"raw_{DATASET}_sanity.jsonl"
started = time.perf_counter()
code, output = run_streaming([sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", DATASET,
    "--conditions", "C1", "--limit", "3", "--model-path", str(model_path),
    "--expected-model-sha256", model_sha256, "--expected-template-sha256", MODEL2_TEMPLATE_SHA256,
    "--model-repository", MODEL2_REPOSITORY,
    "--out", str(sanity_raw), "--backend", "llama", "--n-gpu-layers", "-1"], cwd=repo, env=os.environ.copy())
if code: raise RuntimeError("S4 sanity failed; stop before the full run and copy this cell output")
sanity_rows = [json.loads(line) for line in sanity_raw.read_text(encoding="utf-8").splitlines()]
if len(sanity_rows) != 3: raise AssertionError(f"Expected 3 sanity rows, found {len(sanity_rows)}")
print("SANITY DATASET:", DATASET)
print("SANITY FIRST THREE ITEM IDS:", [row.get("identity_sha256") for row in sanity_rows[:3]])
print("SANITY FIRST PROMPT PREFIX:", sanity_rows[0].get("rendered_prompt", "")[:80])
meta = json.loads(Path(str(sanity_raw) + ".meta.json").read_text(encoding="utf-8"))
template_hash = meta.get("chat_template_sha256")
print("SANITY TEMPLATE SHA-256:", template_hash)
print("SANITY MODEL SHA-256:", model_sha256)
print("SANITY N_CTX:", meta.get("n_ctx", 2048))
assert template_hash == MODEL2_TEMPLATE_SHA256, "7B template hash did not match its explicit pin"
longest = max(row["prompt_tokens"] for row in sanity_rows)
print("LONGEST SANITY PROMPT TOKENS:", longest)
assert longest + 16 <= 2048, f"sanity prompt plus max_tokens exceeds n_ctx: {longest}+16>2048"
elapsed = time.perf_counter() - started
print("SANITY SECONDS PER ITEM:", round(elapsed / 3, 2))
print("SANITY RAW OUTPUT:", sanity_rows[0]["raw_output"])
provenance["observed_chat_template_sha256"] = template_hash
(run_dir / "model2_provenance.json").write_text(json.dumps(provenance, indent=2) + "\\n", encoding="utf-8")
'''),
    ("code", "Run the selected dataset's 500-item evaluation; existing rows are skipped on resume.", '''
assert_selected_dataset("Cell 9 full run")
raw = run_dir / f"raw_{DATASET}.jsonl"
command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", DATASET,
           "--model-path", str(model_path), "--expected-model-sha256", model_sha256,
           "--expected-template-sha256", MODEL2_TEMPLATE_SHA256,
           "--model-repository", MODEL2_REPOSITORY,
           "--out", str(raw), "--backend", "llama", "--n-gpu-layers", "-1"]
def run_model2_checkpointed(command):
    proc = subprocess.Popen(command, cwd=repo, env=os.environ.copy(), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    lines = []
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
        if line.startswith("PROGRESS items="):
            checkpoint = shutil.make_archive(f"/kaggle/working/results_model2_{DATASET}",
                                             "zip", root_dir=run_dir)
            print("CHECKPOINT ZIP UPDATED", checkpoint)
    code = proc.wait()
    proc.stdout.close()
    return code, "".join(lines)
code, output = run_model2_checkpointed(command)
if code: raise RuntimeError(f"model2 {DATASET} run failed: see output above; attach this output when reporting")
'''),
    ("code", "Package whatever results exist now so partial work is downloadable.", '''
assert_selected_dataset("Cell 10 partial archive")
assert_selected_provenance()
archive = shutil.make_archive(f"/kaggle/working/results_model2_{DATASET}", "zip", root_dir=run_dir)
print("PARTIAL OR COMPLETE OUTPUT ZIP", archive)
'''),
    ("code", "Validate expected per-condition row counts, report results, and refresh the downloadable archive.", "assert_selected_dataset(\"Cell 11 validation and archive\")\nassert_selected_provenance()\n" + VALIDATE.replace('for dataset, expected_counts in expected.items():', 'for dataset, expected_counts in {DATASET: expected[DATASET]}.items():') + "\n" + FINAL),
]

if __name__ == "__main__":
    output = ROOT / "kaggle/s4_model2.ipynb"
    base.write_notebook(output, PARTS)
    print("wrote", output.relative_to(ROOT).as_posix())
