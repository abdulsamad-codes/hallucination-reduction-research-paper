"""Generate the three Amendment 11 Kaggle notebooks without executing them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_notebook as base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

COMMON = r'''import hashlib, json, os, sys, subprocess, importlib.metadata as md
from pathlib import Path
repo = Path("/kaggle/working/repo")
run_dir = Path(OUTPUT_DIR)
run_dir.mkdir(parents=True, exist_ok=True)
decision = json.loads((repo / "experiment_decisions.json").read_text())
model = Path("/kaggle/working/models/qwen2.5-3b-instruct-q4_k_m.gguf")
model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
assert model_sha == "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d", model_sha
commit = (repo / "REPO_COMMIT.txt").read_text().strip()
print("commit:", commit, "model sha256: PASS", model_sha, "GPU:", GPU_CSV)
'''

def run_cell(dataset, conditions, out_dir, limit=None, sanity=False):
    name = f"raw_{dataset}_{'sanity' if sanity else 'eval'}.jsonl"
    args = f'"--conditions", "{conditions}", '
    lim = f'"--limit", "{limit}", ' if limit else ""
    return f'''repo = Path("/kaggle/working/repo")
raw = Path("{out_dir}/{name}")
command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "{dataset}", {args}{lim}"--model-path", str(model), "--out", str(raw), "--backend", "llama"]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code: raise RuntimeError("run failed for {dataset}: see output")
if {str(sanity)}:
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    print("SANITY RAW OUTPUT:", rows[0]["raw_output"] if rows else "<no rows>")
'''

def finish(out_dir, rawnames):
    return f'''versions = {{}}
for package in ("llama-cpp-python", "numpy", "scikit-learn", "pandas", "datasets", "gguf", "jinja2", "huggingface-hub"):
    try: versions[package] = md.version(package)
    except md.PackageNotFoundError: versions[package] = None
counts = {{}}
for filename in {rawnames!r}:
    path = Path("{out_dir}") / filename
    if path.exists():
        for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip()):
            key = row["condition"]
            counts[key] = counts.get(key, 0) + 1
print("COMMIT", commit, "VERSIONS", json.dumps(versions), "GPU", GPU_CSV, "MODEL SHA256 PASS", model_sha)
print("ROW COUNTS PER CONDITION", json.dumps(counts, sort_keys=True))
'''

SETUP = [
    ("code", "GPU preflight, streaming logs and CUDA runtime helpers (original setup).", base.HELPERS),
    ("code", "Unpack the uploaded repository bundle and record its commit (original setup).", base.UNPACK),
    ("code", "Install the pinned llama-cpp-python 0.3.37 CUDA 12.4 GPU wheel (original setup).", base.INSTALL),
    ("code", "Download the frozen model, verify SHA-256 and link it into the repository (original setup).", base.MODEL),
    ("code", "Run repository tests in Kaggle before generation (original setup).", base.UNIT_TESTS),
]

PREFLIGHT = r'''import hashlib, json, subprocess, urllib.request
checks = []
def check(label, passed, fix):
    print(f"{label}: {'PASS' if passed else 'FAIL'} — {fix}")
    checks.append((label, passed))
bundle_ok = (repo / "REPO_COMMIT.txt").exists()
check("hr_repo.zip found", bundle_ok, "Attach the private code-package dataset containing hr_repo.zip.")
commit_value = (repo / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()
check("REPO_COMMIT.txt matches expected hash", commit_value == UNPACKED_COMMIT and len(commit_value) == 40,
      "Rebuild hr_repo.zip from the pushed commit and upload that package.")
gpu_ok = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).returncode == 0
check("GPU visible", gpu_ok, "Select GPU T4 in Notebook Settings, then restart the session.")
internet_ok = True
for host in ("https://huggingface.co", "https://huggingface.co/datasets"):
    try:
        request = urllib.request.Request(host, method="HEAD")
        urllib.request.urlopen(request, timeout=20).close()
    except Exception:
        internet_ok = False
check("Internet reachable", internet_ok, "Turn Internet On in Notebook Settings.")
try:
    import llama_cpp
    cuda_ok = llama_cpp.llama_supports_gpu_offload()
except Exception:
    cuda_ok = False
check("llama_cpp CUDA support", cuda_ok, "Restart and rerun the pinned GPU install cell; confirm Accelerator is GPU.")
actual_model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
model_ok = actual_model_hash == decision["model_file_sha256"] == "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
check("Model SHA-256", model_ok, "Re-download the public Qwen2.5-3B-Instruct Q4_K_M model and rerun its hash-check cell.")
if globals().get("S1_OPTIONAL_INPUTS", False):
    EXPLORATORY_RAW_DIR = Path("/kaggle/input/hr-exploratory-raw")
    optional_ok = all((EXPLORATORY_RAW_DIR / name).is_file() for name in ("raw_truthfulqa.jsonl", "raw_fever.jsonl", "raw_halueval.jsonl"))
    print("Optional exploratory inputs:", "PASS" if optional_ok else "SKIPPED (determinism check only)")
else:
    print("Optional inputs: SKIPPED (none required)")
if not all(ok for _, ok in checks):
    raise RuntimeError("Kaggle preflight failed. Apply the one-line fix printed for each failed check.")
'''

UNPACK_S2D = base.UNPACK + '\nUNPACKED_COMMIT = (repo / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()\n'
SETUP = [SETUP[0], ("code", "Unpack hr_repo.zip and confirm the committed revision.", UNPACK_S2D),
         SETUP[2], SETUP[3], ("code", "Fail-fast Kaggle environment, package, commit and model preflight.", PREFLIGHT), SETUP[4]]

S1_TIMING = r'''run_checked([sys.executable, "-m", "pip", "install", "rank_bm25"])
sys.path.insert(0, str(repo))
from codes import build_corpora, run_eval, hr_core
from rank_bm25 import BM25Okapi
import statistics, time
timing = {}
for dataset in run_eval.DATASETS:
    records = hr_core.load_corpus({"truthfulqa":"truthfulqa_gold_included", "fever":"fever_gold_included", "halueval":"halueval_gold_included"}[dataset])
    items = run_eval.load_indexed_items("eval", dataset)[:500]
    ours = hr_core.BM25Retriever(records)
    reference = BM25Okapi([record["text"].lower().split() for record in records])
    ours_ms, ref_ms = [], []
    for item in items:
        query = hr_core.query_text(dataset, item)
        start = time.perf_counter(); ours.retrieve(query, top_k=3); ours_ms.append((time.perf_counter()-start)*1000)
        start = time.perf_counter(); reference.get_top_n(query.lower().split(), [r["id"] for r in records], n=3); ref_ms.append((time.perf_counter()-start)*1000)
    def summary(values):
        q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")[:3]
        return {"median_ms": med, "iqr_ms": q3-q1, "queries": len(values)}
    timing[dataset] = {"project_bm25": summary(ours_ms), "rank_bm25": summary(ref_ms)}
(run_dir / "bm25_timing.json").write_text(json.dumps(timing, indent=2)+"\n")
print(json.dumps(timing, indent=2))
'''

S1_MANIFEST = r'''import hashlib
audit = json.loads((repo / "results/pilot/corpus_audit.json").read_text())
manifest = {name: {"sha256": value["jsonl_sha256"], "units": value.get("records", value.get("units"))}
            for name, value in audit["corpora"].items() if "gold_included" in name}
(run_dir / "gold_corpus_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
print(json.dumps(manifest, indent=2))
archive = shutil.make_archive("/kaggle/working/s1_gold_pools", "zip", root_dir=run_dir)
print("OUTPUT ZIP", archive)
'''

S1_PARTS = [("markdown", None, "# S1 — Gold-included corpora\nGPU T4, Internet On, persistent session; 500 eval items per dataset. Run the sanity cell before the long jobs."),
            ("code", "Enable optional exploratory input reporting.", 'S1_OPTIONAL_INPUTS = True')]
S1_PARTS += SETUP
S1_PARTS += [("code", "Create output folder and build gold-included corpora.", 'OUTPUT_DIR = "/kaggle/working/s1_gold_pools"\nrun_dir = Path(OUTPUT_DIR); run_dir.mkdir(parents=True, exist_ok=True)\nrepo = Path("/kaggle/working/repo")\ncode, output = run_streaming([sys.executable, "codes/build_corpora.py"], cwd=repo, env=os.environ.copy())\nif code: raise RuntimeError("corpus build failed")'),
             ("code", "Install rank_bm25 and compare BM25 query timings on 500 queries per dataset.", S1_TIMING)]
S1_COMMON = 'OUTPUT_DIR = "/kaggle/working/s1_gold_pools"\n' + COMMON
S1_PARTS.insert(len(SETUP) + 2, ("code", "Confirm commit, model hash and output context.", S1_COMMON))
S1_PARTS += [("code", "Sanity run: three TruthfulQA C4ag items; inspect raw output before continuing.", run_cell("truthfulqa", "C4ag", "/kaggle/working/s1_gold_pools", 3, True))]
for dataset in ("truthfulqa", "fever", "halueval"):
    S1_PARTS.append(("code", f"C4ag and C4bg on all 500 {dataset} items (resumable).", run_cell(dataset, "C4ag,C4bg", "/kaggle/working/s1_gold_pools")))
S1_PARTS += [("code", "Optional C4ta/C4td exact-match check; set EXPLORATORY_RAW_DIR or attach the private exploratory raw dataset.", r'''expected_names = ("raw_truthfulqa.jsonl", "raw_fever.jsonl", "raw_halueval.jsonl")
configured_raw_dir = os.environ.get("EXPLORATORY_RAW_DIR")
EXPLORATORY_RAW_DIR = Path(configured_raw_dir) if configured_raw_dir else None
if EXPLORATORY_RAW_DIR is None:
    input_root = Path("/kaggle/input")
    candidates = sorted(path.parent for path in input_root.glob("**/raw_truthfulqa.jsonl")) if input_root.exists() else []
    EXPLORATORY_RAW_DIR = next((candidate for candidate in candidates
                                if all((candidate / name).is_file() for name in expected_names)), None)
if EXPLORATORY_RAW_DIR is None:
    reason = "no directory with raw_truthfulqa.jsonl, raw_fever.jsonl and raw_halueval.jsonl found under /kaggle/input"
    DETERMINISM_STATUS = f"skipped: {reason}"
    report = {"status": DETERMINISM_STATUS, "expected": list(expected_names)}
else:
    expected_raw = [EXPLORATORY_RAW_DIR / name for name in expected_names]
    missing = [path.name for path in expected_raw if not path.is_file()]
    if missing:
        reason = f"missing expected files: {', '.join(missing)} in {EXPLORATORY_RAW_DIR}"
        DETERMINISM_STATUS = f"skipped: {reason}"
        report = {"status": DETERMINISM_STATUS, "directory": str(EXPLORATORY_RAW_DIR), "expected": list(expected_names)}
    else:
        hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in expected_raw}
        code, output = run_streaming([sys.executable, "codes/check_tfidf_determinism.py", "--raw", *map(str, expected_raw)], cwd=repo, env=os.environ.copy())
        if code: raise RuntimeError("determinism check failed")
        DETERMINISM_STATUS = "ran"
        report = {"status": DETERMINISM_STATUS, "directory": str(EXPLORATORY_RAW_DIR),
                  "input_sha256": hashes, "exact_match_output": output}
(run_dir / "tfidf_determinism.json").write_text(json.dumps(report, indent=2)+"\n")
print("DETERMINISM STATUS:", DETERMINISM_STATUS)
print(json.dumps(report, indent=2))'''),
              ("code", "Write hashes-only corpus manifest and zip results plus JSON reports.", S1_MANIFEST),
              ("code", "Print final commit, package versions, GPU, model check, determinism status and condition row counts.",
               finish("/kaggle/working/s1_gold_pools", [f"raw_{d}_eval.jsonl" for d in ("truthfulqa","fever","halueval")])
               .replace('print("ROW COUNTS PER CONDITION"', 'print("DETERMINISM STATUS", DETERMINISM_STATUS)\nprint("ROW COUNTS PER CONDITION"'))]

S2_PARTS = [("markdown", None, "# S2 — Voting robustness\nGPU T4, Internet On, persistent session; 500 eval items per dataset. Each dataset is a separate resume-safe process.")] + SETUP
S2_OUTPUT = r'''OUTPUT_DIR = "/kaggle/working/s2_voting"
run_dir = Path(OUTPUT_DIR); run_dir.mkdir(parents=True, exist_ok=True)
input_root = Path("/kaggle/input")
resume_dirs = sorted({path.parent for path in input_root.rglob("raw_truthfulqa_eval.jsonl")
                      if all((path.parent / f"raw_{dataset}_eval.jsonl").is_file()
                             for dataset in ("truthfulqa", "fever", "halueval"))}) if input_root.exists() else []
resume_archives = sorted(input_root.rglob("s2_voting.zip")) if input_root.exists() else []
if len(resume_dirs) > 1 or (not resume_dirs and len(resume_archives) > 1):
    raise RuntimeError("Attach only one complete prior S2 output (folder or s2_voting.zip)")
if resume_dirs:
    for old_raw in resume_dirs[0].glob("raw_*_eval.jsonl*"):
        shutil.copy2(old_raw, run_dir / old_raw.name)
    print("RESUMED FROM EXTRACTED OUTPUTS", resume_dirs[0])
elif resume_archives:
    from zipfile import ZipFile
    from pathlib import PurePosixPath
    with ZipFile(resume_archives[0]) as archive:
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe path in resume archive: {member.filename}")
        archive.extractall(run_dir)
    print("RESUMED FROM", resume_archives[0])
else:
    print("No prior S2 archive attached; starting a new output set")
'''
S2_PARTS.append(("code", "Create output folder and restore an optional prior S2 zip for resume.", S2_OUTPUT))
S2_PARTS.append(("code", "Confirm commit, model hash and output context.", COMMON))
S2_CORPUS_BUILD = r'''repo = Path("/kaggle/working/repo")
code, output = run_streaming([sys.executable, "codes/build_corpora.py"], cwd=repo, env=os.environ.copy())
if code:
    raise RuntimeError("Corpus build failed; see the output above and check Kaggle Internet/data access")
required_corpora = ("truthfulqa_general.jsonl", "fever_leakfree.jsonl", "halueval_leakfree.jsonl")
missing = [name for name in required_corpora if not (repo / "data/corpora" / name).is_file()]
if missing:
    raise RuntimeError(f"Corpus build incomplete; missing {missing}. Rerun codes/build_corpora.py")
print("RETRIEVAL CORPORA: PASS", ", ".join(required_corpora))'''
S2_PARTS.append(("code", "Build and verify BM25 corpora required by C5bkv before the sanity or full run.", S2_CORPUS_BUILD))
S2_KV_SANITY = r'''repo = Path("/kaggle/working/repo")
for condition in ("C3kv", "C5bkv"):
    raw = run_dir / f"raw_truthfulqa_sanity_{condition}.jsonl"
    command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", "truthfulqa",
               "--conditions", condition, "--limit", "3", "--model-path", str(model),
               "--out", str(raw), "--backend", "llama"]
    code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
    if code:
        raise RuntimeError(f"{condition} sanity run failed; see output")
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 15, f"{condition}: expected 15 rows, found {len(rows)}"
    flags = [row["cache_cleared"] for row in rows]
    print(condition, "cache_cleared flags:", flags)
    for item_id in {row["identity_sha256"] for row in rows}:
        item_rows = [row for row in rows if row["identity_sha256"] == item_id]
        assert len(item_rows) == 5, f"{condition}/{item_id}: missing sample row"
        assert [row["sample_index"] for row in item_rows] == list(range(5))
        assert [row["cache_cleared"] for row in item_rows] == [True, False, False, False, False]
        for row in item_rows:
            print(condition, item_id, row["sample_index"],
                  "cache_cleared=", row["cache_cleared"],
                  "reused_prefix_tokens=", row["reused_prefix_tokens"],
                  "cached_tokens=", row["cached_tokens"])
            assert row["cached_tokens"] < 2048, f"{condition}/{item_id}/{row['sample_index']}: context overflow"
            if condition == "C5bkv" and row["sample_index"] in {1, 2, 3, 4}:
                assert row["reused_prefix_tokens"] > 0.5 * row["prompt_tokens"], (
                    f"{condition}/{item_id}/{row['sample_index']}: prompt prefix was not reused"
                )
    assert all(row.get("state_reuse") is True for row in rows)
print("KV SANITY: PASS")'''
S2_PARTS.append(("code", "KV cache sanity: three TruthfulQA items each for C3kv and C5bkv; separate files, all five samples required.", S2_KV_SANITY))
for dataset in ("truthfulqa", "fever", "halueval"):
    S2_PARTS.append(("code", f"Resume only missing KV conditions C3kv/C5bkv on all 500 {dataset} items; completed C3r1/C3r2/C3t1 rows are preserved.", run_cell(dataset, "C3kv,C5bkv", "/kaggle/working/s2_voting")))
S2_VALIDATE = r'''from collections import Counter
expected_conditions = ("C3r1", "C3r2", "C3t1", "C3kv", "C5bkv")
validation = []
for dataset in ("truthfulqa", "fever", "halueval"):
    raw = run_dir / f"raw_{dataset}_eval.jsonl"
    counts = Counter()
    if raw.is_file():
        for line in raw.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("dataset") == dataset:
                    counts[row.get("condition")] += 1
    for condition in expected_conditions:
        count = counts[condition]
        passed = count == 2500
        validation.append((dataset, condition, count, passed))
for dataset, condition, count, passed in validation:
    print(f"{dataset}\t{condition}\t{count}\t{'PASS' if passed else 'FAIL'}")
if not all(passed for _, _, _, passed in validation):
    raise AssertionError("S2 incomplete: each dataset must have exactly 2500 rows for all five conditions")
print("S2 VALIDATION: PASS")
'''
S2_PARTS.append(("code", "Validate all five conditions on all datasets; fail loudly on missing or incomplete outputs.", S2_VALIDATE))
S2_PARTS.append(("code", "Zip the resumable voting outputs.", 'archive = shutil.make_archive("/kaggle/working/s2_voting", "zip", root_dir=run_dir)\nprint("OUTPUT ZIP", archive)'))
S2_PARTS.append(("code", "Print final commit, package versions, GPU, model check and condition row counts.", finish("/kaggle/working/s2_voting", [f"raw_{d}_eval.jsonl" for d in ("truthfulqa","fever","halueval")])) )

S3_PARTS = [("markdown", None, "# S3 — Chain-of-thought\nSet DATASET in Cell 7 before running downstream cells. Run this notebook once per dataset. GPU T4, Internet On, persistent session.")] + SETUP
S3_PARTS.append(("code", "Set DATASET here, then run this cell before downstream cells.", '''DATASET = "truthfulqa"  # Edit to truthfulqa, fever, or halueval, then rerun this cell and all later cells.
ALLOWED_DATASETS = ("truthfulqa", "fever", "halueval")
if DATASET not in ALLOWED_DATASETS:
    raise ValueError(f"DATASET must be one of {ALLOWED_DATASETS}; got {DATASET!r}")'''))
S3_OUTPUT = r'''if DATASET not in {"truthfulqa", "fever", "halueval"}:
    raise ValueError("DATASET must be truthfulqa, fever, or halueval")
SELECTED_DATASET = DATASET
EXPECTED_ROWS = 3000
OUTPUT_DIR = f"/kaggle/working/s3_cot_{DATASET}"
run_dir = Path(OUTPUT_DIR); run_dir.mkdir(parents=True, exist_ok=True)
def assert_s3_dataset(cell_name, require_provenance=False):
    print(f"DATASET {cell_name}: {DATASET.upper()}")
    if DATASET != SELECTED_DATASET or run_dir.name != f"s3_cot_{SELECTED_DATASET}":
        raise RuntimeError(f"Dataset changed after Cell 7: selected={SELECTED_DATASET}, current={DATASET}; rerun Cell 7 and Cell 8 before any model call")
    if require_provenance:
        provenance_path = run_dir / "s3_cot_provenance.json"
        if not provenance_path.is_file():
            raise RuntimeError(f"Missing selected-dataset provenance: {provenance_path}")
        saved = json.loads(provenance_path.read_text(encoding="utf-8"))
        if saved.get("dataset") != SELECTED_DATASET:
            raise RuntimeError(f"Refusing to use/package provenance dataset={saved.get('dataset')!r} for selected={SELECTED_DATASET!r}")
        wrong_raw = [p.name for p in run_dir.glob("raw_*.jsonl*")
                     if not p.name.startswith(f"raw_{SELECTED_DATASET}_")]
        if wrong_raw:
            raise RuntimeError(f"Refusing to package raw files for another dataset: {wrong_raw}")

print(f"DATASET SELECTED: {SELECTED_DATASET.upper()}")
print("EXPECTED ROW COUNT:", EXPECTED_ROWS)
print("OUTPUT FILES:", f"raw_{DATASET}_C1cot.jsonl", f"raw_{DATASET}_C3cot.jsonl", f"s3_cot_{DATASET}.zip")
provenance = {"dataset": DATASET, "expected_rows": EXPECTED_ROWS,
              "repo_commit": (Path("/kaggle/working/repo") / "REPO_COMMIT.txt").read_text(encoding="utf-8").strip()}
(run_dir / "s3_cot_provenance.json").write_text(json.dumps(provenance, indent=2) + chr(10), encoding="utf-8")
resume_name = f"s3_cot_{DATASET}.zip"
input_root = Path("/kaggle/input")
raw_name = f"raw_{DATASET}_C1cot.jsonl"
resume_dirs = []
resume_archives = []
if input_root.exists():
    for candidate in sorted(input_root.rglob("s3_cot_provenance.json")):
        saved = json.loads(candidate.read_text(encoding="utf-8"))
        if saved.get("dataset") != SELECTED_DATASET:
            print(f"IGNORING PRIOR OUTPUT FOR OTHER DATASET: {saved.get('dataset')!r} at {candidate.parent}")
        elif (candidate.parent / raw_name).is_file() and (candidate.parent / f"raw_{DATASET}_C3cot.jsonl").is_file():
            resume_dirs.append(candidate.parent)
    for candidate in sorted(input_root.rglob("s3_cot_*.zip")):
        if candidate.name != resume_name:
            print(f"IGNORING PRIOR OUTPUT FOR OTHER DATASET: {candidate.name}")
        else:
            resume_archives.append(candidate)
if len(resume_dirs) > 1 or (not resume_dirs and len(resume_archives) > 1):
    raise RuntimeError(f"Attach only one complete prior {DATASET} output (folder or {resume_name})")
if resume_dirs:
    for old_raw in resume_dirs[0].glob(f"raw_{DATASET}_C*jsonl*"):
        shutil.copy2(old_raw, run_dir / old_raw.name)
    print("RESUMED FROM EXTRACTED OUTPUTS", resume_dirs[0])
elif resume_archives:
    from zipfile import ZipFile
    from pathlib import PurePosixPath
    with ZipFile(resume_archives[0]) as archive:
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe path in resume archive: {member.filename}")
        provenance_members = [name for name in archive.namelist() if name.endswith("s3_cot_provenance.json")]
        if len(provenance_members) != 1:
            raise RuntimeError(f"Prior archive must contain exactly one s3_cot_provenance.json: {resume_archives[0]}")
        saved = json.loads(archive.read(provenance_members[0]).decode("utf-8"))
        if saved.get("dataset") != SELECTED_DATASET:
            raise RuntimeError(f"Prior archive dataset {saved.get('dataset')!r} does not match {SELECTED_DATASET!r}")
        archive.extractall(run_dir)
    print("RESUMED FROM", resume_archives[0])
else:
    print(f"No prior {resume_name} attached; starting a new run")
'''
S3_PARTS.append(("code", "Lock the selected dataset, restore its prior zip if attached, and set the isolated output path.", S3_OUTPUT))
S3_PARTS.append(("code", "Confirm commit, model hash and output context.", 'assert_s3_dataset("Cell 9 preflight")\n' + COMMON))
S3_PARTS.append(("code", "Sanity run: three C1cot items for DATASET; inspect raw output before continuing.", r'''assert_s3_dataset("Cell 10 sanity")
raw = run_dir / f"raw_{DATASET}_sanity.jsonl"
command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", DATASET, "--conditions", "C1cot", "--limit", "3", "--model-path", str(model), "--out", str(raw), "--backend", "llama"]
code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
if code: raise RuntimeError("sanity run failed")
rows = [json.loads(line) for line in raw.read_text().splitlines()]
print("SANITY RAW OUTPUT:", rows[0]["raw_output"] if rows else "<no rows>")'''))
S3_PARTS.append(("code", "Run C1cot then C3cot for the selected dataset; resume existing rows.", r'''assert_s3_dataset("Cell 11 full run", require_provenance=True)
for condition in ("C1cot", "C3cot"):
    raw = run_dir / f"raw_{DATASET}_{condition}.jsonl"
    command = [sys.executable, "codes/run_eval.py", "--split", "eval", "--dataset", DATASET, "--conditions", condition,
               "--model-path", str(model), "--out", str(raw), "--backend", "llama"]
    code, output = run_streaming(command, cwd=repo, env=os.environ.copy())
    if code: raise RuntimeError(f"{condition} failed; see output")'''))
S3_PARTS.append(("code", "Archive this dataset's CoT results.", 'assert_s3_dataset("Cell 12 archive", require_provenance=True)\narchive = shutil.make_archive(f"/kaggle/working/s3_cot_{DATASET}", "zip", root_dir=run_dir)\nprint("OUTPUT ZIP", archive)'))
S3_FINISH = finish("/kaggle/working/s3_cot_truthfulqa", ["raw_truthfulqa_C1cot.jsonl", "raw_truthfulqa_C3cot.jsonl"])
S3_FINISH = S3_FINISH.replace('Path("/kaggle/working/s3_cot_truthfulqa")', 'Path(f"/kaggle/working/s3_cot_{DATASET}")')
S3_FINISH = S3_FINISH.replace("'raw_truthfulqa_C1cot.jsonl'", 'f"raw_{DATASET}_C1cot.jsonl"').replace("'raw_truthfulqa_C3cot.jsonl'", 'f"raw_{DATASET}_C3cot.jsonl"')
S3_PARTS.append(("code", "Print final commit, package versions, GPU, model check and condition row counts.", 'assert_s3_dataset("Cell 13 final summary", require_provenance=True)\n' + S3_FINISH))

for filename, parts in (("s1_gold_pools.ipynb", S1_PARTS), ("s2_voting.ipynb", S2_PARTS), ("s3_cot.ipynb", S3_PARTS)):
    base.write_notebook(ROOT / "kaggle" / filename, parts)
    print("wrote kaggle/" + filename)
