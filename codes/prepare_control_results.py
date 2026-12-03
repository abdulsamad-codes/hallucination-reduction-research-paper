"""Validate a downloaded C4e result archive, manifest it, and analyze it."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_control import DATASETS, analyze_rows, read_rows


def safe_members(archive):
    found = {}
    allowed = {"env.json"}
    for dataset in DATASETS:
        allowed.add(f"raw_{dataset}.jsonl")
        allowed.add(f"raw_{dataset}.jsonl.meta.json")
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe archive member path: {info.filename}")
        name = path.name
        if name not in allowed or info.is_dir():
            continue
        if name in found:
            raise ValueError(f"duplicate archive member basename: {name}")
        found[name] = info
    missing = sorted(allowed - set(found))
    if missing:
        raise ValueError(f"control archive missing required files: {missing}")
    return found


def prepare_archive(zip_path, out_dir, full_dir=None, exploratory_dir=None, expected_rows=500):
    zip_path, out_dir = Path(zip_path), Path(out_dir)
    full_dir = Path(full_dir) if full_dir else ROOT / "results" / "full"
    exploratory_dir = Path(exploratory_dir) if exploratory_dir else ROOT / "results" / "exploratory"
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    with zipfile.ZipFile(zip_path) as archive:
        members = safe_members(archive)
        for name, info in members.items():
            data = archive.read(info)
            (out_dir / name).write_bytes(data)
            entry = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            if name.endswith(".jsonl"):
                entry["rows"] = sum(1 for line in data.splitlines() if line.strip())
            entries[name] = entry

    control_rows = []
    for dataset in DATASETS:
        raw_path = out_dir / f"raw_{dataset}.jsonl"
        rows = read_rows(raw_path)
        if len(rows) != expected_rows:
            raise ValueError(f"{raw_path}: expected {expected_rows} rows, found {len(rows)}")
        if any(row.get("dataset") != dataset or row.get("condition") != "C4e" for row in rows):
            raise ValueError(f"{raw_path}: rows must all be dataset={dataset}, condition=C4e")
        identities = {row.get("identity_sha256") for row in rows}
        if len(identities) != expected_rows:
            raise ValueError(f"{raw_path}: expected {expected_rows} distinct items, found {len(identities)}")
        control_rows.extend(rows)

    manifest = {"description": "Amendment 10 C4e control outputs; hashes cover downloaded bytes.",
                "files": entries}
    (out_dir / "RAW_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    full_rows = [row for dataset in DATASETS for row in read_rows(full_dir / f"raw_{dataset}.jsonl")]
    exploratory_rows = [row for dataset in DATASETS for row in read_rows(exploratory_dir / f"raw_{dataset}.jsonl")]
    accuracy, comparisons = analyze_rows(control_rows, full_rows, exploratory_rows, out_dir / "analysis")
    return {"manifest": manifest, "accuracy_rows": accuracy, "comparison_rows": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path, help="Downloaded Kaggle control output zip")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/control")
    args = parser.parse_args()
    result = prepare_archive(args.zip_path, args.out_dir)
    print("C4e rows:", sum(entry.get("rows", 0) for name, entry in result["manifest"]["files"].items()
                            if name.endswith(".jsonl")))
    print("C4e accuracy rows:", len(result["accuracy_rows"]))
    print("C4e comparison rows:", len(result["comparison_rows"]))
    print("PREPARE CONTROL RESULTS: PASS")


if __name__ == "__main__":
    main()
