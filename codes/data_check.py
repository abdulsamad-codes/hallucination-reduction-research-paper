from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset


ROOT = Path(r"F:\Research Paper Work")
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "pilot"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLE_SIZE = 500


def save_example_csv(name: str, rows: list[dict]) -> Path:
    path = PROCESSED_DIR / f"{name}_500_seed{SEED}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def balanced_sample(df: pd.DataFrame, label_column: str, n: int) -> pd.DataFrame:
    counts = df[label_column].value_counts(dropna=False)
    if counts.empty:
        return df.sample(n=min(n, len(df)), random_state=SEED)

    labels = sorted(counts.index.astype(str).tolist())
    available = [label for label in labels if len(df[df[label_column].astype(str) == label]) > 0]
    per_label = n // len(available)
    remainder = n % len(available)

    pieces = []
    sampled_indices = set()
    for index, label in enumerate(available):
        subset = df[df[label_column].astype(str) == label]
        take = per_label + (1 if index < remainder else 0)
        piece = subset.sample(n=min(take, len(subset)), random_state=SEED + index)
        pieces.append(piece)
        sampled_indices.update(piece.index)
    sampled = pd.concat(pieces, ignore_index=True)
    if len(sampled) < n:
        remaining = df.loc[~df.index.isin(sampled_indices)]
        sampled = pd.concat(
            [sampled, remaining.sample(n=n - len(sampled), random_state=SEED)],
            ignore_index=True,
        )
    return sampled.sample(frac=1, random_state=SEED).reset_index(drop=True)


def join_evidence_text(items: object) -> str:
    if items is None or not hasattr(items, "__iter__"):
        return ""
    text_parts = []
    for item in items:
        if not hasattr(item, "__len__") or len(item) < 3:
            continue
        text = item[2]
        if isinstance(text, str) and text.strip():
            text_parts.append(text.strip())
    return " ".join(text_parts)


truthful_result = {}
halueval_result = {}
fever_result = {}

print("=== TruthfulQA (multiple_choice) ===")
try:
    truthful_url = (
        "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/"
        "multiple_choice/validation-00000-of-00001.parquet"
    )
    frame = pd.read_parquet(truthful_url)
    split_name = "validation"
    print("dataset:", "truthfulqa/truthful_qa")
    print("config:", "multiple_choice")
    print("splits:", [split_name])
    print("split:", split_name)
    print("rows:", len(frame))
    print("columns:", frame.columns.tolist())
    print("sample:", frame.iloc[0].to_dict())

    if "mc1_targets" not in frame.columns:
        raise KeyError("multiple-choice fields mc1_targets not found")

    stratify_col = "category" if "category" in frame.columns else None
    if stratify_col:
        categories = sorted(frame[stratify_col].dropna().astype(str).unique())
        per_category = SAMPLE_SIZE // len(categories)
        remainder = SAMPLE_SIZE % len(categories)
        pieces = []
        sampled_indices = set()
        for index, category in enumerate(categories):
            subset = frame[frame[stratify_col].astype(str) == category]
            take = per_category + (1 if index < remainder else 0)
            piece = subset.sample(n=min(take, len(subset)), random_state=SEED + index)
            pieces.append(piece)
            sampled_indices.update(piece.index)
        truthful_sample = pd.concat(pieces, ignore_index=True)
        if len(truthful_sample) < SAMPLE_SIZE:
            remaining = frame.loc[~frame.index.isin(sampled_indices)]
            truthful_sample = pd.concat(
                [truthful_sample, remaining.sample(n=SAMPLE_SIZE - len(truthful_sample), random_state=SEED)],
                ignore_index=True,
            )
    else:
        truthful_sample = frame.sample(n=min(SAMPLE_SIZE, len(frame)), random_state=SEED)

    truthful_sample = truthful_sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    truthful_path = save_example_csv("truthfulqa", truthful_sample.to_dict("records"))
    truthful_result = {
        "status": "ok",
        "rows": len(frame),
        "selected": len(truthful_sample),
        "columns": frame.columns.tolist(),
        "category_balance": (
            truthful_sample["category"].astype(str).value_counts().to_dict()
            if "category" in truthful_sample.columns
            else None
        ),
        "saved": str(truthful_path),
        "corpus_coverage": "unchecked: no verified TruthfulQA retrieval corpus was loaded",
    }
except Exception as exc:
    truthful_result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    print("ERROR:", truthful_result["error"])

print("=== FEVER ===")
try:
    fever = load_dataset("copenlu/fever_gold_evidence", trust_remote_code=True)
    print("splits:", list(fever.keys()))
    frames = []
    for split_name in fever.keys():
        frame = fever[split_name].to_pandas()
        frame["_split"] = split_name
        frame["_evidence_text"] = frame["evidence"].apply(join_evidence_text)
        frames.append(frame)
    fever_frame = pd.concat(frames, ignore_index=True)
    print("rows:", len(fever_frame))
    print("columns:", fever_frame.columns.tolist())
    print(
        "evidence_text_rows:",
        int(fever_frame["_evidence_text"].str.len().gt(0).sum()),
        "of",
        len(fever_frame),
    )
    print("label_balance:", fever_frame["label"].value_counts(dropna=False).to_dict())
    print("sample:", fever_frame.iloc[0].to_dict())

    supported = {"SUPPORTS", "Supported", "supported"}
    refuted = {"REFUTES", "Refuted", "refuted"}
    nei = {"NOT ENOUGH INFO", "NOT_ENOUGH_INFO", "NEI", "NotEnoughInfo"}
    normalized = fever_frame["label"].astype(str).str.upper().str.replace("_", " ")
    label_map = []
    for value in normalized:
        if value in {"SUPPORTS", "SUPPORTED"}:
            label_map.append("SUPPORTED")
        elif value in {"REFUTES", "REFUTED"}:
            label_map.append("REFUTED")
        elif value in {"NOT ENOUGH INFO", "NOTENOUGHINFO", "NEI"}:
            label_map.append("NOT ENOUGH INFO")
        else:
            label_map.append("UNKNOWN")
    fever_frame["normalized_label"] = label_map
    known = fever_frame[fever_frame["normalized_label"] != "UNKNOWN"].copy()
    label_counts = known["normalized_label"].value_counts()
    if not {"SUPPORTED", "REFUTED", "NOT ENOUGH INFO"}.issubset(set(label_counts.index)):
        raise AssertionError(
            f"FEVER does not expose all 3 required labels in loaded splits: {label_counts.to_dict()}"
        )

    fever_sample = balanced_sample(known, "normalized_label", SAMPLE_SIZE)
    fever_path = save_example_csv("fever", fever_sample.to_dict("records"))
    fever_result = {
        "status": "ok",
        "rows": len(fever_frame),
        "selected": len(fever_sample),
        "label_balance_full": fever_frame["normalized_label"].value_counts().to_dict(),
        "label_balance_selected": fever_sample["normalized_label"].value_counts().to_dict(),
        "columns": fever_frame.columns.tolist(),
        "saved": str(fever_path),
        "evidence_text_rows": int(fever_frame["_evidence_text"].str.len().gt(0).sum()),
        "gold_evidence_corpus_status": (
            "not audited: retrieval corpus has not been constructed"
        ),
    }
except Exception as exc:
    fever_result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    print("ERROR:", fever_result["error"])

print("=== HaluEval QA ===")
try:
    halueval = load_dataset("pminervini/HaluEval", "qa")
    print("splits:", list(halueval.keys()))
    split_name = "data" if "data" in halueval else sorted(halueval.keys())[0]
    hframe = halueval[split_name].to_pandas()
    hframe["_split"] = split_name
    print("rows:", len(hframe))
    print("columns:", hframe.columns.tolist())
    print("sample:", hframe.iloc[0].to_dict())

    required = {"knowledge", "question", "right_answer", "hallucinated_answer"}
    missing = required - set(hframe.columns)
    if missing:
        raise KeyError(f"missing HaluEval QA fields: {sorted(missing)}")

    hframe["_gold_key"] = (
        hframe["knowledge"].fillna("").astype(str).str.strip().str.lower()
        + "|"
        + hframe["right_answer"].fillna("").astype(str).str.strip().str.lower()
    )
    hframe["_class"] = "balanced_qr"
    hsample = hframe.sample(n=min(SAMPLE_SIZE, len(hframe)), random_state=SEED).copy()
    hpath = save_example_csv("halueval", hsample.to_dict("records"))

    evaluated_keys = set(hsample["_gold_key"].tolist())
    candidate_remaining = hframe.loc[~hframe["_gold_key"].isin(evaluated_keys)].copy()
    evaluated_passages = set(
        hsample["knowledge"].fillna("").astype(str).str.strip().str.lower()
    )
    candidate_passages = set(
        candidate_remaining["knowledge"].fillna("").astype(str).str.strip().str.lower()
    )
    initial_overlap = evaluated_passages.intersection(candidate_passages)
    remaining = candidate_remaining.loc[
        ~candidate_remaining["knowledge"].fillna("").astype(str).str.strip().str.lower().isin(
            evaluated_passages
        )
    ].copy()
    corpus_keys = set(
        remaining["knowledge"].fillna("").astype(str).str.strip().str.lower()
    )
    gold_passage_overlap = bool(evaluated_passages & corpus_keys)

    halueval_result = {
        "status": "ok",
        "rows": len(hframe),
        "selected": len(hsample),
        "class_balance_selected": {"right_answer_and_hallucinated_answer": len(hsample)},
        "columns": hframe.columns.tolist(),
        "saved": str(hpath),
        "leak_assertion_passed": not gold_passage_overlap,
        "initial_gold_passage_overlap_rows": int(
            candidate_remaining["knowledge"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(initial_overlap)
            .sum()
        ),
        "initial_gold_passage_overlap_unique": len(initial_overlap),
        "evaluated_gold_passages_removed": int(len(hframe) - len(remaining)),
        "remaining_corpus_rows": len(remaining),
    }
except Exception as exc:
    halueval_result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    print("ERROR:", halueval_result["error"])

summary = {
    "seed": SEED,
    "target_per_dataset": SAMPLE_SIZE,
    "truthfulqa": truthful_result,
    "fever": fever_result,
    "halueval": halueval_result,
}
summary_path = RESULTS_DIR / "data_check_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("=== SUMMARY ===")
print(json.dumps(summary, indent=2))
print("saved summary:", summary_path)
