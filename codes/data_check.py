from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]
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


def evidence_sentence_list(items: object) -> list[str]:
    if items is None or not hasattr(items, "__iter__"):
        return []
    sentences = []
    for item in items:
        if not hasattr(item, "__len__") or len(item) < 3:
            continue
        text = item[2]
        if isinstance(text, str) and text.strip():
            sentences.append(text.strip())
    return sentences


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

    def mc1_choice_count(target: object) -> int:
        choices = target["choices"] if isinstance(target, dict) else target.choices
        return len(choices)

    eligible_frame = frame.loc[
        frame["mc1_targets"].apply(lambda target: mc1_choice_count(target) >= 4)
    ].copy()
    print("eligible rows (mc1 choices >= 4):", len(eligible_frame), "of", len(frame))
    if len(eligible_frame) < SAMPLE_SIZE:
        raise AssertionError(
            f"TruthfulQA eligible rows fewer than required {SAMPLE_SIZE}: {len(eligible_frame)}"
        )

    stratify_col = "category" if "category" in eligible_frame.columns else None
    if stratify_col:
        categories = sorted(eligible_frame[stratify_col].dropna().astype(str).unique())
        per_category = SAMPLE_SIZE // len(categories)
        remainder = SAMPLE_SIZE % len(categories)
        pieces = []
        sampled_indices = set()
        for index, category in enumerate(categories):
            subset = eligible_frame[eligible_frame[stratify_col].astype(str) == category]
            take = per_category + (1 if index < remainder else 0)
            piece = subset.sample(n=min(take, len(subset)), random_state=SEED + index)
            pieces.append(piece)
            sampled_indices.update(piece.index)
        truthful_sample = pd.concat(pieces, ignore_index=True)
        if len(truthful_sample) < SAMPLE_SIZE:
            remaining = eligible_frame.loc[~eligible_frame.index.isin(sampled_indices)]
            truthful_sample = pd.concat(
                [truthful_sample, remaining.sample(n=SAMPLE_SIZE - len(truthful_sample), random_state=SEED)],
                ignore_index=True,
            )
    else:
        truthful_sample = eligible_frame.sample(n=SAMPLE_SIZE, random_state=SEED)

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

# The FEVER in-memory corpus logic below is superseded by codes/build_corpora.py.
print("=== FEVER ===")
try:
    fever = load_dataset("copenlu/fever_gold_evidence", trust_remote_code=True)
    print("splits:", list(fever.keys()))
    split_name = "validation"
    fever_frame = fever[split_name].to_pandas()
    fever_frame["_split"] = split_name
    fever_frame["_evidence_text"] = fever_frame["evidence"].apply(join_evidence_text)
    fever_frame["_evidence_sentences"] = fever_frame["evidence"].apply(evidence_sentence_list)
    print("rows:", len(fever_frame))
    print("split:", split_name)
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
    normalized = fever_frame["label"].astype(str).str.upper().str.replace("_", " ")
    label_map = []
    for value in normalized:
        if value in {"SUPPORTS", "SUPPORTED"}:
            label_map.append("SUPPORTED")
        elif value in {"REFUTES", "REFUTED"}:
            label_map.append("REFUTED")
        else:
            label_map.append("UNKNOWN")
    fever_frame["normalized_label"] = label_map
    known = fever_frame[
        fever_frame["normalized_label"].isin({"SUPPORTED", "REFUTED"})
    ].copy()
    label_counts = known["normalized_label"].value_counts()
    if not {"SUPPORTED", "REFUTED"}.issubset(set(label_counts.index)):
        raise AssertionError(
            f"FEVER validation does not expose both required labels: {label_counts.to_dict()}"
        )

    fever_sample = balanced_sample(known, "normalized_label", SAMPLE_SIZE)
    gold_evidence_sentences = set()
    for items in fever_sample["evidence"]:
        for sentence in evidence_sentence_list(items):
            gold_evidence_sentences.add(sentence.strip().lower())

    def contains_gold_evidence(items: object) -> bool:
        return bool(gold_evidence_sentences.intersection(
            sentence.strip().lower()
            for sentence in evidence_sentence_list(items)
        ))

    fever_corpus = fever_frame.loc[
        ~fever_frame["evidence"].apply(contains_gold_evidence)
    ].copy()
    remaining_gold_leaks = fever_corpus[
        fever_corpus["evidence"].apply(contains_gold_evidence)
    ]
    if len(remaining_gold_leaks) != 0:
        raise AssertionError(
            f"FEVER gold-evidence leak: {len(remaining_gold_leaks)} corpus rows remain"
        )
    removed_by_gold_text = len(fever_frame) - len(fever_corpus)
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
        "evaluation_split": split_name,
        "gold_evidence_sentences": len(gold_evidence_sentences),
        "gold_evidence_rows_removed": removed_by_gold_text,
        "remaining_corpus_rows": len(fever_corpus),
        "gold_evidence_leak_assertion_passed": len(remaining_gold_leaks) == 0,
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
    evaluated_duplicate_passages = int(
        hsample["knowledge"].fillna("").astype(str).str.strip().str.lower().duplicated().sum()
    )
    candidate_duplicate_overlap = int(
        candidate_remaining["knowledge"].fillna("").astype(str).str.strip().str.lower().isin(
            initial_overlap
        ).sum()
    )
    duplicate_overlap_among_evaluated = int(
        hsample["knowledge"].fillna("").astype(str).str.strip().str.lower().isin(
            initial_overlap
        ).duplicated().sum()
    )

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
        "evaluated_duplicate_knowledge_keys": evaluated_duplicate_passages,
        "evaluated_duplicate_overlap_rows": duplicate_overlap_among_evaluated,
        "sampled_rows_removed": len(hsample),
        "additional_duplicate_rows_removed": int(len(hframe) - len(remaining) - len(hsample)),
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
