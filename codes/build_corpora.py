from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpora"
RESULTS_PATH = ROOT / "results" / "pilot" / "corpus_audit.json"
TRUTHFULQA_URL = (
    "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/"
    "multiple_choice/validation-00000-of-00001.parquet"
)


def as_text(value: Any) -> str:
    """Convert dataset scalars to text while treating null values as empty."""
    if value is None:
        return ""
    if not isinstance(value, str) and pd.isna(value):
        return ""
    return str(value)


def normalize_key(text: str) -> str:
    """Normalize comparison keys exactly as the corpus protocol specifies."""
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.split()).lower()


def legacy_identity_text(text: Any) -> str:
    """Reproduce the earlier index-file identity normalization for validation."""
    return " ".join(as_text(text).strip().lower().split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evidence_texts(items: Any) -> list[str]:
    """Read evidence text from item index 2; page and sentence IDs are ignored."""
    if items is None or not hasattr(items, "__iter__"):
        return []
    extracted = []
    for item in items:
        if not hasattr(item, "__len__") or len(item) < 3:
            continue
        text = item[2]
        if isinstance(text, str) and normalize_key(text):
            extracted.append(text)
    return extracted


def load_index_section(path: Path, dataset_name: str) -> dict[str, Any]:
    """Find one saved dataset selection and fail if its section is missing."""
    document = json.loads(path.read_text(encoding="utf-8"))
    for section in document["datasets"]:
        if section["dataset"] == dataset_name:
            return section
    raise KeyError(f"{dataset_name} section missing from {path}")


def selected_rows(frame: pd.DataFrame, section: dict[str, Any]) -> list[pd.Series]:
    """Resolve stored split row positions without changing their order."""
    result = []
    for item in section["items"]:
        position = int(item["row_position"])
        row = frame.iloc[position]
        result.append(row)
    return result


def validate_identity(expected: dict[str, Any], actual: str, label: str) -> None:
    """Catch source-row drift before using an index against a loaded dataset."""
    if expected["identity_sha256"] != actual:
        raise AssertionError(
            f"Index identity mismatch for {label}, row {expected['row_position']}"
        )


def make_records(pool: dict[str, str], source: str) -> list[dict[str, Any]]:
    """Create stable-ID records in normalized-key order."""
    return [
        {
            "id": f"{source}:{sha256_text(key)}",
            "text": pool[key],
            "key": key,
            "source": source,
        }
        for key in sorted(pool)
    ]


def add_normalized_gold(base_records: list[dict[str, Any]], gold_texts: list[str], source: str) -> list[dict[str, Any]]:
    """Union a base corpus with normalized gold text, retaining one deterministic record per key."""
    pool = {record["key"]: record["text"] for record in base_records}
    for text in gold_texts:
        value = as_text(text)
        key = normalize_key(value)
        if key:
            pool.setdefault(key, value)
    return make_records(pool, source)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    """Write deterministic compact JSONL with explicit UTF-8 and LF bytes."""
    content = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    )
    encoded = content.encode("utf-8")
    if b"\r" in encoded:
        raise AssertionError(f"CR byte found in JSONL output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def text_length_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate character-count quantiles from stored text, not normalized keys."""
    lengths = np.asarray([len(record["text"]) for record in records], dtype=np.int64)
    quantiles = np.quantile(lengths, [0, 0.5, 0.95, 0.99, 1], method="linear")
    return {
        "min": int(quantiles[0]),
        "p50": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "p99": float(quantiles[3]),
        "max": int(quantiles[4]),
        "count_over_600_chars": int(np.count_nonzero(lengths > 600)),
    }


def corpus_audit_entry(
    records: list[dict[str, Any]],
    file_path: Path,
    sha256: str,
    *,
    gold_keys: dict[str, int],
    removal_counts: dict[str, int],
    assertions: dict[str, bool],
) -> dict[str, Any]:
    """Assemble common, comparable statistics for each persisted corpus."""
    return {
        "file": file_path.relative_to(ROOT).as_posix(),
        "record_count": len(records),
        "jsonl_sha256": sha256,
        "text_length_chars": text_length_stats(records),
        "gold_keys_counts": gold_keys,
        "removal_counts": removal_counts,
        "assertions": assertions,
    }


def main(audit_out: Path | None = None) -> None:
    eval_path = DATA_DIR / "eval_indices.json"
    pilot_path = DATA_DIR / "pilot_indices.json"
    fever_eval_idx = load_index_section(eval_path, "fever")
    fever_pilot_idx = load_index_section(pilot_path, "fever")
    halu_eval_idx = load_index_section(eval_path, "halueval")
    halu_pilot_idx = load_index_section(pilot_path, "halueval")
    truthful_eval_idx = load_index_section(eval_path, "truthfulqa")
    truthful_pilot_idx = load_index_section(pilot_path, "truthfulqa")

    # Load FEVER's existing source and validation split, preserving source row order.
    fever_source = load_dataset(
        "copenlu/fever_gold_evidence",
        trust_remote_code=True,
    )
    fever_split = "validation"
    fever_frame = fever_source[fever_split].to_pandas()
    fever_eval_rows = selected_rows(fever_frame, fever_eval_idx)
    fever_pilot_rows = selected_rows(fever_frame, fever_pilot_idx)

    # Verify every stored FEVER row position still resolves to its indexed source item.
    for section, rows, label in (
        (fever_eval_idx, fever_eval_rows, "FEVER eval"),
        (fever_pilot_idx, fever_pilot_rows, "FEVER pilot"),
    ):
        for expected, row in zip(section["items"], rows):
            legacy = f"{as_text(row['id'])}|{legacy_identity_text(row['claim'])}"
            validate_identity(expected, sha256_text(legacy), label)

    # Preserve the first source spelling for each key; source iteration is deterministic.
    fever_pool: dict[str, str] = {}
    fever_occurrences: Counter[str] = Counter()
    for evidence in fever_frame["evidence"]:
        for text in evidence_texts(evidence):
            key = normalize_key(text)
            fever_occurrences[key] += 1
            fever_pool.setdefault(key, text)

    def row_gold_keys(rows: list[pd.Series]) -> tuple[set[str], int]:
        keys: set[str] = set()
        claims_without_gold = 0
        for row in rows:
            texts = evidence_texts(row["evidence"])
            row_keys = {normalize_key(text) for text in texts}
            if not row_keys:
                claims_without_gold += 1
            keys.update(row_keys)
        return keys, claims_without_gold

    fever_eval_gold, eval_claims_without_gold = row_gold_keys(fever_eval_rows)
    fever_pilot_gold, _ = row_gold_keys(fever_pilot_rows)
    fever_all_gold = fever_eval_gold | fever_pilot_gold
    fever_closed_records = make_records(fever_pool, "fever")
    fever_leakfree_pool = {
        key: text for key, text in fever_pool.items() if key not in fever_all_gold
    }
    fever_leakfree_records = make_records(fever_leakfree_pool, "fever")
    fever_removed_keys = set(fever_pool) & fever_all_gold

    # Load HaluEval and resolve the eval/pilot rows from their saved source positions.
    halu_source = load_dataset("pminervini/HaluEval", "qa")
    halu_split = "data" if "data" in halu_source else sorted(halu_source.keys())[0]
    halu_frame = halu_source[halu_split].to_pandas()
    halu_eval_rows = selected_rows(halu_frame, halu_eval_idx)
    halu_pilot_rows = selected_rows(halu_frame, halu_pilot_idx)

    # Recreate the stable identity formula stored for each HaluEval index row.
    def halu_identity(row: pd.Series) -> str:
        fields = [
            legacy_identity_text(row["knowledge"]),
            legacy_identity_text(row["question"]),
            legacy_identity_text(row["right_answer"]),
            legacy_identity_text(row["hallucinated_answer"]),
        ]
        return sha256_text(json.dumps(fields, ensure_ascii=False, separators=(",", ":")))

    for section, rows, label in (
        (halu_eval_idx, halu_eval_rows, "HaluEval eval"),
        (halu_pilot_idx, halu_pilot_rows, "HaluEval pilot"),
    ):
        for expected, row in zip(section["items"], rows):
            validate_identity(expected, halu_identity(row), label)

    # Count every source occurrence while retaining one text record per normalized passage.
    halu_pool: dict[str, str] = {}
    halu_occurrences: Counter[str] = Counter()
    for passage in halu_frame["knowledge"]:
        text = as_text(passage)
        key = normalize_key(text)
        if not key:
            continue
        halu_occurrences[key] += 1
        halu_pool.setdefault(key, text)

    halu_eval_keys = {normalize_key(as_text(row["knowledge"])) for row in halu_eval_rows}
    halu_pilot_keys = {normalize_key(as_text(row["knowledge"])) for row in halu_pilot_rows}
    halu_eval_keys.discard("")
    halu_pilot_keys.discard("")
    halu_all_keys = halu_eval_keys | halu_pilot_keys
    halu_removed_keys = set(halu_pool) & halu_all_keys
    halu_removed_occurrences = sum(halu_occurrences[key] for key in halu_removed_keys)
    halu_leakfree_pool = {
        key: text for key, text in halu_pool.items() if key not in halu_all_keys
    }
    halu_leakfree_records = make_records(halu_leakfree_pool, "halueval")

    # Build the separate TruthfulQA answer list from its generation configuration.
    truthful_mc = pd.read_parquet(TRUTHFULQA_URL)
    truthful_mc["_source_position"] = truthful_mc.index.astype(int)
    for section, label in (
        (truthful_eval_idx, "TruthfulQA eval"),
        (truthful_pilot_idx, "TruthfulQA pilot"),
    ):
        for expected in section["items"]:
            row = truthful_mc.iloc[int(expected["row_position"])]
            validate_identity(
                expected,
                sha256_text(legacy_identity_text(row["question"])),
                label,
            )
    truthful_questions = {
        item["identity_sha256"]
        for section in (truthful_eval_idx, truthful_pilot_idx)
        for item in section["items"]
    }
    truthful_generation = load_dataset(
        "truthfulqa/truthful_qa",
        "generation",
    )
    generation_split = (
        "validation"
        if "validation" in truthful_generation
        else sorted(truthful_generation.keys())[0]
    )
    generation_frame = truthful_generation[generation_split].to_pandas()
    required_answer_fields = {"question", "best_answer", "correct_answers"}
    missing_answer_fields = required_answer_fields - set(generation_frame.columns)
    if missing_answer_fields:
        raise KeyError(f"TruthfulQA generation fields missing: {sorted(missing_answer_fields)}")
    answers_by_question: dict[str, set[str]] = defaultdict(set)
    for _, row in generation_frame.iterrows():
        question_id = sha256_text(legacy_identity_text(row["question"]))
        if question_id not in truthful_questions:
            continue
        answers_by_question[question_id].update(
            answer for answer in [as_text(row["best_answer"])] if normalize_key(answer)
        )
        correct_answers = row["correct_answers"]
        if isinstance(correct_answers, (list, tuple, np.ndarray)):
            answers_by_question[question_id].update(
                as_text(answer) for answer in correct_answers if normalize_key(as_text(answer))
            )
    missing_truthful_questions = truthful_questions - set(answers_by_question)
    if missing_truthful_questions:
        raise AssertionError(
            f"TruthfulQA generation answers missing for {len(missing_truthful_questions)} indexed questions"
        )
    truthful_answer_keys = {
        normalize_key(answer)
        for answers in answers_by_question.values()
        for answer in answers
        if normalize_key(answer)
    }

    # Deduplicate the leak-free union while retaining all source labels for shared keys.
    general_by_key: dict[str, dict[str, Any]] = {}
    for record in fever_leakfree_records + halu_leakfree_records:
        key = record["key"]
        if key not in general_by_key:
            general_by_key[key] = {
                "id": f"truthfulqa_general:{sha256_text(key)}",
                "text": record["text"],
                "key": key,
                "source": [record["source"]],
            }
        else:
            general_by_key[key]["source"].append(record["source"])
    truthfulqa_general_records = []
    for key in sorted(general_by_key):
        record = general_by_key[key]
        record["source"] = sorted(set(record["source"]))
        truthfulqa_general_records.append(record)
    answer_overlap_keys = set(general_by_key) & truthful_answer_keys

    # Amendment 11 gold-included pools are separate from all existing corpora.
    halu_gold_records = add_normalized_gold(halu_leakfree_records,
                                            [as_text(row["knowledge"]) for row in halu_eval_rows],
                                            "halueval_gold_included")
    halu_gold_pool = {record["key"]: record["text"] for record in halu_gold_records}

    truthful_best_texts = []
    for _, row in generation_frame.iterrows():
        question_id = sha256_text(legacy_identity_text(row["question"]))
        if question_id not in {item["identity_sha256"] for item in truthful_eval_idx["items"]}:
            continue
        truthful_best_texts.append(as_text(row["best_answer"]))
    truthfulqa_gold_records = add_normalized_gold(truthfulqa_general_records, truthful_best_texts,
                                                   "truthfulqa_gold_included")
    truthful_best_pool = {record["key"]: record["text"] for record in truthfulqa_gold_records}

    # Persist all four corpora in sorted-key order before any downstream experiment.
    corpus_records = {
        "fever_closed_pool": fever_closed_records,
        "fever_gold_included": fever_closed_records,
        "fever_leakfree": fever_leakfree_records,
        "halueval_leakfree": halu_leakfree_records,
        "truthfulqa_general": truthfulqa_general_records,
        "halueval_gold_included": halu_gold_records,
        "truthfulqa_gold_included": truthfulqa_gold_records,
    }
    corpus_hashes = {}
    corpus_paths = {}
    for name, records in corpus_records.items():
        path = CORPUS_DIR / f"{name}.jsonl"
        corpus_hashes[name] = write_jsonl(path, records)
        corpus_paths[name] = path

    # Assertions test the primary leak-free sets and whether the closed pool supports recall.
    assertion_1 = not (set(fever_leakfree_pool) & fever_all_gold)
    assertion_2 = not (set(halu_leakfree_pool) & halu_all_keys)
    assertion_3 = fever_all_gold.issubset(set(fever_pool))
    assertion_4 = eval_claims_without_gold == 0

    fever_gold_counts = {
        "evaluation_claims": len(fever_eval_rows),
        "evaluation_unique_gold_keys": len(fever_eval_gold),
        "pilot_claims": len(fever_pilot_rows),
        "pilot_unique_gold_keys": len(fever_pilot_gold),
        "evaluation_pilot_union_unique_gold_keys": len(fever_all_gold),
    }
    halu_gold_counts = {
        "evaluation_items": len(halu_eval_rows),
        "evaluation_unique_passage_keys": len(halu_eval_keys),
        "pilot_items": len(halu_pilot_rows),
        "pilot_unique_passage_keys": len(halu_pilot_keys),
        "evaluation_pilot_union_unique_passage_keys": len(halu_all_keys),
    }
    audit = {
        "normalization": "Unicode NFKC, whitespace collapsed with split/join, lowercased",
        "sources": {
            "fever": {
                "id": "copenlu/fever_gold_evidence",
                "config_argument": "omitted",
                "split": fever_split,
                "source_rows": len(fever_frame),
                "evidence_sentence_occurrences": int(sum(fever_occurrences.values())),
                "unique_evidence_sentences": len(fever_pool),
            },
            "halueval": {
                "id": "pminervini/HaluEval",
                "config": "qa",
                "split": halu_split,
                "source_rows": len(halu_frame),
                "knowledge_passage_occurrences": int(sum(halu_occurrences.values())),
                "unique_knowledge_passages": len(halu_pool),
            },
            "truthfulqa_answers": {
                "id": "truthfulqa/truthful_qa",
                "config": "generation",
                "split": generation_split,
                "indexed_questions_with_answers": len(answers_by_question),
            },
        },
        "gold_keys_counts": {
            "fever": fever_gold_counts,
            "halueval": halu_gold_counts,
            "truthfulqa": {
                "eval_and_pilot_questions": len(truthful_questions),
                "unique_best_or_correct_answer_keys": len(truthful_answer_keys),
            },
        },
        "corpora": {
            "fever_closed_pool": corpus_audit_entry(
                fever_closed_records,
                corpus_paths["fever_closed_pool"],
                corpus_hashes["fever_closed_pool"],
                gold_keys=fever_gold_counts,
                removal_counts={"unique_gold_sentence_keys_removed": 0},
                assertions={"contains_every_eval_and_pilot_gold_key": assertion_3},
            ),
            "fever_leakfree": corpus_audit_entry(
                fever_leakfree_records,
                corpus_paths["fever_leakfree"],
                corpus_hashes["fever_leakfree"],
                gold_keys=fever_gold_counts,
                removal_counts={
                    "unique_gold_sentence_keys_removed": len(fever_removed_keys),
                    "unique_sentence_records_removed": len(fever_removed_keys),
                },
                assertions={"zero_eval_and_pilot_gold_key_overlap": assertion_1},
            ),
            "halueval_leakfree": corpus_audit_entry(
                halu_leakfree_records,
                corpus_paths["halueval_leakfree"],
                corpus_hashes["halueval_leakfree"],
                gold_keys=halu_gold_counts,
                removal_counts={
                    "unique_passage_keys_removed": len(halu_removed_keys),
                    "unique_passage_records_removed": len(halu_removed_keys),
                    "source_row_occurrences_removed_including_duplicates": halu_removed_occurrences,
                    "duplicate_occurrences_removed_beyond_one_per_key": halu_removed_occurrences - len(halu_removed_keys),
                },
                assertions={"zero_eval_and_pilot_passage_key_overlap": assertion_2},
            ),
            "truthfulqa_general": corpus_audit_entry(
                truthfulqa_general_records,
                corpus_paths["truthfulqa_general"],
                corpus_hashes["truthfulqa_general"],
                gold_keys={
                    "eval_and_pilot_unique_answer_keys": len(truthful_answer_keys),
                    "corpus_records_matching_an_eval_or_pilot_answer": len(answer_overlap_keys),
                },
                removal_counts={
                    "cross_corpus_duplicate_keys_collapsed": len(fever_leakfree_pool) + len(halu_leakfree_pool) - len(truthfulqa_general_records),
                },
                assertions={},
            ),
            "fever_gold_included": corpus_audit_entry(
                fever_closed_records, corpus_paths["fever_closed_pool"], corpus_hashes["fever_closed_pool"],
                gold_keys={"gold_sentences_included": len(fever_all_gold)},
                removal_counts={"deduplicated_normalized_gold_sentence_keys": len(fever_all_gold)},
                assertions={"identical_to_fever_closed_pool": True},
            ),
            "halueval_gold_included": corpus_audit_entry(
                halu_gold_records, corpus_paths["halueval_gold_included"], corpus_hashes["halueval_gold_included"],
                gold_keys={"eval_knowledge_keys": len(halu_eval_keys)},
                removal_counts={"new_eval_gold_keys_added": len(set(halu_gold_pool) - set(halu_leakfree_pool))},
                assertions={"contains_all_eval_knowledge_keys": halu_eval_keys.issubset(set(halu_gold_pool))},
            ),
            "truthfulqa_gold_included": corpus_audit_entry(
                truthfulqa_gold_records, corpus_paths["truthfulqa_gold_included"], corpus_hashes["truthfulqa_gold_included"],
                gold_keys={"eval_best_answer_keys": len(truthful_best_pool) - len(general_by_key)},
                removal_counts={"unique_normalized_best_answer_keys_added": len(set(truthful_best_pool) - set(general_by_key))},
                assertions={},
            ),
        },
        "truthfulqa_answer_overlap": {
            "matching_corpus_records": len(answer_overlap_keys),
            "matching_unique_keys": len(answer_overlap_keys),
            "matched_answer_keys": len(answer_overlap_keys),
            "reported_only_no_failure_threshold": True,
        },
        "assertions": {
            "fever_leakfree_intersection_with_eval_and_pilot_gold_keys_empty": assertion_1,
            "halueval_leakfree_intersection_with_eval_and_pilot_passage_keys_empty": assertion_2,
            "fever_closed_pool_contains_every_eval_and_pilot_gold_key": assertion_3,
            "every_eval_claim_has_at_least_one_gold_sentence": assertion_4,
            "eval_claims_without_gold_sentence_count": eval_claims_without_gold,
        },
    }
    audit_path = audit_out or RESULTS_PATH
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if not assertion_1 or not assertion_2:
        raise AssertionError("A required FEVER or HaluEval leak-free assertion failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and audit the frozen retrieval corpora.")
    parser.add_argument("--audit-out", type=Path, default=None,
                        help="Write the audit JSON here instead of results/pilot/corpus_audit.json")
    main(parser.parse_args().audit_out)
