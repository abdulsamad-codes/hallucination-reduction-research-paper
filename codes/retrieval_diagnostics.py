"""Run retrieval, prompt-size, leakage, and baseline checks without inference."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codes import build_corpora, hr_core


def index_section(path: Path, dataset: str) -> dict[str, Any]:
    """Return one dataset section from a saved deterministic index file."""
    return next(x for x in json.loads(path.read_text(encoding="utf-8"))["datasets"] if x["dataset"] == dataset)


def resolve_rows(frame: pd.DataFrame, section: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve indexed row positions and attach their stable identities."""
    result = []
    for ref in section["items"]:
        row = frame.iloc[int(ref["row_position"])].to_dict()
        row["row_position"] = int(ref["row_position"])
        row["identity_sha256"] = ref["identity_sha256"]
        result.append(row)
    return result


def json_safe_text(value: Any) -> str:
    """Convert nullable source values into ordinary strings."""
    return build_corpora.as_text(value)


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Calculate a two-sided 95 percent Wilson score interval."""
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return {"lower": center - half, "upper": center + half}


def option_item(item: dict[str, Any], dataset: str) -> dict[str, Any]:
    """Precompute deterministic options and the gold label for prompting."""
    row = dict(item)
    if dataset == "truthfulqa":
        row["option_data"] = hr_core.truthfulqa_options(row)
        row["gold"] = row["option_data"]["gold"]
    elif dataset == "halueval":
        row["option_data"] = hr_core.halueval_options(row)
        row["gold"] = row["option_data"]["gold"]
    else:
        row["gold"] = hr_core.fever_gold(str(row["label"]))
    return row


def main() -> None:
    """Load saved samples and corpora, then assert frozen diagnostic gates."""
    eval_path, pilot_path = ROOT / "data/eval_indices.json", ROOT / "data/pilot_indices.json"
    eval_indices, pilot_indices = json.loads(eval_path.read_text(encoding="utf-8")), json.loads(pilot_path.read_text(encoding="utf-8"))

    # Load the exact validation sources used to resolve saved row identities.
    truthful_frame = pd.read_parquet(build_corpora.TRUTHFULQA_URL)
    fever_frame = load_dataset("copenlu/fever_gold_evidence", trust_remote_code=True)["validation"].to_pandas()
    halu_data = load_dataset("pminervini/HaluEval", "qa")
    halu_split = "data" if "data" in halu_data else sorted(halu_data.keys())[0]
    halu_frame = halu_data[halu_split].to_pandas()

    # Resolve evaluation and pilot selections without resampling any rows.
    datasets_rows: dict[str, list[dict[str, Any]]] = {}
    eval_rows: dict[str, list[dict[str, Any]]] = {}
    for name, frame in (("truthfulqa", truthful_frame), ("fever", fever_frame), ("halueval", halu_frame)):
        evaluation = resolve_rows(frame, index_section(eval_path, name))
        pilot = resolve_rows(frame, index_section(pilot_path, name))
        eval_rows[name] = [option_item(x, name) for x in evaluation]
        datasets_rows[name] = eval_rows[name] + [option_item(x, name) for x in pilot]
        if len(eval_rows[name]) != 500 or len(datasets_rows[name]) != 550:
            raise AssertionError(f"Unexpected saved item counts for {name}")

    # Build exact-match gold-key sets used only to check retrieved records.
    truthful_ids = {x["identity_sha256"] for x in datasets_rows["truthfulqa"]}
    gen = load_dataset("truthfulqa/truthful_qa", "generation")
    gen_split = "validation" if "validation" in gen else sorted(gen.keys())[0]
    answers_by_id: dict[str, set[str]] = {}
    for _, row in gen[gen_split].to_pandas().iterrows():
        ident = build_corpora.sha256_text(build_corpora.legacy_identity_text(row["question"]))
        if ident not in truthful_ids:
            continue
        answers = {json_safe_text(row["best_answer"])}
        correct = row["correct_answers"]
        if isinstance(correct, (list, tuple)):
            answers.update(json_safe_text(x) for x in correct)
        answers_by_id[ident] = {hr_core.normalize_key(x) for x in answers if hr_core.normalize_key(x)}

    # Load the audited primary and secondary corpora, then fit both retrieval models.
    corpus_names = {"truthfulqa": "truthfulqa_general", "fever": "fever_leakfree", "halueval": "halueval_leakfree"}
    primary_records = {name: hr_core.load_corpus(corpus) for name, corpus in corpus_names.items()}
    retrievers = {name: (hr_core.TfidfRetriever(records), hr_core.BM25Retriever(records)) for name, records in primary_records.items()}
    closed_records = hr_core.load_corpus("fever_closed_pool")
    closed_retrievers = (hr_core.TfidfRetriever(closed_records), hr_core.BM25Retriever(closed_records))
    closed_records_by_id = {x["id"]: x for x in closed_records}

    # Load only the cached tokenizer files; no model weights or generation are used.
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    retrieval_stats: dict[str, Any] = {}
    prompt_stats: dict[str, Any] = {}
    all_top_ids: dict[str, list[set[str]]] = {}
    baseline_stats: dict[str, Any] = {}

    # Iterate every fixed item for both rankers and all prompted conditions.
    for name, rows in datasets_rows.items():
        tfidf, bm25 = retrievers[name]
        rankers = {"tfidf": tfidf, "bm25": bm25}
        records_by_id = {record["id"]: record for record in primary_records[name]}
        overlaps: list[float] = []
        by_ranker: dict[str, dict[str, Any]] = {key: {"truncated_passage_instances": 0, "retrievals": 0} for key in rankers}
        all_top_ids[name] = []
        for item in rows:
            query = hr_core.query_text(name, item)
            gold_keys: set[str]
            if name == "truthfulqa":
                gold_keys = answers_by_id.get(item["identity_sha256"], set())
            elif name == "fever":
                gold_keys = {hr_core.normalize_key(x) for x in build_corpora.evidence_texts(item["evidence"])}
            else:
                gold_keys = {hr_core.normalize_key(json_safe_text(item["knowledge"]))}
            result_sets = []
            retrieved_by = {}
            for ranker_name, ranker in rankers.items():
                hits = ranker.retrieve(query, top_k=3)
                hit_records = [records_by_id[x["id"]] for x in hits]
                if any(record["key"] in gold_keys for record in hit_records):
                    raise AssertionError(f"Gold-key retrieval leak: {name} {item['identity_sha256']} {ranker_name}")
                by_ranker[ranker_name]["retrievals"] += 1
                by_ranker[ranker_name]["truncated_passage_instances"] += sum(
                    hr_core.truncate_passage(str(record["text"]))[1] for record in hit_records)
                result_sets.append({x["id"] for x in hits})
                retrieved_by[ranker_name] = hit_records
            union = result_sets[0] | result_sets[1]
            overlaps.append(len(result_sets[0] & result_sets[1]) / len(union) if union else 1.0)
            all_top_ids[name].append(result_sets[0] | result_sets[1])

            # Direct conditions share their unaugmented prompt; retrieval conditions use each ranker's top three.
            conditions: list[tuple[str, list[dict[str, Any]] | None]] = [(c, None) for c in ("C1", "C2", "C3")]
            conditions += [(c, retrieved_by["tfidf"]) for c in ("C4a", "C5a")]
            conditions += [(c, retrieved_by["bm25"]) for c in ("C4b", "C5b")]
            if name == "halueval":
                conditions.append(("C6", [{"id": "oracle", "text": json_safe_text(item["knowledge"])}]))
            rendered_cache = {}
            for condition, passages in conditions:
                passage_key = None if passages is None else tuple(x["id"] for x in passages)
                if passage_key not in rendered_cache:
                    rendered, prompt_hash = hr_core.build_prompt(name, condition, item, passages)
                    token_count = len(tokenizer.encode(rendered, add_special_tokens=False))
                    rendered_cache[passage_key] = (token_count, prompt_hash)
                else:
                    token_count, prompt_hash = rendered_cache[passage_key]
                if token_count + 16 > 2048:
                    raise AssertionError(f"Prompt context limit exceeded: {name}/{condition}/{item['identity_sha256']}={token_count}")
                record = prompt_stats.setdefault(name, {}).setdefault(condition, {"max_prompt_tokens": 0, "item_identity": None, "prompt_sha256": None, "checked_items": 0})
                record["checked_items"] += 1
                if token_count > record["max_prompt_tokens"]:
                    record.update(max_prompt_tokens=token_count, item_identity=item["identity_sha256"], prompt_sha256=prompt_hash)

        retrieval_stats[name] = {
            "items": len(rows), "rankers": by_ranker,
            "mean_top3_jaccard": sum(overlaps) / len(overlaps),
            "gold_key_overlap_hits": 0,
            "gold_key_overlap_assertion": True,
        }
        for conditions_for_dataset in prompt_stats[name].values():
            conditions_for_dataset["remaining_context_margin_tokens"] = 2048 - 16 - conditions_for_dataset["max_prompt_tokens"]
        baseline_stats[name] = hr_core.trivial_baselines(eval_rows[name], hr_core.VALID_LABELS[name])

    # Measure evidence recall only on FEVER's gold-inclusive diagnostic pool.
    fever_eval = eval_rows["fever"]
    recall_results = {}
    for ranker_name, ranker in zip(("tfidf", "bm25"), closed_retrievers):
        hits = 0
        for item in fever_eval:
            gold = {hr_core.normalize_key(x) for x in build_corpora.evidence_texts(item["evidence"])}
            top = ranker.retrieve(hr_core.query_text("fever", item), top_k=3)
            top_ids = {x["id"] for x in top}
            if any(closed_records_by_id[record_id]["key"] in gold for record_id in top_ids):
                hits += 1
        recall_results[ranker_name] = {"hits": hits, "total": len(fever_eval), "recall_at_3": hits / len(fever_eval), "wilson_95": wilson(hits, len(fever_eval))}

    # Save a compact, machine-readable audit artifact in stable formatted JSON.
    result = {"method": "offline retrieval diagnostics; no model inference", "seed": 42,
              "item_counts": {name: {"evaluation": 500, "pilot": 50, "combined": 550} for name in datasets_rows},
              "retrieval": retrieval_stats, "prompt_token_maxima": prompt_stats,
              "fever_closed_pool_evidence_recall_at_3": recall_results,
              "trivial_baselines": baseline_stats}
    output = ROOT / "results/pilot/retrieval_diagnostics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
