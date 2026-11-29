"""Read-only diagnostic: do the TF-IDF top-3 lists of the full evaluation depend on the host CPU?

TF-IDF is built with max_features=20000. Terms that tie at the cut-off count are selected by a sort whose
tie order may differ between machines. This script (a) recomputes the TF-IDF top-3 lists on the current machine for
the 500 eval items of each dataset and compares them with the lists saved in the raw result files of the full
evaluation (condition C4a), and (b) counts the terms tied at the max_features cut-off. No model is run.

Usage:
  python codes/check_tfidf_hosts.py --raw results/full/raw_truthfulqa.jsonl results/full/raw_fever.jsonl \
      results/full/raw_halueval.jsonl --out results/full/tfidf_host_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPORA = {"truthfulqa": "truthfulqa_general", "fever": "fever_leakfree", "halueval": "halueval_leakfree"}
MAX_FEATURES = 20000


def saved_lists(path: Path, condition: str = "C4a") -> dict[str, list[str]]:
    """Return identity -> ordered retrieved ids for one condition (sample 0) from a raw result file."""
    lists: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["condition"] == condition and row.get("sample_index", 0) == 0:
                lists[row["identity_sha256"]] = [hit["id"] for hit in row["retrieved"]]
    return lists


def compare_lists(saved: dict[str, list[str]], local: dict[str, list[str]]) -> dict[str, Any]:
    """Compare two identity -> list mappings on their common identities."""
    common = sorted(set(saved) & set(local))
    if not common:
        return {"items": 0}
    same_order = sum(saved[i] == local[i] for i in common)
    same_set = sum(set(saved[i]) == set(local[i]) for i in common)
    same_first = sum(saved[i][:1] == local[i][:1] for i in common)
    return {"items": len(common), "identical_ordered_list": same_order, "identical_set": same_set, "identical_rank1": same_first,
            "fraction_identical_ordered_list": same_order / len(common)}


def tie_report(texts: list[str], ngram_range: tuple[int, int] = (1, 2), max_features: int = MAX_FEATURES) -> dict[str, Any]:
    """Count the terms tied at the max_features cut-off (the cut keeps the terms with the largest total counts)."""
    from sklearn.feature_extraction.text import CountVectorizer
    counts = CountVectorizer(ngram_range=ngram_range).fit_transform(texts)
    totals = np.asarray(counts.sum(axis=0)).ravel()
    n_terms = int(len(totals))
    if n_terms <= max_features:
        return {"n_terms": n_terms, "cut_applies": False}
    cutoff = int(np.sort(totals)[::-1][max_features - 1])
    above = int((totals > cutoff).sum())
    tied = int((totals == cutoff).sum())
    kept = max_features - above
    return {"n_terms": n_terms, "cut_applies": True, "cutoff_total_count": cutoff, "terms_above_cutoff": above,
            "terms_tied_at_cutoff": tied, "tied_terms_kept": kept, "tie_decides_selection": tied > kept}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from codes import hr_core, run_eval  # heavy imports only when the script is run

    result: dict[str, Any] = {}
    for path in args.raw:
        dataset = next(name for name in CORPORA if name in path.name)
        records = hr_core.load_corpus(CORPORA[dataset])
        retriever = hr_core.TfidfRetriever(records)
        local = {}
        for item in run_eval.load_indexed_items("eval", dataset):
            hits = retriever.retrieve(hr_core.query_text(dataset, item), top_k=3)
            local[item["identity_sha256"]] = [hit["id"] for hit in hits]
        report = compare_lists(saved_lists(path), local)
        report["ties"] = tie_report([record["text"] for record in records])
        result[dataset] = report
        print(dataset, json.dumps(report))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
