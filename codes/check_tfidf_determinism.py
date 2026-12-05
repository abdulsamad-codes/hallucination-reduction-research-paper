"""Recompute saved C4ta/C4td top-three lists without running inference."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPORA = {"truthfulqa": "truthfulqa_general", "fever": "fever_leakfree", "halueval": "halueval_leakfree"}


def saved_lists(path, condition):
    result = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if row.get("condition") == condition and row.get("sample_index", 0) == 0:
                    result[row["identity_sha256"]] = [hit["id"] for hit in row.get("retrieved", [])]
    return result


def exact_rate(saved, local):
    common = set(saved) & set(local)
    return {"items": len(common), "matches": sum(saved[key] == local[key] for key in common),
            "rate": sum(saved[key] == local[key] for key in common) / len(common) if common else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs="+", type=Path, default=[ROOT / "results/full" / f"raw_{name}.jsonl" for name in CORPORA])
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from codes import hr_core, run_eval, tfidf_variants

    for raw in args.raw:
        dataset = next(name for name in CORPORA if name in raw.name)
        records = hr_core.load_corpus(CORPORA[dataset])
        for condition, order in (("C4ta", "asc"), ("C4td", "desc")):
            retriever = tfidf_variants.TieOrderTfidfRetriever(records, order)
            local = {item["identity_sha256"]: [hit["id"] for hit in retriever.retrieve(
                hr_core.query_text(dataset, item), top_k=3)] for item in run_eval.load_indexed_items("eval", dataset)}
            report = exact_rate(saved_lists(raw, condition), local)
            print(f"{dataset} {condition}: {report['matches']}/{report['items']} = {report['rate']:.6f}")


if __name__ == "__main__":
    main()
