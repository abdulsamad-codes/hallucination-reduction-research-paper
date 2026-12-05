"""Analysis of the frozen evaluation (protocol v1, Amendments 1 and 5).

Reads raw result files written by codes/run_eval.py and writes tables and a JSON summary.
No model is run. Every statistic and every comparison below is the one fixed in the protocol:

* accuracy with 95% Wilson intervals (invalid outputs and no-majority votes count as wrong);
* confirmatory paired comparisons per dataset, exact McNemar test, Holm adjustment within the dataset;
* time differences as paired median differences with 95% bootstrap intervals (10,000 resamples, seed 42);
* the first WARMUP generations of each raw file (each file is one model load) are excluded from the main
  time statistics and kept in a sensitivity analysis;
* descriptive only: invalid and no-majority rates, plurality accuracy, help/harm counts, swap consistency.

Usage:
  python codes/analyze_results.py --raw results/full/raw_truthfulqa.jsonl results/full/raw_fever.jsonl \
      results/full/raw_halueval.jsonl --out-dir results/full/analysis --diagnostics results/pilot/retrieval_diagnostics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
BOOTSTRAP_RESAMPLES = 10_000
WARMUP = 5
VOTING = ("C3", "C5a", "C5b", "C3cot")
COMPARISONS = [("C4a", "C1"), ("C4b", "C1"), ("C4a", "C4b"), ("C3", "C1"), ("C3", "C2"),
               ("C5a", "C4a"), ("C5b", "C4b"), ("C5a", "C5b")]
EXTRA_COMPARISONS = {"halueval": [("C6", "C1"), ("C1s", "C1")]}
CONDITION_ORDER = ["C1", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6", "C1s", "C4r", "C4ta", "C4td", "C1cot", "C3cot"]
EXPLORATORY_COMPARISONS = [("C4r", "C1"), ("C4a", "C4r"), ("C4b", "C4r"),
                           ("C4ta", "C4a"), ("C4td", "C4a"), ("C4ta", "C4td")]  # Amendments 8 and 9, post hoc


def comparisons_for(dataset: str) -> list[tuple[str, str]]:
    """Return the confirmatory comparisons fixed in Amendment 5 for one dataset."""
    return COMPARISONS + EXTRA_COMPARISONS.get(dataset, [])


def exploratory_for(dataset: str) -> list[tuple[str, str]]:
    """Return the exploratory comparisons of Amendments 8 and 9 (the same for every dataset)."""
    return list(EXPLORATORY_COMPARISONS)


def wilson(successes: int, total: int) -> tuple[float, float] | None:
    """Two-sided 95% Wilson interval."""
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return centre - half, centre + half


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / 2 ** n)


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment; returns adjusted p-values in the original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def strict_vote(labels: list[str | None]) -> str | None:
    """At least 3 of 5 identical valid labels give the label; otherwise None."""
    counts = Counter(label for label in labels if label is not None)
    if not counts:
        return None
    label, count = counts.most_common(1)[0]
    return label if count >= 3 else None


def plurality(labels: list[str | None]) -> tuple[str | None, bool]:
    """Most frequent valid label and a tie flag (secondary diagnostic only)."""
    counts = Counter(label for label in labels if label is not None)
    if not counts:
        return None, False
    ranked = counts.most_common()
    tie = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
    return (None if tie else ranked[0][0]), tie


def bootstrap_ci(values: np.ndarray, statistic: str, seed: int = SEED,
                 resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean or the median of paired differences."""
    rng = np.random.default_rng(seed)
    n = len(values)
    indices = rng.integers(0, n, size=(resamples, n))
    samples = values[indices]
    stats = samples.mean(axis=1) if statistic == "mean" else np.median(samples, axis=1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def read_files(paths: list[Path], warmup: int) -> list[dict[str, Any]]:
    """Read raw rows; flag the first `warmup` rows of every file (one file is one model load)."""
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as source:
            position = 0
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_file"] = path.name
                row["_warmup"] = position < warmup
                position += 1
                rows.append(row)
    return rows


def build_items(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """Group rows into items: dataset -> condition -> identity -> item record."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["condition"], row["identity_sha256"])].append(row)
    items: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for (dataset, condition, identity), group in grouped.items():
        group = sorted(group, key=lambda r: r.get("sample_index", 0))
        gold = group[0]["gold"]
        labels = [r.get("parsed_label") for r in group]
        if condition in VOTING:
            voted = strict_vote(labels)
            plural, tie = plurality(labels)
            correct = voted is not None and voted == gold
            record = {"correct": correct, "no_majority": voted is None, "plurality_correct": plural == gold, "tie": tie}
        else:
            correct = bool(group[0].get("correct"))
            record = {"correct": correct}
        retrieval = next((r["retrieval_ms"] for r in group if r.get("retrieval_ms") is not None), None)
        generation = sum(float(r["latency_ms"]) for r in group)
        record.update({
            "n_rows": len(group), "invalid_rows": sum(1 for label in labels if label is None),
            "generation_ms": generation, "retrieval_ms": retrieval,
            "end_to_end_ms": generation + (retrieval or 0.0), "warmup": any(r["_warmup"] for r in group),
            "answer_text": group[0].get("answer_text"), "parsed_label": group[0].get("parsed_label"),
            "prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in group) / len(group),
        })
        items[dataset][condition][identity] = record
    return items


def accuracy_table(items) -> list[dict[str, Any]]:
    table = []
    for dataset in sorted(items):
        for condition in [c for c in CONDITION_ORDER if c in items[dataset]]:
            records = list(items[dataset][condition].values())
            n = len(records)
            k = sum(r["correct"] for r in records)
            low, high = wilson(k, n) or (None, None)
            generations = sum(r["n_rows"] for r in records)
            row = {"dataset": dataset, "condition": condition, "items": n, "correct": k, "accuracy": k / n,
                   "wilson_low": low, "wilson_high": high,
                   "invalid_rate": sum(r["invalid_rows"] for r in records) / generations}
            if condition in VOTING:
                row["no_majority_rate"] = sum(r["no_majority"] for r in records) / n
                row["plurality_accuracy"] = sum(r["plurality_correct"] for r in records) / n
            table.append(row)
    return table


def paired(items, dataset: str, a: str, b: str):
    """Return the identities present in both conditions, in sorted order."""
    first, second = items[dataset].get(a, {}), items[dataset].get(b, {})
    return sorted(set(first) & set(second)), first, second


def accuracy_comparisons(items, pairs_for=comparisons_for, family_label: str | None = None) -> list[dict[str, Any]]:
    results = []
    for dataset in sorted(items):
        family = []
        for a, b in pairs_for(dataset):
            identities, first, second = paired(items, dataset, a, b)
            if not identities:
                continue
            x = np.array([first[i]["correct"] for i in identities], dtype=float)
            y = np.array([second[i]["correct"] for i in identities], dtype=float)
            help_count = int(((x == 1) & (y == 0)).sum())
            harm_count = int(((x == 0) & (y == 1)).sum())
            low, high = bootstrap_ci(x - y, "mean")
            family.append({"dataset": dataset, "comparison": f"{a} vs {b}", "items": len(identities),
                           "accuracy_a": float(x.mean()), "accuracy_b": float(y.mean()),
                           "difference": float((x - y).mean()), "bootstrap_low": low, "bootstrap_high": high,
                           "help_a_right_b_wrong": help_count, "harm_a_wrong_b_right": harm_count,
                           "p_exact_mcnemar": mcnemar_exact(help_count, harm_count)})
        adjusted = holm([row["p_exact_mcnemar"] for row in family])
        for row, value in zip(family, adjusted):
            row["p_holm"] = value
            row["holm_family_size"] = len(family)
            if family_label is not None:
                row["family"] = family_label
        results.extend(family)
    return results


def time_comparisons(items, exclude_warmup: bool) -> list[dict[str, Any]]:
    results = []
    for dataset in sorted(items):
        for a, b in comparisons_for(dataset):
            identities, first, second = paired(items, dataset, a, b)
            if exclude_warmup:
                identities = [i for i in identities if not first[i]["warmup"] and not second[i]["warmup"]]
            if not identities:
                continue
            row = {"dataset": dataset, "comparison": f"{a} vs {b}", "items": len(identities),
                   "warmup_excluded": exclude_warmup}
            for key, label in (("end_to_end_ms", "end_to_end"), ("generation_ms", "generation")):
                diff = np.array([first[i][key] - second[i][key] for i in identities], dtype=float)
                low, high = bootstrap_ci(diff, "median")
                row[f"{label}_median_diff_ms"] = float(np.median(diff))
                row[f"{label}_bootstrap_low"] = low
                row[f"{label}_bootstrap_high"] = high
            results.append(row)
    return results


def time_table(items, exclude_warmup: bool) -> list[dict[str, Any]]:
    table = []
    for dataset in sorted(items):
        for condition in [c for c in CONDITION_ORDER if c in items[dataset]]:
            records = [r for r in items[dataset][condition].values() if not (exclude_warmup and r["warmup"])]
            if not records:
                continue
            e2e = np.array([r["end_to_end_ms"] for r in records])
            gen = np.array([r["generation_ms"] for r in records])
            ret = [r["retrieval_ms"] for r in records if r["retrieval_ms"] is not None]
            table.append({"dataset": dataset, "condition": condition, "items": len(records),
                          "warmup_excluded": exclude_warmup,
                          "generation_ms_median": float(np.median(gen)), "generation_ms_p95": float(np.percentile(gen, 95)),
                          "retrieval_ms_median": float(np.median(ret)) if ret else None,
                          "end_to_end_ms_median": float(np.median(e2e)), "end_to_end_ms_p95": float(np.percentile(e2e, 95)),
                          "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in records]))})
    return table


def swap_consistency(items) -> dict[str, Any] | None:
    c1, c1s = items.get("halueval", {}).get("C1", {}), items.get("halueval", {}).get("C1s", {})
    shared = sorted(set(c1) & set(c1s))
    if not shared:
        return None
    same = sum(c1[i]["answer_text"] == c1s[i]["answer_text"] for i in shared)
    return {"matched_items": len(shared), "same_answer_text_fraction": same / len(shared),
            "fraction_letter_a_c1": sum(c1[i]["parsed_label"] == "A" for i in shared) / len(shared),
            "fraction_letter_a_c1s": sum(c1s[i]["parsed_label"] == "A" for i in shared) / len(shared)}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1 else f"{value:.1f}"
    return str(value)


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in columns) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    args = parser.parse_args(argv)

    rows = read_files(args.raw, args.warmup)
    items = build_items(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    accuracy = accuracy_table(items)
    acc_cmp = accuracy_comparisons(items)
    acc_cmp_x = accuracy_comparisons(items, exploratory_for, "exploratory")
    time_main = time_table(items, True)
    time_all = time_table(items, False)
    time_cmp_main = time_comparisons(items, True)
    time_cmp_all = time_comparisons(items, False)
    swap = swap_consistency(items)
    diagnostics = json.loads(args.diagnostics.read_text(encoding="utf-8")) if args.diagnostics else None

    summary = {"raw_files": [str(p) for p in args.raw], "rows": len(rows), "warmup_rows_flagged_per_file": args.warmup,
               "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "seed": SEED,
               "items_per_dataset": {d: len(next(iter(items[d].values()))) for d in sorted(items)},
               "accuracy": accuracy, "accuracy_comparisons": acc_cmp, "accuracy_comparisons_exploratory": acc_cmp_x,
               "time_table_warmup_excluded": time_main, "time_table_all_rows": time_all,
               "time_comparisons_warmup_excluded": time_cmp_main, "time_comparisons_all_rows": time_cmp_all,
               "halueval_swap_consistency": swap, "diagnostics_from_file": diagnostics}
    (args.out_dir / "analysis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out_dir / "accuracy_table.csv", accuracy)
    write_csv(args.out_dir / "accuracy_comparisons.csv", acc_cmp)
    write_csv(args.out_dir / "accuracy_comparisons_exploratory.csv", acc_cmp_x)
    write_csv(args.out_dir / "time_table_warmup_excluded.csv", time_main)
    write_csv(args.out_dir / "time_table_all_rows.csv", time_all)
    write_csv(args.out_dir / "time_comparisons_warmup_excluded.csv", time_cmp_main)
    write_csv(args.out_dir / "time_comparisons_all_rows.csv", time_cmp_all)

    parts = ["# Results summary (generated by codes/analyze_results.py)", "",
             "## Accuracy (Wilson 95%)", markdown_table(accuracy, ["dataset", "condition", "items", "correct", "accuracy", "wilson_low", "wilson_high", "invalid_rate", "no_majority_rate", "plurality_accuracy"]), "",
             "## Confirmatory comparisons (exact McNemar, Holm within dataset)",
             markdown_table(acc_cmp, ["dataset", "comparison", "items", "accuracy_a", "accuracy_b", "difference", "bootstrap_low", "bootstrap_high", "help_a_right_b_wrong", "harm_a_wrong_b_right", "p_exact_mcnemar", "p_holm"]), "",
             "## Time per condition (warm-up excluded, ms)",
             markdown_table(time_main, ["dataset", "condition", "items", "generation_ms_median", "retrieval_ms_median", "end_to_end_ms_median", "end_to_end_ms_p95"]), "",
             "## Paired time differences (warm-up excluded, median, ms)",
             markdown_table(time_cmp_main, ["dataset", "comparison", "items", "end_to_end_median_diff_ms", "end_to_end_bootstrap_low", "end_to_end_bootstrap_high", "generation_median_diff_ms"]), ""]
    if acc_cmp_x:
        parts += ["## Exploratory comparisons (Amendments 8 and 9, post hoc; own Holm family per dataset)",
                  markdown_table(acc_cmp_x, ["dataset", "comparison", "items", "accuracy_a", "accuracy_b", "difference", "bootstrap_low", "bootstrap_high", "help_a_right_b_wrong", "harm_a_wrong_b_right", "p_exact_mcnemar", "p_holm"]), ""]
    if swap:
        parts += ["## HaluEval swap consistency", json.dumps(swap), ""]
    (args.out_dir / "tables.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"rows read: {len(rows)}; datasets: {sorted(items)}; files written to {args.out_dir}")
    print("\n".join(parts[:4]))


if __name__ == "__main__":
    main()
