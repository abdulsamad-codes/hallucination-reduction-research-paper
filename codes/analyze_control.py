"""Analyze the post hoc C4e control against saved full and exploratory rows."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("truthfulqa", "fever", "halueval")
LABELS = {"truthfulqa": {"A", "B", "C", "D"},
          "fever": {"SUPPORTS", "REFUTES"}, "halueval": {"A", "B"}}
COMPARISONS = (("C4e", "C1"), ("C4r", "C4e"), ("C4a", "C4e"))


def parse_label(dataset, raw):
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    if value.endswith("."):
        value = value[:-1].rstrip()
    return value if value in LABELS[dataset] else None


def read_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def records(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["condition"], row["identity_sha256"])].append(row)
    output = defaultdict(dict)
    for (dataset, condition, identity), group in grouped.items():
        gold = group[0]["gold"]
        label = parse_label(dataset, group[0].get("raw_output"))
        output[(dataset, condition)][identity] = {"correct": label is not None and label == gold}
    return output


def wilson(successes, total):
    if not total:
        return None, None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - half, center + half


def mcnemar_exact(help_count, harm_count):
    discordant = help_count + harm_count
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(help_count, harm_count) + 1))
    return min(1.0, 2 * tail / (2 ** discordant))


def holm(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    adjusted = [0.0] * len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_rows(control_rows, full_rows, exploratory_rows, out_dir):
    control = records(control_rows)
    full = records(full_rows)
    exploratory = records(exploratory_rows)
    acc_rows = []
    comp_rows = []
    for dataset in DATASETS:
        c4e = control.get((dataset, "C4e"), {})
        if not c4e:
            raise ValueError(f"Missing C4e rows for {dataset}")
        correct = sum(value["correct"] for value in c4e.values())
        low, high = wilson(correct, len(c4e))
        acc_rows.append({"dataset": dataset, "condition": "C4e", "items": len(c4e),
                         "correct": correct, "accuracy": correct / len(c4e),
                         "wilson_low": low, "wilson_high": high})
        family = []
        for first_condition, second_condition in COMPARISONS:
            def lookup(condition):
                if condition == "C4e":
                    return control.get((dataset, condition), {})
                if condition == "C4r":
                    return exploratory.get((dataset, condition), {})
                return full.get((dataset, condition), {})

            first, second = lookup(first_condition), lookup(second_condition)
            identities = sorted(set(first) & set(second))
            if not identities:
                raise ValueError(f"No paired items for {dataset}: {first_condition} vs {second_condition}")
            a = [first[item]["correct"] for item in identities]
            b = [second[item]["correct"] for item in identities]
            accuracy_a = sum(a) / len(a)
            accuracy_b = sum(b) / len(b)
            help_count = sum(x and not y for x, y in zip(a, b))
            harm_count = sum(not x and y for x, y in zip(a, b))
            family.append({"dataset": dataset, "comparison": f"{first_condition} vs {second_condition}",
                           "items": len(identities), "accuracy_a": accuracy_a, "accuracy_b": accuracy_b,
                           "difference": accuracy_a - accuracy_b,
                           "help_a_right_b_wrong": help_count, "harm_a_wrong_b_right": harm_count,
                           "p_exact_mcnemar": mcnemar_exact(help_count, harm_count)})
        adjusted = holm([row["p_exact_mcnemar"] for row in family])
        for row, adjusted_p in zip(family, adjusted):
            row["p_holm"] = adjusted_p
            row["holm_family_size"] = len(family)
            comp_rows.append(row)
    out_dir = Path(out_dir)
    write_csv(out_dir / "accuracy_table.csv",
              ["dataset", "condition", "items", "correct", "accuracy", "wilson_low", "wilson_high"], acc_rows)
    write_csv(out_dir / "accuracy_comparisons_control.csv",
              ["dataset", "comparison", "items", "accuracy_a", "accuracy_b", "difference",
               "help_a_right_b_wrong", "harm_a_wrong_b_right", "p_exact_mcnemar", "p_holm",
               "holm_family_size"], comp_rows)
    return acc_rows, comp_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path, default=ROOT / "results/control")
    parser.add_argument("--full-dir", type=Path, default=ROOT / "results/full")
    parser.add_argument("--exploratory-dir", type=Path, default=ROOT / "results/exploratory")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/control/analysis")
    args = parser.parse_args()
    control = [row for dataset in DATASETS for row in read_rows(args.control_dir / f"raw_{dataset}.jsonl")]
    full = [row for dataset in DATASETS for row in read_rows(args.full_dir / f"raw_{dataset}.jsonl")]
    exploratory = [row for dataset in DATASETS for row in read_rows(args.exploratory_dir / f"raw_{dataset}.jsonl")]
    accuracy, comparisons = analyze_rows(control, full, exploratory, args.out_dir)
    print(f"C4e accuracy rows: {len(accuracy)}")
    print(f"C4e comparison rows: {len(comparisons)}")
    print("CONTROL ANALYSIS: PASS")


if __name__ == "__main__":
    main()
