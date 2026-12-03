"""Create descriptive voting, label-distribution, and CPU/GPU comparison tables."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
VALID = {
    "truthfulqa": {"A", "B", "C", "D"},
    "halueval": {"A", "B"},
    "fever": {"SUPPORTS", "REFUTES"},
}


def strict_parse(dataset, raw_output):
    """Accept only a canonical label, optionally followed by one period."""
    if not isinstance(raw_output, str):
        return None
    value = raw_output.strip()
    if value.endswith("."):
        value = value[:-1]
    return value if value in VALID[dataset] else None


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def index_rows(paths):
    rows = []
    for path in paths:
        if path.is_file():
            rows.extend(read_rows(path))
    return rows


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def source_files(run_dir, stem):
    return [run_dir / f"raw_{name}.jsonl" for name in ("truthfulqa", "fever", "halueval")]


def make_vote_rows(full_rows):
    grouped = defaultdict(list)
    for row in full_rows:
        if row.get("condition") in {"C3", "C5a", "C5b"}:
            key = (row["dataset"], row["condition"], row["identity_sha256"])
            grouped[key].append(row)

    output = []
    for (dataset, condition), items in sorted(
        ((k[:2], []) for k in [])
    ):
        del dataset, condition, items  # pragma: no cover - keeps type checkers quiet
    item_groups = defaultdict(list)
    for (dataset, condition, identity), samples in grouped.items():
        item_groups[(dataset, condition)].append((identity, samples))

    for (dataset, condition), entries in sorted(item_groups.items()):
        tops = Counter()
        invalid_samples = 0
        for _, samples in entries:
            labels = [strict_parse(dataset, sample.get("raw_output")) for sample in samples]
            invalid_samples += sum(label is None for label in labels)
            top_count = max(Counter(label for label in labels if label is not None).values(), default=0)
            tops[top_count] += 1
        n_items = len(entries)
        output.append({
            "dataset": dataset,
            "condition": condition,
            "items": n_items,
            **{f"top_count_{n}": tops[n] for n in range(6)},
            "share_unanimous": tops[5] / n_items if n_items else 0.0,
            "invalid_samples": invalid_samples,
        })
    return output


def make_letter_rows(rows):
    grouped = defaultdict(list)
    selected = {"C1", "C4a", "C4b", "C4r", "C6"}
    for row in rows:
        if row.get("condition") in selected and int(row.get("sample_index", -1)) == 0:
            grouped[(row["dataset"], row["condition"])].append(row)
    output = []
    for (dataset, condition), items in sorted(grouped.items()):
        gold = Counter(str(row.get("gold")) for row in items)
        predicted = Counter(
            strict_parse(dataset, row.get("raw_output")) for row in items
        )
        output.append({
            "dataset": dataset,
            "condition": condition,
            "items": len(items),
            "gold_distribution": json.dumps(dict(sorted(gold.items())), separators=(",", ":")),
            "predicted_distribution": json.dumps(
                {str(k): v for k, v in sorted(predicted.items(), key=lambda pair: str(pair[0]))},
                separators=(",", ":"),
            ),
        })
    return output


def make_cpu_gpu_rows(cpu_rows, gpu_rows):
    gpu_by_key = {
        (row["dataset"], row["condition"], row["identity_sha256"], int(row["sample_index"])): row
        for row in gpu_rows
    }
    grouped = defaultdict(list)
    for cpu in cpu_rows:
        key = (cpu["dataset"], cpu["condition"], cpu["identity_sha256"], int(cpu["sample_index"]))
        gpu = gpu_by_key.get(key)
        if gpu is not None:
            grouped[(cpu["dataset"], cpu["condition"])].append((cpu, gpu))
    output = []
    for (dataset, condition), pairs in sorted(grouped.items()):
        output.append({
            "dataset": dataset,
            "condition": condition,
            "n_rows": len(pairs),
            "same_raw_output": sum(a.get("raw_output") == b.get("raw_output") for a, b in pairs),
            "same_rendered_prompt_sha256": sum(
                a.get("rendered_prompt_sha256") == b.get("rendered_prompt_sha256") for a, b in pairs
            ),
            "same_retrieved_ids": sum(
                [x.get("id") for x in a.get("retrieved", [])]
                == [x.get("id") for x in b.get("retrieved", [])]
                for a, b in pairs
            ),
        })
    return output


def check(expected, actual, label):
    passed = actual == expected
    print(f"{label}: {'PASS' if passed else 'FAIL'} expected={expected} actual={actual}")
    return passed


def main():
    full_rows = index_rows(source_files(RESULTS / "full", "full"))
    exploratory_rows = index_rows(source_files(RESULTS / "exploratory", "exploratory"))
    cpu_rows = index_rows(source_files(RESULTS / "cpu", "cpu"))
    vote_rows = make_vote_rows(full_rows)
    letter_rows = make_letter_rows(full_rows + exploratory_rows)
    consistency_rows = make_cpu_gpu_rows(cpu_rows, full_rows)

    out_dir = RESULTS / "full" / "analysis"
    write_csv(out_dir / "vote_agreement.csv",
              ["dataset", "condition", "items", "top_count_0", "top_count_1", "top_count_2",
               "top_count_3", "top_count_4", "top_count_5", "share_unanimous", "invalid_samples"], vote_rows)
    write_csv(out_dir / "letter_distribution.csv",
              ["dataset", "condition", "items", "gold_distribution", "predicted_distribution"], letter_rows)
    write_csv(out_dir / "cpu_gpu_consistency.csv",
              ["dataset", "condition", "n_rows", "same_raw_output", "same_rendered_prompt_sha256",
               "same_retrieved_ids"], consistency_rows)
    readme = """# Descriptive extras

These tables add descriptive summaries without changing the frozen evaluation.

- `vote_agreement.csv`: one row per dataset and C3/C5 condition. `top_count_0` through `top_count_5` count items by the largest number of identical valid labels among five samples. `share_unanimous` is the 5/5 share; `invalid_samples` counts samples rejected by the strict parser.
- `letter_distribution.csv`: gold and strictly parsed predicted-label counts for sample index 0 in C1, C4a, C4b, C4r, and C6 where present. `None` denotes invalid output.
- `cpu_gpu_consistency.csv`: CPU rows matched to full GPU rows by dataset, condition, item identity hash, and sample index. Equality counts compare raw output, rendered-prompt digest, and retrieved passage IDs only.
"""
    (out_dir / "EXTRAS_README.md").write_text(readme, encoding="utf-8", newline="\n")

    passed = True
    expected_unanimous = {
        ("fever", "C3"): 479, ("fever", "C5a"): 494, ("fever", "C5b"): 491,
        ("halueval", "C3"): 481, ("halueval", "C5a"): 474, ("halueval", "C5b"): 474,
        ("truthfulqa", "C3"): 473, ("truthfulqa", "C5a"): 479, ("truthfulqa", "C5b"): 482,
    }
    vote_by_key = {(row["dataset"], row["condition"]): row for row in vote_rows}
    for key, expected in expected_unanimous.items():
        row = vote_by_key.get(key, {})
        passed &= check(expected, row.get("top_count_5"), f"unanimous {key[0]} {key[1]}")

    letter_by_key = {(row["dataset"], row["condition"]): row for row in letter_rows}
    expected_dist = {
        ("truthfulqa", "C4r"): {"A": 108, "B": 146, "C": 106, "D": 138, "None": 2},
        ("fever", "C4r"): {"REFUTES": 499, "SUPPORTS": 1},
    }
    for key, expected in expected_dist.items():
        row = letter_by_key.get(key, {})
        actual = json.loads(row.get("predicted_distribution", "{}"))
        passed &= check(expected, actual, f"letter distribution {key[0]} {key[1]}")

    consistency_by_key = {(row["dataset"], row["condition"]): row for row in consistency_rows}
    for dataset in ("truthfulqa", "fever", "halueval"):
        row = consistency_by_key.get((dataset, "C1"), {})
        passed &= check(20, row.get("same_raw_output"), f"CPU/GPU C1 raw output {dataset}")
    for dataset, expected in (("truthfulqa", 16), ("fever", 20), ("halueval", 15)):
        row = consistency_by_key.get((dataset, "C4a"), {})
        passed &= check(expected, row.get("same_rendered_prompt_sha256"), f"CPU/GPU C4a prompt {dataset}")
    for condition in ("C4b", "C5b"):
        for dataset in ("truthfulqa", "fever", "halueval"):
            row = consistency_by_key.get((dataset, condition), {})
            passed &= check(row.get("n_rows"), row.get("same_rendered_prompt_sha256"),
                            f"CPU/GPU {condition} prompt {dataset}")
    print("DESCRIPTIVE EXTRAS RESULT:", "PASS" if passed else "FAIL")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
