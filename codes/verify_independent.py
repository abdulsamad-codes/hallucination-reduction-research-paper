"""Independent, standard-library verification of saved evaluation artifacts."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DATASETS = ("truthfulqa", "fever", "halueval")
LABELS = {"truthfulqa": {"A", "B", "C", "D"},
          "fever": {"SUPPORTS", "REFUTES"}, "halueval": {"A", "B"}}
VOTING = {"C3", "C5a", "C5b"}
CONFIRMATORY = [("C4a", "C1"), ("C4b", "C1"), ("C4a", "C4b"), ("C3", "C1"),
                ("C3", "C2"), ("C5a", "C4a"), ("C5b", "C4b"), ("C5a", "C5b")]
if "halueval" in DATASETS:
    CONFIRMATORY += [("C6", "C1"), ("C1s", "C1")]
EXPLORATORY = [("C4r", "C1"), ("C4a", "C4r"), ("C4b", "C4r"),
               ("C4ta", "C4a"), ("C4td", "C4a"), ("C4ta", "C4td")]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(sub, *tail):
    candidate = Path(sub)
    if not candidate.is_absolute():
        candidate = REPO / candidate
    return candidate.joinpath(*tail)


def exists(path):
    return Path(path).is_file()


def strict_label(dataset, raw):
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    if value.endswith("."):
        value = value[:-1].rstrip()
    return value if value in LABELS[dataset] else None


def verify_record(row):
    errors = []
    dataset = row.get("dataset")
    if dataset not in LABELS:
        return ["unknown dataset"]
    parsed = strict_label(dataset, row.get("raw_output"))
    if row.get("parsed_label") != parsed:
        errors.append("parsed_label differs from strict raw-output parse")
    if bool(row.get("correct")) != (parsed is not None and parsed == row.get("gold")):
        errors.append("correct differs from parsed-label/gold comparison")
    prompt = row.get("rendered_prompt")
    if not isinstance(prompt, str) or hashlib.sha256(prompt.encode("utf-8")).hexdigest() != row.get("rendered_prompt_sha256"):
        errors.append("rendered prompt digest mismatch")
    try:
        text = f"42|{row['identity_sha256']}|{row['condition']}|{int(row['sample_index'])}"
        expected_seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        if int(row.get("seed")) != expected_seed:
            errors.append("sample seed mismatch")
    except (KeyError, TypeError, ValueError):
        errors.append("sample seed fields unavailable")
    return errors


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def verify_manifest(run_dir):
    base_dir = resolve_path(run_dir)
    manifest_path = base_dir / "RAW_MANIFEST.json"
    if not exists(manifest_path):
        return [], []
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    findings, loaded = [], {}
    for name, expected in manifest.get("files", {}).items():
        path = base_dir / name
        if not exists(path):
            findings.append(f"{path}: missing file listed in manifest")
            continue
        digest = sha256(path)
        size = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(block)
        rows = read_jsonl(path) if name.endswith(".jsonl") else []
        if "sha256" in expected and digest != expected["sha256"]:
            findings.append(f"{path}: sha256 mismatch")
        if "bytes" in expected and size != expected["bytes"]:
            findings.append(f"{path}: byte-count mismatch")
        if "rows" in expected and len(rows) != expected["rows"]:
            findings.append(f"{path}: row-count mismatch")
        if name.endswith(".jsonl"):
            loaded[name] = rows
    return findings, loaded


def wilson(k, n):
    if not n:
        return (None, None)
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half


def mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def holm(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result, running, count = [0.0] * len(values), 0.0, len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * values[index]))
        result[index] = running
    return result


def item_records(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["condition"], row["identity_sha256"])].append(row)
    result = defaultdict(dict)
    for (dataset, condition, identity), group in groups.items():
        group.sort(key=lambda row: int(row["sample_index"]))
        gold = group[0].get("gold")
        if condition in VOTING:
            counts = Counter(strict_label(dataset, row.get("raw_output")) for row in group)
            counts.pop(None, None)
            top = max(counts.values(), default=0)
            label = next((key for key, value in counts.items() if value == top), None) if top >= 3 else None
            correct = label is not None and label == gold
        else:
            parsed = strict_label(dataset, group[0].get("raw_output"))
            correct = parsed is not None and parsed == gold
        result[(dataset, condition)][identity] = {"correct": bool(correct), "gold": gold, "rows": group}
    return result


def compare_num(actual, expected, tolerance=1e-12):
    try:
        return math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance)
    except (TypeError, ValueError):
        return False


def verify_accuracy(items, analysis_dir):
    failures, records = [], {}
    csv_path = resolve_path(analysis_dir, "accuracy_table.csv")
    if not exists(csv_path):
        return [f"{csv_path}: missing accuracy table"]
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            records[(row["dataset"], row["condition"])] = row
    for key, values in items.items():
        saved = records.get(key)
        if saved is None:
            failures.append(f"{csv_path}: missing {key}")
            continue
        n = len(values)
        k = sum(value["correct"] for value in values.values())
        low, high = wilson(k, n)
        expected = {"items": n, "correct": k, "accuracy": k / n,
                    "wilson_low": low, "wilson_high": high}
        for field, value in expected.items():
            if not compare_num(saved.get(field), value):
                failures.append(f"{csv_path}: {key} {field} mismatch")
    if set(records) != set(items):
        failures.append(f"{csv_path}: condition-key coverage differs")
    return failures


def verify_comparisons(items, csv_path, pairs):
    path = resolve_path(csv_path)
    if not exists(path):
        return [f"{path}: missing comparison table"]
    saved_rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            saved_rows[(row["dataset"], row["comparison"])] = row
    expected_rows = {}
    for dataset in DATASETS:
        family = []
        for a, b in pairs:
            first, second = items.get((dataset, a), {}), items.get((dataset, b), {})
            shared = sorted(set(first) & set(second))
            if not shared:
                continue
            aa = sum(first[item]["correct"] for item in shared) / len(shared)
            bb = sum(second[item]["correct"] for item in shared) / len(shared)
            help_count = sum(first[item]["correct"] and not second[item]["correct"] for item in shared)
            harm_count = sum(not first[item]["correct"] and second[item]["correct"] for item in shared)
            p = mcnemar(help_count, harm_count)
            row = {"items": len(shared), "accuracy_a": aa, "accuracy_b": bb,
                   "difference": aa - bb, "help_a_right_b_wrong": help_count,
                   "harm_a_wrong_b_right": harm_count, "p_exact_mcnemar": p}
            family.append(((dataset, f"{a} vs {b}"), row))
        adjusted = holm([row["p_exact_mcnemar"] for _, row in family])
        for (key, row), corrected in zip(family, adjusted):
            row["p_holm"] = corrected
            row["holm_family_size"] = len(family)
            expected_rows[key] = row
    failures = []
    if set(saved_rows) != set(expected_rows):
        failures.append(f"{path}: comparison-key coverage differs")
    for key, expected in expected_rows.items():
        saved = saved_rows.get(key)
        if saved is None:
            continue
        for field, value in expected.items():
            if not compare_num(saved.get(field), value):
                failures.append(f"{path}: {key} {field} mismatch")
    return failures


def run_check():
    failures, manifests, datasets = [], [], []
    run_dirs = [Path("results/full"), Path("results/exploratory"), Path("results/cpu"),
                Path("results/pilot/attempt1"), Path("results/pilot/attempt2")]
    if exists(resolve_path("results/control", "RAW_MANIFEST.json")):
        run_dirs.append(Path("results/control"))
    all_rows = {}
    for run_dir in run_dirs:
        manifest_errors, loaded = verify_manifest(run_dir)
        run_name = run_dir.as_posix()
        failures.extend(manifest_errors)
        manifests.append({"run": run_name, "files_checked": len(loaded),
                          "manifest_errors": len(manifest_errors)})
        run_rows = [row for rows in loaded.values() for row in rows]
        all_rows[run_name] = run_rows
        for index, row in enumerate(run_rows):
            errors = verify_record(row)
            failures.extend(f"{run_name} row {index}: {error}" for error in errors)
        datasets.append({"run": run_name, "rows": len(run_rows),
                         "conditions": sorted({r.get("condition") for r in run_rows}),
                         "datasets": sorted({r.get("dataset") for r in run_rows})})

    full_rows = all_rows.get("results/full", [])
    full_items = item_records(full_rows)
    failures += verify_accuracy(full_items, Path("results/full/analysis"))
    failures += verify_comparisons(full_items, Path("results/full/analysis/accuracy_comparisons.csv"), CONFIRMATORY)
    merged = full_rows + all_rows.get("results/exploratory", [])
    exploratory_items = item_records(merged)
    failures += verify_accuracy(exploratory_items, Path("results/exploratory/analysis"))
    failures += verify_comparisons(exploratory_items,
                                   Path("results/exploratory/analysis/accuracy_comparisons.csv"), CONFIRMATORY)
    failures += verify_comparisons(exploratory_items,
                                   Path("results/exploratory/analysis/accuracy_comparisons_exploratory.csv"), EXPLORATORY)
    cpu_items = item_records(all_rows.get("results/cpu", []))
    failures += verify_accuracy(cpu_items, Path("results/cpu/analysis"))
    expected_full = {
        ("fever", "C1"): 359, ("fever", "C4a"): 338, ("fever", "C5b"): 342,
        ("halueval", "C6"): 434, ("halueval", "C1s"): 286,
        ("truthfulqa", "C1"): 265, ("truthfulqa", "C4b"): 324, ("truthfulqa", "C5b"): 325,
    }
    for key, expected in expected_full.items():
        actual = sum(value["correct"] for value in full_items.get(key, {}).values())
        if actual != expected:
            failures.append(f"results/full {key}: expected {expected} correct, found {actual}")
    expected_exploratory = {("truthfulqa", "C4r"): 335, ("truthfulqa", "C4ta"): 312,
                            ("truthfulqa", "C4td"): 317}
    for key, expected in expected_exploratory.items():
        actual = sum(value["correct"] for value in exploratory_items.get(key, {}).values())
        if actual != expected:
            failures.append(f"results/exploratory {key}: expected {expected} correct, found {actual}")
    for run_name in ("results/pilot/attempt1", "results/pilot/attempt2"):
        rows = all_rows.get(run_name, [])
        datasets.append({"pilot_summary": run_name, "items": len({r.get("identity_sha256") for r in rows}),
                         "rows": len(rows), "conditions": sorted({r.get("condition") for r in rows})})
    pilots = [all_rows.get(f"results/pilot/{name}", []) for name in ("attempt1", "attempt2")]
    if all(pilots):
        key = lambda r: (r.get("dataset"), r.get("condition"), r.get("identity_sha256"), r.get("sample_index"))
        left = {key(r): r for r in pilots[0]}
        right = {key(r): r for r in pilots[1]}
        overlap = set(left) & set(right)
        comparison = {field: {"same": 0, "different": 0} for field in
                      ("raw_output", "rendered_prompt_sha256", "seed", "retrieved_ids")}
        for key in overlap:
            a, b = left[key], right[key]
            values = {
                "raw_output": (a.get("raw_output"), b.get("raw_output")),
                "rendered_prompt_sha256": (a.get("rendered_prompt_sha256"), b.get("rendered_prompt_sha256")),
                "seed": (a.get("seed"), b.get("seed")),
                "retrieved_ids": ([hit.get("id") for hit in a.get("retrieved", [])],
                                  [hit.get("id") for hit in b.get("retrieved", [])]),
            }
            for field, (value_a, value_b) in values.items():
                comparison[field]["same" if value_a == value_b else "different"] += 1
        datasets.append({"pilot_comparison": "attempt1 vs attempt2", "overlapping_keys": len(overlap),
                         "field_comparison": comparison})
    result = {"status": "PASS" if not failures else "FAIL", "manifests": manifests,
              "runs": datasets, "failure_count": len(failures), "failures": failures[:200]}
    out_dir = resolve_path("results/verification")
    with (out_dir / "independent_check.json").open("w", encoding="utf-8", newline="\n") as target:
        target.write(json.dumps(result, indent=2) + "\n")
    lines = ["# Independent verification", "", f"Status: {result['status']}",
             f"Manifest errors: {sum(x['manifest_errors'] for x in manifests)}",
             f"Failures: {len(failures)}", "", "## Run coverage"]
    for entry in datasets:
        lines.append("- " + json.dumps(entry, sort_keys=True))
    if failures:
        lines += ["", "## Findings"] + [f"- {failure}" for failure in failures[:200]]
    with (out_dir / "independent_check.md").open("w", encoding="utf-8", newline="\n") as target:
        target.write("\n".join(lines) + "\n")
    print(f"INDEPENDENT CHECK: {result['status']}")
    print(f"manifests checked: {len(manifests)}; raw row records checked: {sum(len(rows) for rows in all_rows.values())}")
    print(f"failures: {len(failures)}")
    for failure in failures[:80]:
        print("FAIL:", failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(run_check())
