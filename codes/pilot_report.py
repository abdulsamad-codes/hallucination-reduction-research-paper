"""Summarize raw pilot rows and evaluate the prespecified pilot gates."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codes import hr_core


def read_rows(paths: list[Path]) -> list[dict[str, Any]]:
    """Read JSON objects from one or more newline-delimited result files."""
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as source:
            rows.extend(json.loads(line) for line in source if line.strip())
    return rows


def wilson(successes: int, total: int) -> dict[str, float] | None:
    """Return a two-sided 95% Wilson interval or None for no observations."""
    if not total:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return {"lower": center - half, "upper": center + half}


def _percentile(values: list[float], fraction: float) -> float | None:
    """Compute a linearly interpolated percentile without adding a dependency."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate item accuracy, sample validity, voting, and call statistics."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["condition"])].append(row)
    output: dict[str, Any] = {}
    for (dataset, condition), calls in sorted(groups.items()):
        by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for call in calls:
            by_item[call["identity_sha256"]].append(call)
        voting = condition in {"C3", "C5a", "C5b", "C3cot"}
        item_results = []
        no_majority = 0
        plurality_correct = 0
        ties = 0
        for item_calls in by_item.values():
            item_calls.sort(key=lambda row: row["sample_index"])
            gold = item_calls[0]["gold"]
            if voting:
                result = hr_core.vote([row.get("parsed_label") for row in item_calls])
                label = result["label"]
                no_majority += label is None
                plurality_correct += result["plurality_label"] == gold
                ties += result["tie"]
            else:
                label = item_calls[0].get("parsed_label")
            item_results.append(label == gold)
        latencies = [float(row.get("latency_ms", 0)) for row in calls]
        retrieval_latencies = [float(row["retrieval_ms"]) for row in calls if row.get("retrieval_ms") is not None]
        end_to_end_latencies = []
        for item_calls in by_item.values():
            retrieval_ms = next((float(row["retrieval_ms"]) for row in item_calls
                                 if row.get("retrieval_ms") is not None), 0.0)
            end_to_end_latencies.append(sum(float(row.get("latency_ms", 0)) for row in item_calls) + retrieval_ms)
        prompt_tokens = [float(row.get("prompt_tokens", 0)) for row in calls]
        completion_tokens = [float(row.get("completion_tokens", 0)) for row in calls]
        valid_count = sum(row.get("parsed_label") is not None for row in calls)
        entry = {"n": len(by_item), "generation_rows": len(calls),
                 "invalid_rate": 1 - valid_count / len(calls) if calls else None,
                 "invalid_outputs": len(calls) - valid_count,
                 "accuracy": sum(item_results) / len(item_results) if item_results else None,
                 "accuracy_wilson_95": wilson(sum(item_results), len(item_results)),
                 "latency_ms": {"mean": statistics.mean(latencies) if latencies else None,
                                "median": statistics.median(latencies) if latencies else None,
                                "p95": _percentile(latencies, 0.95)},
                  "retrieval_ms": {"mean": statistics.mean(retrieval_latencies) if retrieval_latencies else None,
                                   "median": statistics.median(retrieval_latencies) if retrieval_latencies else None,
                                   "p95": _percentile(retrieval_latencies, 0.95)},
                  "end_to_end_ms_per_item": {"mean": statistics.mean(end_to_end_latencies) if end_to_end_latencies else None,
                                             "median": statistics.median(end_to_end_latencies) if end_to_end_latencies else None,
                                             "p95": _percentile(end_to_end_latencies, 0.95)},
                 "mean_prompt_tokens": statistics.mean(prompt_tokens) if prompt_tokens else None,
                 "mean_completion_tokens": statistics.mean(completion_tokens) if completion_tokens else None}
        if voting:
            entry.update({"voting_accuracy": entry["accuracy"],
                          "no_majority_rate": no_majority / len(by_item) if by_item else None,
                          "plurality_accuracy": plurality_correct / len(by_item) if by_item else None,
                          "tie_rate": ties / len(by_item) if by_item else None})
        output.setdefault(dataset, {})[condition] = entry
    return output


def first_twenty_c1(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Keep the first twenty distinct C1 item rows per dataset in file order."""
    result: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["condition"] == "C1" and row["identity_sha256"] not in result[row["dataset"]]:
            if len(result[row["dataset"]]) < 20:
                result[row["dataset"]][row["identity_sha256"]] = row
    return result


def compare_first_twenty(raw: list[dict[str, Any]], other: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare outputs for the same first-twenty identities against another run."""
    base = first_twenty_c1(raw)
    comparison = first_twenty_c1(other)
    detail = {}
    for dataset in ("truthfulqa", "fever", "halueval"):
        expected = base.get(dataset, {})
        observed = comparison.get(dataset, {})
        matching = set(expected) & set(observed)
        identical = sum(expected[key].get("raw_output") == observed[key].get("raw_output") for key in matching)
        detail[dataset] = {"expected_items": min(20, len(expected)), "matched_items": len(matching),
                           "identical_outputs": identical,
                           "pass": len(expected) == 20 and len(matching) == 20 and identical == 20}
    return detail


def build_report(
    rows: list[dict[str, Any]], *, repro_reverse: list[dict[str, Any]] | None = None,
    repro_fresh: list[dict[str, Any]] | None = None, resume_log: str | None = None,
    diagnostics_path: Path | None = None, same_process_check: dict[str, Any] | None = None,
    hardware_same: bool = False,
) -> dict[str, Any]:
    """Build full descriptive results and PASS/FAIL values for gates G1 through G4."""
    summaries = summarize(rows)
    bad_hashes = [row for row in rows if hr_core.sha256_bytes(row.get("rendered_prompt", "").encode("utf-8")) != row.get("rendered_prompt_sha256")]
    roundtrip_failures = [row for row in rows if row.get("token_roundtrip_passed") is not True]
    budget_failures = [row for row in rows if int(row.get("prompt_tokens", 0)) + 16 > 2048]
    duplicate_keys = len(rows) - len({hr_core.JsonlResultWriter.key(row) for row in rows})
    gates: dict[str, Any] = {
        "G1_integrity": {"pass": not bad_hashes and not roundtrip_failures and not budget_failures,
                         "hash_mismatches": len(bad_hashes), "token_roundtrip_failures": len(roundtrip_failures),
                         "prompt_budget_failures": len(budget_failures)},
        "G2_output_validity": {},
        "G3_reproducibility": {},
        "G4_resumability": ("NOT EVALUATED" if resume_log is None else
                            {"pass": "new calls: 0" in resume_log and duplicate_keys == 0,
                             "resume_log_contains_zero_calls": "new calls: 0" in resume_log,
                             "duplicate_rows": duplicate_keys}),
    }
    for dataset in ("truthfulqa", "fever", "halueval"):
        checks = {}
        for condition in ("C1", "C2"):
            entry = summaries.get(dataset, {}).get(condition)
            rate = entry["invalid_rate"] if entry else None
            invalid_rows = entry["invalid_outputs"] if entry else None
            item_count = entry["n"] if entry else 0
            checks[condition] = {"invalid_rate": rate, "invalid_outputs": invalid_rows,
                                 "items": item_count, "generation_rows": entry["generation_rows"] if entry else 0,
                                 "pass": rate is not None and rate <= 0.10 and item_count == 50
                                 and entry["generation_rows"] == 50 and invalid_rows <= 5}
        gates["G2_output_validity"][dataset] = {"pass": all(x["pass"] for x in checks.values()), "conditions": checks}
    gates["G2_output_validity"]["pass"] = all(
        gates["G2_output_validity"][dataset]["pass"] for dataset in ("truthfulqa", "fever", "halueval"))

    if repro_reverse is None or repro_fresh is None:
        gates["G3_reproducibility"] = "NOT EVALUATED"
    else:
        reverse_check = compare_first_twenty(rows, repro_reverse)
        fresh_check = compare_first_twenty(rows, repro_fresh)
        same_process_pass = bool(same_process_check and same_process_check.get("pass")
                                 and same_process_check.get("compared_items") == 60
                                 and same_process_check.get("identical_outputs") == 60)
        gates["G3_reproducibility"] = {"pass": same_process_pass and hardware_same
                                        and all(x["pass"] for x in reverse_check.values())
                                        and all(x["pass"] for x in fresh_check.values()),
                                        "reverse_order": reverse_check, "fresh_process": fresh_check,
                                        "same_process_reverse_run": same_process_check or {"pass": False, "reason": "same-process check metadata missing"},
                                        "same_hardware": hardware_same}

    halu_c1 = {row["identity_sha256"]: row for row in rows if row["dataset"] == "halueval" and row["condition"] == "C1"}
    halu_c1s = {row["identity_sha256"]: row for row in rows if row["dataset"] == "halueval" and row["condition"] == "C1s"}
    shared = set(halu_c1) & set(halu_c1s)
    swap = {"matched_items": len(shared),
            "same_answer_text_fraction": sum(halu_c1[k].get("answer_text") == halu_c1s[k].get("answer_text") for k in shared) / len(shared) if shared else None,
            "fraction_letter_a_c1": sum(halu_c1[k].get("parsed_label") == "A" for k in shared) / len(shared) if shared else None,
            "fraction_letter_a_c1s": sum(halu_c1s[k].get("parsed_label") == "A" for k in shared) / len(shared) if shared else None}

    diagnostics_file = diagnostics_path or ROOT / "results/pilot/retrieval_diagnostics.json"
    baselines = json.loads(diagnostics_file.read_text(encoding="utf-8"))["trivial_baselines"]
    return {"summary": summaries, "gates": gates, "halueval_swap_consistency": swap,
            "trivial_baselines": baselines,
            "integrity_detail": {"records_checked": len(rows), "rendered_prompt_sha256_matches": len(rows) - len(bad_hashes),
                                 "token_roundtrip_passes": len(rows) - len(roundtrip_failures),
                                 "prompt_token_budget_passes": len(rows) - len(budget_failures)}}


def build_parser() -> argparse.ArgumentParser:
    """Parse report input and reproducibility evidence paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_jsonl", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repro-reverse", type=Path)
    parser.add_argument("--repro-fresh", type=Path)
    parser.add_argument("--resume-log", type=Path)
    return parser


def hardware_signature(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return stable hardware facts of one run (no timestamps, temperatures, memory use or process list)."""
    hardware = entry.get("hardware", {})
    smi = hardware.get("nvidia_smi", {}) or {}
    cpu = hardware.get("lscpu_head", {}) or {}
    if smi.get("returncode") != 0 or cpu.get("returncode") != 0:
        return None
    smi_text = smi.get("stdout") or ""
    cpu_text = cpu.get("stdout") or ""
    driver = re.search(r"Driver Version:\s*(\S+)", smi_text)
    cuda = re.search(r"CUDA Version:\s*(\S+)", smi_text)
    model = re.search(r"^Model name:\s*(.+?)\s*$", cpu_text, re.M)
    count = re.search(r"^CPU\(s\):\s*(\d+)", cpu_text, re.M)
    return {"gpu_names": [name.strip() for name in re.findall(r"^\|\s*\d+\s+(.+?)\s+(?:On|Off)\s+\|", smi_text, re.M)],
            "driver_version": driver.group(1) if driver else None,
            "cuda_version": cuda.group(1) if cuda else None,
            "cpu_model": model.group(1) if model else None,
            "cpu_count": int(count.group(1)) if count else None}


def same_hardware(run_metadata: list[dict[str, Any]]) -> bool:
    """True only if every run has complete hardware facts and all runs have identical facts."""
    signatures = [hardware_signature(entry) for entry in run_metadata]
    if not signatures:
        return False
    complete = all(signature is not None and signature["gpu_names"] and signature["driver_version"]
                   and signature["cuda_version"] and signature["cpu_model"] and signature["cpu_count"] is not None
                   for signature in signatures)
    return bool(complete and all(signature == signatures[0] for signature in signatures))


def main(argv: list[str] | None = None) -> None:
    """Read result files, evaluate gates, save the report, and print all JSON."""
    args = build_parser().parse_args(argv)
    hardware_same = False
    metadata_paths = [Path(str(args.raw_jsonl[0]) + ".meta.json")]
    if args.repro_reverse:
        metadata_paths.append(Path(str(args.repro_reverse) + ".meta.json"))
    if args.repro_fresh:
        metadata_paths.append(Path(str(args.repro_fresh) + ".meta.json"))
    if all(path.exists() for path in metadata_paths):
        run_metadata = [json.loads(path.read_text(encoding="utf-8")) for path in metadata_paths]
        hardware_same = same_hardware(run_metadata)
    report = build_report(read_rows(args.raw_jsonl),
        repro_reverse=read_rows([args.repro_reverse]) if args.repro_reverse else None,
        repro_fresh=read_rows([args.repro_fresh]) if args.repro_fresh else None,
        resume_log=args.resume_log.read_text(encoding="utf-8") if args.resume_log else None,
        same_process_check=(json.loads(Path(str(args.repro_reverse) + ".meta.json").read_text(encoding="utf-8")).get("same_process_forward_reverse")
                            if args.repro_reverse and Path(str(args.repro_reverse) + ".meta.json").exists() else None),
        hardware_same=hardware_same)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
