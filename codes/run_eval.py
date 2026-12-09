"""Run reproducible single-item experiments and resumable pilot/evaluation logs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codes import build_corpora, hr_core, tfidf_variants

EXPECTED_MODEL_SHA256 = json.loads((ROOT / "experiment_decisions.json").read_text(encoding="utf-8"))["model_file_sha256"].lower()
DATASETS = ("truthfulqa", "fever", "halueval")
ALL_CONDITIONS = ("C1", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6", "C1s")
EXPLORATORY_CONDITIONS = ("C4r", "C4ta", "C4td")  # post-hoc controls (Amendments 8 and 9); never part of the default conditions
CONTROL_CONDITIONS = ("C4e",)  # post-hoc template-wording control; never part of the default conditions
GOLD_CORPUS_CONDITIONS = ("C4ag", "C4bg")  # Amendment 11; explicitly selected, never defaults
VOTING_ROBUSTNESS_CONDITIONS = hr_core.VOTING_ROBUSTNESS_CONDITIONS
STATE_REUSE_CONDITIONS = {"C3kv", "C5bkv"}
COT_CONDITIONS = hr_core.COT_CONDITIONS


def utc_now() -> str:
    """Return a timezone-aware timestamp in a stable UTC representation."""
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    """Hash a local file in bounded chunks so large GGUF files stay memory-safe."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(package: str, distribution: str | None = None) -> str:
    """Report an installed package version or an explicit not-installed marker."""
    try:
        return importlib.metadata.version(distribution or package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def command_capture(arguments: list[str]) -> dict[str, Any]:
    """Capture one hardware command; failures are recorded and never fatal."""
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=30, check=False)
        stdout = "\n".join(result.stdout.splitlines()[:12]) if arguments[0] == "lscpu" else result.stdout
        return {"command": arguments, "returncode": result.returncode,
                "stdout": stdout, "stderr": result.stderr}
    except Exception as exc:
        return {"command": arguments, "error": f"{type(exc).__name__}: {exc}"}


def load_indexed_items(split: str, dataset: str) -> list[dict[str, Any]]:
    """Load source rows at their frozen positions and attach saved identities."""
    index_path = ROOT / "data" / ("pilot_indices.json" if split == "pilot" else "eval_indices.json")
    document = json.loads(index_path.read_text(encoding="utf-8"))
    section = next(item for item in document["datasets"] if item["dataset"] == dataset)
    if dataset == "truthfulqa":
        frame = pd.read_parquet(build_corpora.TRUTHFULQA_URL)
    elif dataset == "fever":
        frame = load_dataset("copenlu/fever_gold_evidence", trust_remote_code=True)[section["split"]].to_pandas()
    else:
        source = load_dataset("pminervini/HaluEval", "qa")
        source_split = section["split"] if section["split"] in source else sorted(source.keys())[0]
        frame = source[source_split].to_pandas()
    # Resolve references in saved order; --reverse is applied later by the runner.
    rows = []
    for reference in section["items"]:
        row = frame.iloc[int(reference["row_position"])].to_dict()
        row["row_position"] = int(reference["row_position"])
        row["identity_sha256"] = reference["identity_sha256"]
        rows.append(row)
    if dataset == "truthfulqa":
        generation = load_dataset("truthfulqa/truthful_qa", "generation")
        generation_split = "validation" if "validation" in generation else sorted(generation.keys())[0]
        best_by_question = {}
        for _, record in generation[generation_split].to_pandas().iterrows():
            best_by_question[build_corpora.sha256_text(build_corpora.legacy_identity_text(record["question"]))] = build_corpora.as_text(record["best_answer"])
        for row in rows:
            row["best_answer"] = best_by_question.get(row["identity_sha256"], "")
    elif dataset == "fever":
        for row in rows:
            row["gold_evidence_texts"] = build_corpora.evidence_texts(row.get("evidence"))
    return rows


def prepare_item(dataset: str, source: dict[str, Any]) -> dict[str, Any]:
    """Convert a source row into its canonical prompt fields and gold label."""
    item = dict(source)
    if dataset == "truthfulqa":
        item["option_data"] = hr_core.truthfulqa_options(item)
        item["gold"] = item["option_data"]["gold"]
    elif dataset == "halueval":
        item["option_data"] = hr_core.halueval_options(item)
        item["gold"] = item["option_data"]["gold"]
    else:
        item["gold"] = hr_core.fever_gold(str(item["label"]))
    return item


def valid_conditions(dataset: str) -> tuple[str, ...]:
    """Return condition names supported by one dataset."""
    if dataset == "halueval":
        return ALL_CONDITIONS
    return tuple(condition for condition in ALL_CONDITIONS if condition not in {"C6", "C1s"})


def normalize_conditions(dataset: str, conditions: list[str] | None) -> tuple[str, ...]:
    """Validate explicit condition selections and provide per-dataset defaults."""
    allowed = valid_conditions(dataset)
    selected = tuple(conditions) if conditions is not None else allowed
    invalid = sorted(set(selected) - set(allowed) - set(EXPLORATORY_CONDITIONS) - set(CONTROL_CONDITIONS) - set(GOLD_CORPUS_CONDITIONS) - set(VOTING_ROBUSTNESS_CONDITIONS) - set(COT_CONDITIONS))
    if invalid:
        raise ValueError(f"Unsupported condition(s) for {dataset}: {invalid}")
    if len(selected) != len(set(selected)):
        raise ValueError("Condition list contains duplicates")
    return selected


def condition_plan(condition: str) -> tuple[int, float, float, int, str | None]:
    """Return samples, temperature, nucleus, top-k, and retrieval kind."""
    if condition in {"C1", "C1s", "C4a", "C4b", "C6"}:
        retrieval = "tfidf" if condition == "C4a" else "bm25" if condition == "C4b" else None
        return 1, 0.0, 1.0, 1, retrieval
    if condition == "C4e":
        return 1, 0.0, 1.0, 1, None
    if condition == "C1cot":
        return 1, 0.0, 1.0, 1, None
    if condition == "C3cot":
        return 5, 0.7, 0.9, 40, None
    if condition in GOLD_CORPUS_CONDITIONS:
        return 1, 0.0, 1.0, 1, "gold_tfidf" if condition == "C4ag" else "gold_bm25"
    if condition == "C4r":
        return 1, 0.0, 1.0, 1, "random"
    if condition == "C4ta":
        return 1, 0.0, 1.0, 1, "tfidf_asc"
    if condition == "C4td":
        return 1, 0.0, 1.0, 1, "tfidf_desc"
    if condition == "C2":
        return 1, 0.7, 0.9, 40, None
    if condition == "C3":
        return 5, 0.7, 0.9, 40, None
    if condition in {"C3r1", "C3r2", "C3kv"}:
        return 5, 0.7, 0.9, 40, None
    if condition == "C3t1":
        return 5, 1.0, 0.9, 40, None
    if condition == "C5a":
        return 5, 0.7, 0.9, 40, "tfidf"
    if condition == "C5b":
        return 5, 0.7, 0.9, 40, "bm25"
    if condition == "C5bkv":
        return 5, 0.7, 0.9, 40, "bm25"
    raise ValueError(f"Unknown condition: {condition}")


def generation_max_tokens(condition: str) -> int:
    """Use the longer completion budget only for chain-of-thought conditions."""
    return 192 if condition in COT_CONDITIONS else 16


def load_retrievers(dataset: str, conditions: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, float]]:
    """Load verified primary corpora and construct only rankers in use."""
    kinds = {"tfidf" if c.endswith("a") else "bm25" for c in conditions if c in {"C4a", "C4b", "C5a", "C5b", "C5bkv"}}
    if not kinds and not ({"C4r", "C4ta", "C4td", "C4ag", "C4bg"} & set(conditions)):
        return {}, {}, {}
    corpus = {"truthfulqa": "truthfulqa_general", "fever": "fever_leakfree", "halueval": "halueval_leakfree"}[dataset]
    records = hr_core.load_corpus(corpus)
    gold_name = {"truthfulqa": "truthfulqa_gold_included", "fever": "fever_gold_included",
                 "halueval": "halueval_gold_included"}[dataset]
    gold_records = hr_core.load_corpus(gold_name) if set(conditions) & set(GOLD_CORPUS_CONDITIONS) else records
    instances: dict[str, Any] = {}
    index_build_s: dict[str, float] = {}
    for kind in kinds:
        started = time.perf_counter()
        instances[kind] = hr_core.TfidfRetriever(records) if kind == "tfidf" else hr_core.BM25Retriever(records)
        index_build_s[kind] = time.perf_counter() - started
    for condition, order in (("C4ta", "asc"), ("C4td", "desc")):
        if condition in conditions:
            started = time.perf_counter()
            instances[f"tfidf_{order}"] = tfidf_variants.TieOrderTfidfRetriever(records, order)
            index_build_s[f"tfidf_{order}"] = time.perf_counter() - started
    for condition, kind in (("C4ag", "gold_tfidf"), ("C4bg", "gold_bm25")):
        if condition in conditions:
            started = time.perf_counter()
            instances[kind] = (tfidf_variants.TieOrderTfidfRetriever(gold_records, "asc")
                               if condition == "C4ag" else hr_core.BM25Retriever(gold_records))
            index_build_s[kind] = time.perf_counter() - started
    record_map = {record["id"]: record for record in records + gold_records}
    return instances, record_map, index_build_s


def random_passage_hits(corpus_ids: list[str], identity_sha256: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Draw top_k corpus records at random, reproducibly for one item (condition C4r of Amendment 8)."""
    seed = int(hashlib.sha256(f"{hr_core.SEED}|{identity_sha256}|C4r".encode()).hexdigest()[:16], 16)
    chosen = random.Random(seed).sample(range(len(corpus_ids)), top_k)
    return [{"id": corpus_ids[index], "rank": rank, "score": 0.0} for rank, index in enumerate(chosen, 1)]


def model_metadata(model_path: Path, expected_model_sha256: str | None = None) -> dict[str, Any]:
    """Verify expected model bytes and assemble software and hardware metadata."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    actual_sha = file_sha256(model_path)
    expected_sha = (expected_model_sha256 or EXPECTED_MODEL_SHA256).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError(f"Expected model SHA-256 must be 64 hexadecimal characters: {expected_sha!r}")
    if actual_sha.lower() != expected_sha:
        raise ValueError(f"Model hash mismatch: expected {expected_sha}, got {actual_sha}")
    manifest_sha = hr_core.sha256_bytes((ROOT / "prompts/MANIFEST.json").read_bytes())
    audit_sha = hr_core.sha256_bytes((ROOT / "results/pilot/corpus_audit.json").read_bytes())
    commit_file = ROOT / "REPO_COMMIT.txt"
    if commit_file.exists():
        commit = commit_file.read_text(encoding="utf-8").strip()
    else:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        commit = result.stdout.strip() if result.returncode == 0 else "unknown"
    try:
        llama_version = package_version("llama_cpp", "llama-cpp-python")
    except Exception:
        llama_version = "not installed"
    nvidia_smi = command_capture(["nvidia-smi"])
    cuda_match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", nvidia_smi.get("stdout", ""))
    cuda_version = cuda_match.group(1) if nvidia_smi.get("returncode") == 0 and cuda_match else None
    return {"repo_commit": commit, "prompt_manifest_sha256": manifest_sha,
            "corpus_audit_sha256": audit_sha, "model_sha256": actual_sha,
            "python_version": platform.python_version(), "llama_cpp_version": llama_version,
            "gguf_version": package_version("gguf"), "sklearn_version": package_version("sklearn", "scikit-learn"),
            "n_ctx": 2048, "cuda_version": cuda_version,
            "hardware": {"nvidia_smi": nvidia_smi,
                         "lscpu_head": command_capture(["lscpu"])},
            "expected_model_sha256": expected_sha}


def run_experiment(
    *, split: str, datasets: tuple[str, ...], conditions: list[str] | None,
    model_path: Path, out_path: Path, backend_name: str, n_gpu_layers: int = -1,
    n_threads: int | None = None, limit: int | None = None, reverse: bool = False,
    dry_run_check: bool = False, backend: Any | None = None,
    expected_model_sha256: str | None = None,
    expected_template_sha256: str | None = None,
    model_repository: str | None = None,
    item_loader: Callable[[str, str], list[dict[str, Any]]] = load_indexed_items,
) -> int:
    """Run selected conditions and return the number of new generation calls."""
    template_pin = hr_core.expected_chat_template_sha256(expected_template_sha256)
    metadata = model_metadata(model_path, expected_model_sha256=expected_model_sha256)
    metadata.update({"split": split, "datasets": list(datasets), "backend": backend_name,
                     "n_gpu_layers": n_gpu_layers, "n_threads": n_threads,
                     "n_ctx": metadata.get("n_ctx", 2048), "cuda_version": metadata.get("cuda_version"),
                     "index_build_s": {},
                     "seed": hr_core.SEED, "start_timestamp_utc": utc_now(),
                     "end_timestamp_utc": None,
                     "expected_chat_template_sha256": template_pin,
                     "chat_template_sha256": None,
                     "model_filename": model_path.name,
                     "model_repository": (model_repository or
                         ("lmstudio-community/Qwen2.5-7B-Instruct-GGUF"
                          if expected_template_sha256 is not None else None))})
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        # Keep the metadata of the earlier invocation: a repeated invocation (for example the resume check) must not overwrite it.
        history_index = 1
        while meta_path.with_name(meta_path.name[:-len(".json")] + f".{history_index}.json").exists():
            history_index += 1
        meta_path.rename(meta_path.with_name(meta_path.name[:-len(".json")] + f".{history_index}.json"))
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Prepare all rows and sample counts so FakeBackend can return a scripted answer for every call.
    prepared: dict[str, tuple[list[dict[str, Any]], tuple[str, ...]]] = {}
    total_calls = 0
    for dataset in datasets:
        selected = normalize_conditions(dataset, conditions)
        items = [prepare_item(dataset, row) for row in item_loader(split, dataset)]
        if limit is not None:
            items = items[:limit]
        if reverse:
            items.reverse()
        prepared[dataset] = items, selected
        total_calls += sum(condition_plan(condition)[0] * len(items) for condition in selected)

    # The model hash is checked above before loading any model backend.
    if backend is None:
        if dry_run_check or backend_name == "fake":
            backend = hr_core.FakeBackend(["A"] * total_calls)
        elif backend_name == "llama":
            backend = hr_core.LlamaCppBackend(model_path, n_gpu_layers=n_gpu_layers, n_threads=n_threads)
        else:
            raise ValueError(f"Unsupported backend: {backend_name}")

    # Use the cached Hugging Face tokenizer for dry-run token budgets when present.
    tokenizer = None
    if dry_run_check:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
        except Exception as exc:
            print(f"tokenizer unavailable; dry-run token budget skipped: {type(exc).__name__}: {exc}")

    new_calls = 0
    total_items = sum(len(items) for items, _ in prepared.values())
    completed_items = 0
    progress_started = time.perf_counter()
    with hr_core.JsonlResultWriter(out_path) as writer:
        for dataset, (items, selected_conditions) in prepared.items():
            rankers, records_by_id, build_times = load_retrievers(dataset, selected_conditions)
            metadata["index_build_s"][dataset] = build_times
            corpus_ids = list(records_by_id)  # corpus file order, used by the random-passage control
            for item in items:
                retrieval_cache: dict[str, tuple[list[dict[str, Any]], float]] = {}
                for condition in selected_conditions:
                    samples, temperature, top_p, top_k, retrieval_kind = condition_plan(condition)
                    if condition in STATE_REUSE_CONDITIONS:
                        existing_samples = {index for index in range(samples)
                                            if writer.contains(dataset, condition, item["identity_sha256"], index)}
                        if existing_samples and len(existing_samples) != samples:
                            raise RuntimeError(
                                f"Cannot resume partial KV-reuse item: dataset={dataset} condition={condition} "
                                f"item_id={item['identity_sha256']} completed_samples={sorted(existing_samples)}; "
                                "remove this incomplete item's rows or rerun the condition from the beginning"
                            )
                    max_tokens = generation_max_tokens(condition)
                    retrieval_ms = None
                    if condition == "C4e":
                        passages = hr_core.no_passage_slots()
                    elif condition == "C6":
                        passages = [{"id": "oracle:" + item["identity_sha256"], "text": build_corpora.as_text(item["knowledge"]), "rank": 1, "score": 1.0}]
                    elif retrieval_kind:
                        if retrieval_kind not in retrieval_cache:
                            retrieval_started = time.perf_counter()
                            if retrieval_kind == "random":
                                hits = random_passage_hits(corpus_ids, item["identity_sha256"], top_k=3)
                            else:
                                hits = rankers[retrieval_kind].retrieve(hr_core.query_text(dataset, item), top_k=3)
                            retrieval_cache[retrieval_kind] = (hits, (time.perf_counter() - retrieval_started) * 1000.0)
                        hits, retrieval_ms = retrieval_cache[retrieval_kind]
                        passages = [dict(records_by_id[hit["id"]], rank=hit["rank"], score=hit["score"]) for hit in hits]
                    else:
                        passages = []

                    prompt_item = item
                    if condition == "C1s":
                        prompt_item = dict(item)
                        original = item["option_data"]
                        new_gold = "B" if original["gold"] == "A" else "A"
                        prompt_item["option_data"] = {"options": list(reversed(original["options"])),
                                                      "gold": new_gold, "swapped": not original["swapped"]}
                    condition_gold = (prompt_item["option_data"]["gold"]
                                      if dataset == "halueval" else item["gold"])
                    if expected_template_sha256 is None:
                        rendered, prompt_hash = hr_core.build_prompt(
                            dataset, condition, prompt_item, passages)
                    else:
                        rendered, prompt_hash = hr_core.build_prompt(
                            dataset, condition, prompt_item, passages,
                            expected_template_sha256=expected_template_sha256)
                    metadata["chat_template_sha256"] = hr_core.ACTIVE_CHAT_TEMPLATE_SHA256 or template_pin
                    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
                    tokenizer_prompt_tokens = None
                    if tokenizer is not None:
                        count = len(tokenizer.encode(rendered, add_special_tokens=False))
                        if count + max_tokens > 2048:
                            raise AssertionError(f"Prompt token budget exceeded: {dataset}/{condition}/{count}")
                        tokenizer_prompt_tokens = count
                    truncated = ([] if condition == "C4e" else
                                 [{"id": passage["id"], "truncated": hr_core.truncate_passage(str(passage["text"]))[1]}
                                  for passage in passages])
                    for sample_index in range(samples):
                        if dry_run_check:
                            continue  # Check every rendered prompt without generating or writing fake result rows.
                        if writer.contains(dataset, condition, item["identity_sha256"], sample_index):
                            continue
                        sample_seed = hr_core.per_sample_seed(item["identity_sha256"], condition, sample_index)
                        cache_cleared = condition not in STATE_REUSE_CONDITIONS or sample_index == 0
                        reset = getattr(backend, "reset", None)
                        if cache_cleared and callable(reset):
                            reset()
                        if isinstance(backend, hr_core.LlamaCppBackend):
                            output, prompt_tokens, completion_tokens, latency_ms = backend.generate(
                                rendered, temperature, top_p, top_k, max_tokens, sample_seed,
                                clear_cache_before=False, item_id=item["identity_sha256"], sample_index=sample_index)
                        else:
                            output, prompt_tokens, completion_tokens, latency_ms = backend.generate(
                                rendered, temperature, top_p, top_k, max_tokens, sample_seed)
                        if prompt_tokens + max_tokens > 2048:
                            raise AssertionError(f"Backend prompt token budget exceeded: {dataset}/{condition}/{prompt_tokens}")
                        new_calls += 1
                        labels = hr_core.VALID_LABELS[dataset]
                        parsed = (hr_core.parse_cot_answer(output, labels)
                                  if condition in COT_CONDITIONS else hr_core.parse_answer(output, labels))
                        gold_in_top3 = None
                        if condition in GOLD_CORPUS_CONDITIONS:
                            gold_keys = set(hr_core.gold_included_texts(dataset, item))
                            gold_in_top3 = any(records_by_id[hit["id"]]["key"] in gold_keys
                                               for hit in retrieval_cache.get(retrieval_kind, ([], None))[0])
                        row = {"dataset": dataset, "split": split, "condition": condition,
                               "identity_sha256": item["identity_sha256"], "row_position": item["row_position"],
                               "sample_index": sample_index, "rendered_prompt": rendered,
                               "rendered_prompt_sha256": prompt_hash,
                               "chat_template_sha256": (hr_core.ACTIVE_CHAT_TEMPLATE_SHA256 or template_pin),
                               "model_sha256": metadata.get("model_sha256"),
                               "token_roundtrip_passed": True,
                               "qwen_tokenizer_prompt_tokens": tokenizer_prompt_tokens,
                               "retrieved": ([] if condition == "C4e" else
                                             [{key: value for key, value in passage.items() if key in {"id", "rank", "score"}}
                                              for passage in passages]),
                               "option_order": prompt_item.get("option_data", {}).get("options", []),
                               "option_swapped": prompt_item.get("option_data", {}).get("swapped"),
                               "truncated": truncated, "raw_output": output, "parsed_label": parsed,
                               "correct": parsed == condition_gold, "gold": condition_gold,
                               "cache_cleared": cache_cleared,
                               "reused_prefix_tokens": int(getattr(backend, "last_reused_prefix_tokens", 0)),
                               "cached_tokens": int(getattr(backend, "last_cached_tokens",
                                                             prompt_tokens + completion_tokens)),
                               **({"state_reuse": condition in STATE_REUSE_CONDITIONS}
                                  if condition in VOTING_ROBUSTNESS_CONDITIONS else {}),
                               **({"gold_in_top3": gold_in_top3} if condition in GOLD_CORPUS_CONDITIONS else {}),
                               "answer_text": (prompt_item["option_data"]["options"]["ABCD".index(parsed)]
                                               if dataset == "truthfulqa" and parsed is not None else
                                               prompt_item["option_data"]["options"]["AB".index(parsed)]
                                               if dataset == "halueval" and parsed is not None else parsed),
                               "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                "latency_ms": latency_ms, "retrieval_ms": retrieval_ms, "temperature": temperature,
                               "top_p": top_p, "top_k": top_k, "seed": sample_seed}
                        writer.write(row)
                completed_items += 1
                if completed_items % 25 == 0:
                    elapsed = max(time.perf_counter() - progress_started, 1e-9)
                    rows_per_minute = new_calls * 60.0 / elapsed
                    remaining = max(total_items - completed_items, 0)
                    seconds_per_item = elapsed / max(completed_items, 1)
                    eta_seconds = remaining * seconds_per_item
                    print(
                        f"PROGRESS items={completed_items}/{total_items} rows={new_calls} "
                        f"elapsed_min={elapsed / 60:.1f} rows_per_min={rows_per_minute:.1f} "
                        f"estimated_remaining_min={eta_seconds / 60:.1f}"
                    )

    metadata["end_timestamp_utc"] = utc_now()
    metadata["new_calls"] = new_calls
    metadata["chat_template_sha256"] = hr_core.ACTIVE_CHAT_TEMPLATE_SHA256 or template_pin
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"new calls: {new_calls}")
    return new_calls


def build_parser() -> argparse.ArgumentParser:
    """Create the documented command-line interface for local or Kaggle runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "eval"), required=True)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), required=True)
    parser.add_argument("--conditions", help="Comma-separated frozen condition names")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf")
    parser.add_argument("--expected-model-sha256", help="Expected model digest; defaults to the frozen 3B model hash")
    parser.add_argument("--expected-template-sha256", help="Opt in to the separately pinned 7B chat template")
    parser.add_argument("--model-repository", help="Model repository identity for result metadata")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("llama", "fake"), default="llama")
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--n-threads", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--dry-run-check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments, validate them, and run the selected work."""
    args = build_parser().parse_args(argv)
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be nonnegative")
    if args.expected_model_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", args.expected_model_sha256):
        raise SystemExit("--expected-model-sha256 must be exactly 64 hexadecimal characters")
    try:
        hr_core.expected_chat_template_sha256(args.expected_template_sha256)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    conditions = args.conditions.split(",") if args.conditions is not None else None
    for dataset in datasets:
        normalize_conditions(dataset, conditions)
    run_experiment(split=args.split, datasets=datasets, conditions=conditions,
                   model_path=args.model_path, out_path=args.out, backend_name=args.backend,
                   n_gpu_layers=args.n_gpu_layers, n_threads=args.n_threads, limit=args.limit,
                   reverse=args.reverse, dry_run_check=args.dry_run_check,
                   expected_model_sha256=args.expected_model_sha256,
                   expected_template_sha256=args.expected_template_sha256,
                   model_repository=args.model_repository)


if __name__ == "__main__":
    main()
