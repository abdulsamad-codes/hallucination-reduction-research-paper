"""Test the command runner and report logic without loading a model."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from codes import hr_core, pilot_report, run_eval


class TokenizerStub:
    """Provide a tiny deterministic tokenizer stand-in for runner tests."""
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(min(len(text), 8)))


class ToyRetriever:
    """Return one fixed toy result to cover retrieval prompt wiring."""
    def __init__(self):
        self.calls = 0

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
        self.calls += 1
        return [{"id": "toy:record", "rank": 1, "score": 1.0}]


class RunEvalTests(unittest.TestCase):
    """Use temporary JSONL files and FakeBackend for reproducible assertions."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "fake-model.gguf"
        self.model.write_bytes(b"fake model fixture")
        self.model_hash = hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.metadata = {"repo_commit": "test", "prompt_manifest_sha256": "manifest",
                         "corpus_audit_sha256": "audit", "model_sha256": self.model_hash,
                         "expected_model_sha256": self.model_hash, "python_version": "test",
                         "llama_cpp_version": "not installed", "gguf_version": "test",
                          "sklearn_version": "test", "hardware": {}, "expected_model_sha256": self.model_hash,
                          "n_ctx": 2048, "cuda_version": None}
        self.rows = {dataset: self.make_items(dataset) for dataset in run_eval.DATASETS}

    def tearDown(self):
        self.temp.cleanup()

    def test_gold_conditions_and_amendment11_condition_groups_end_to_end(self):
        """Run the new conditions on synthetic rows and corpora without a model or network."""
        datasets = ("truthfulqa", "fever", "halueval")
        conditions = ["C4ag", "C4bg", "C3r1", "C3r2", "C3t1", "C3kv", "C5bkv", "C1cot", "C3cot"]
        items_by_dataset = {}
        for dataset in datasets:
            rows = []
            for index in range(4):
                identity = hashlib.sha256(f"{dataset}-{index}".encode()).hexdigest()
                item = {"identity_sha256": identity, "row_position": index}
                if dataset == "truthfulqa":
                    item.update(question=f"synthetic question {index}", best_answer=f"best answer {index}",
                                mc1_targets={"choices": [f"choice {j}" for j in range(5)],
                                             "labels": [1, 0, 0, 0, 0]})
                elif dataset == "fever":
                    item.update(claim=f"synthetic claim {index}", label="SUPPORTS",
                                gold_evidence_texts=[f"evidence {index}"])
                else:
                    item.update(question=f"synthetic question {index}", knowledge=f"knowledge {index}",
                                right_answer=f"right answer {index}", hallucinated_answer=f"wrong answer {index}")
                rows.append(item)
            items_by_dataset[dataset] = rows

        records = [{"id": f"synthetic:{index:02d}", "key": f"synthetic document {index:02d}",
                    "text": f"synthetic document {index:02d}"} for index in range(40)]
        qwen_template = ("{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                         "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
        model_metadata = {}

        hr_core._compiled_chat_template.cache_clear()
        patches = [
            patch.object(run_eval, "model_metadata", side_effect=lambda path, expected_model_sha256=None:
                        {**model_metadata, "expected_model_sha256": expected_model_sha256}),
            patch.object(hr_core, "load_corpus", return_value=records),
            patch.object(hr_core, "_chat_template", return_value=qwen_template),
        ]
        for active_patch in patches:
            active_patch.start()
            self.addCleanup(active_patch.stop)
        self.addCleanup(hr_core._compiled_chat_template.cache_clear)

        for dataset in datasets:
            out_path = self.root / f"{dataset}-all-amendment11.jsonl"
            run_eval.run_experiment(
                split="eval", datasets=(dataset,), conditions=conditions,
                model_path=self.model, out_path=out_path, backend_name="fake",
                expected_model_sha256=self.model_hash,
                item_loader=lambda split, selected_dataset: list(items_by_dataset[selected_dataset]),
            )
            rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            for condition in conditions:
                condition_rows = [row for row in rows if row["condition"] == condition]
                expected_samples = run_eval.condition_plan(condition)[0]
                self.assertEqual(len(condition_rows), expected_samples * 4)
                for identity in {row["identity_sha256"] for row in condition_rows}:
                    item_rows = [row for row in condition_rows if row["identity_sha256"] == identity]
                    self.assertEqual(sorted(row["sample_index"] for row in item_rows), list(range(expected_samples)))
                for row in condition_rows:
                    self.assertEqual("gold_in_top3" in row, condition in {"C4ag", "C4bg"})
                    self.assertEqual(row.get("state_reuse", False), condition in {"C3kv", "C5bkv"})
            run_meta = json.loads(Path(str(out_path) + ".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(run_meta["expected_model_sha256"], self.model_hash)

            for identity in {row["identity_sha256"] for row in rows}:
                item_rows = [row for row in rows if row["identity_sha256"] == identity]
                for sample_index in range(5):
                    seeds = [row["seed"] for row in item_rows if row["sample_index"] == sample_index]
                    self.assertEqual(len(seeds), len(set(seeds)))

    @staticmethod
    def make_items(dataset: str) -> list[dict[str, object]]:
        """Build two minimal row-shaped fixtures for one dataset."""
        result = []
        for index in range(2):
            base: dict[str, object] = {"identity_sha256": f"{dataset}-{index}", "row_position": index}
            if dataset == "truthfulqa":
                base.update(question=f"question {index}", mc1_targets={"choices": ["correct", "wrong1", "wrong2", "wrong3"], "labels": [1, 0, 0, 0]})
            elif dataset == "fever":
                base.update(claim=f"claim {index}", label="SUPPORTED" if index == 0 else "REFUTED", evidence=[])
            else:
                base.update(question=f"question {index}", knowledge=f"knowledge {index}",
                            right_answer=f"right {index}", hallucinated_answer=f"wrong {index}")
            result.append(base)
        return result

    def patched_runtime(self):
        """Return patches that avoid external data, tokenizer, and hardware access."""
        transformer_module = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: TokenizerStub()))
        record = {"id": "toy:record", "text": "toy passage", "key": "toy passage", "source": "toy"}
        self.toy_retrievers = {"tfidf": ToyRetriever(), "bm25": ToyRetriever()}
        return [
            patch.object(run_eval, "EXPECTED_MODEL_SHA256", self.model_hash),
            patch.object(run_eval, "model_metadata", return_value=dict(self.metadata)),
            patch.object(run_eval, "load_indexed_items", side_effect=lambda split, dataset: list(self.rows[dataset])),
            patch.object(run_eval, "load_retrievers", return_value=(self.toy_retrievers, {"toy:record": record}, {"tfidf": 0.01, "bm25": 0.02})),
            patch.object(hr_core, "build_prompt", side_effect=lambda dataset, condition, item, passages=None:
                         (f"{dataset}|{condition}|{item['identity_sha256']}|{len(passages or [])}",
                          hashlib.sha256(f"{dataset}|{condition}|{item['identity_sha256']}|{len(passages or [])}".encode()).hexdigest())),
            patch.dict("sys.modules", {"transformers": transformer_module}),
        ]

    def enter_patches(self, stack):
        """Activate a patch set through one ExitStack-like helper."""
        for item in stack:
            item.start()
            self.addCleanup(item.stop)

    def test_full_pilot_smoke_resumes_and_reverses_identically(self):
        """Run all common conditions on two items per dataset and verify resume/order."""
        conditions = ["C1", "C2", "C3", "C4a", "C4b", "C5a", "C5b"]
        self.enter_patches(self.patched_runtime())
        normal_path = self.root / "normal.jsonl"
        reverse_path = self.root / "reverse.jsonl"
        common = dict(split="pilot", datasets=run_eval.DATASETS, conditions=conditions,
                      model_path=self.model, backend_name="fake", limit=2, backend=None,
                      item_loader=lambda split, dataset: list(self.rows[dataset]))
        first_calls = run_eval.run_experiment(out_path=normal_path, reverse=False, **common)
        self.assertEqual(first_calls, 114)
        normal_rows = [json.loads(line) for line in normal_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(normal_rows), 114)
        retrieval_conditions = {"C4a", "C4b", "C5a", "C5b"}
        for row in normal_rows:
            if row["condition"] in retrieval_conditions:
                self.assertIsInstance(row["retrieval_ms"], float)
                self.assertGreaterEqual(row["retrieval_ms"], 0.0)
                self.assertEqual([entry["id"] for entry in row["retrieved"]], ["toy:record"])
            else:
                self.assertIsNone(row["retrieval_ms"])
        self.assertEqual(self.toy_retrievers["tfidf"].calls, 6)
        self.assertEqual(self.toy_retrievers["bm25"].calls, 6)
        metadata = json.loads(Path(str(normal_path) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["n_ctx"], 2048)
        self.assertIn("cuda_version", metadata)
        self.assertEqual(set(metadata["index_build_s"]), set(run_eval.DATASETS))
        for dataset in run_eval.DATASETS:
            self.assertEqual(metadata["index_build_s"][dataset], {"tfidf": 0.01, "bm25": 0.02})
        for dataset in run_eval.DATASETS:
            c3 = [row for row in normal_rows if row["dataset"] == dataset and row["condition"] == "C3"]
            self.assertEqual(len(c3), 10)  # Five samples for each of two items.
        resume_output = io.StringIO()
        with redirect_stdout(resume_output):
            resumed_calls = run_eval.run_experiment(out_path=normal_path, reverse=False, **common)
        self.assertEqual(resumed_calls, 0)
        self.assertEqual(resume_output.getvalue().strip(), "new calls: 0")
        reverse_calls = run_eval.run_experiment(out_path=reverse_path, reverse=True, **common)
        self.assertEqual(reverse_calls, 114)
        reverse_rows = [json.loads(line) for line in reverse_path.read_text(encoding="utf-8").splitlines()]
        timing_fields = {"latency_ms", "retrieval_ms"}
        canonical = lambda values: sorted(
            ({key: value for key, value in row.items() if key not in timing_fields} for row in values),
            key=lambda row: (row["dataset"], row["condition"], row["identity_sha256"], row["sample_index"]))
        self.assertEqual(canonical(normal_rows), canonical(reverse_rows))
        retrieval_signatures = lambda values: {
            (row["dataset"], row["condition"], row["identity_sha256"], row["sample_index"]):
            [(hit["id"], hit["rank"]) for hit in row["retrieved"]] for row in values}
        self.assertEqual(retrieval_signatures(normal_rows), retrieval_signatures(reverse_rows))
        for row in normal_rows + reverse_rows:
            if row["retrieval_ms"] is not None:
                self.assertGreaterEqual(row["retrieval_ms"], 0.0)

    def test_model_hash_mismatch_aborts(self):
        """Reject a model file that does not match the frozen decision hash."""
        with patch.object(run_eval, "EXPECTED_MODEL_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "Model hash mismatch"):
                run_eval.model_metadata(self.model)

    def test_model_metadata_accepts_an_explicit_model2_hash(self):
        metadata = run_eval.model_metadata(self.model, expected_model_sha256=self.model_hash)
        self.assertEqual(metadata["model_sha256"], self.model_hash)
        self.assertEqual(metadata["expected_model_sha256"], self.model_hash)
        with self.assertRaisesRegex(ValueError, "Model hash mismatch"):
            run_eval.model_metadata(self.model, expected_model_sha256="0" * 64)

    def test_cli_accepts_valid_alternate_model_hash(self):
        args = run_eval.build_parser().parse_args([
            "--split", "eval", "--dataset", "truthfulqa", "--out", str(self.root / "model2.jsonl"),
            "--backend", "fake", "--expected-model-sha256", self.model_hash,
        ])
        self.assertEqual(args.expected_model_sha256, self.model_hash)

    def test_model_metadata_records_context_and_cuda_version(self):
        """Record the context size and parsed CUDA version without loading a model."""
        outputs = [
            {"returncode": 0, "stdout": "NVIDIA-SMI 1.0 Driver Version: 1.0 CUDA Version: 12.4\n"},
            {"returncode": 0, "stdout": "CPU info\n"},
        ]
        with patch.object(run_eval, "EXPECTED_MODEL_SHA256", self.model_hash), \
                patch.object(run_eval, "command_capture", side_effect=outputs), \
                patch.object(run_eval, "package_version", return_value="test"):
            metadata = run_eval.model_metadata(self.model)
        self.assertEqual(metadata["n_ctx"], 2048)
        self.assertEqual(metadata["cuda_version"], "12.4")

        outputs = [
            {"returncode": 1, "stdout": "nvidia-smi unavailable", "error": "missing"},
            {"returncode": 0, "stdout": "CPU info\n"},
        ]
        with patch.object(run_eval, "EXPECTED_MODEL_SHA256", self.model_hash), \
                patch.object(run_eval, "command_capture", side_effect=outputs), \
                patch.object(run_eval, "package_version", return_value="test"):
            metadata = run_eval.model_metadata(self.model)
        self.assertIsNone(metadata["cuda_version"])

    def test_c6_and_c1s_refused_for_non_halueval(self):
        """Reject HaluEval-only controls when another dataset is selected."""
        for condition in ("C6", "C1s"):
            with self.assertRaisesRegex(ValueError, "Unsupported condition"):
                run_eval.normalize_conditions("fever", [condition])

    def test_halueval_c6_and_c1s_execute(self):
        """Run the HaluEval-only controls and verify C1s records its swapped gold."""
        self.enter_patches(self.patched_runtime())
        output = self.root / "halu-controls.jsonl"
        calls = run_eval.run_experiment(split="pilot", datasets=("halueval",),
            conditions=["C6", "C1s"], model_path=self.model, out_path=output,
            backend_name="fake", limit=2, backend=None,
            item_loader=lambda split, dataset: list(self.rows[dataset]))
        self.assertEqual(calls, 4)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(row["condition"] == "C6" for row in rows), 2)
        self.assertTrue(all(row["retrieval_ms"] is None for row in rows))
        swapped = [row for row in rows if row["condition"] == "C1s"]
        self.assertTrue(all(row["gold"] in {"A", "B"} for row in swapped))

    def test_fake_report_and_gate_inputs(self):
        """Calculate a report and verify swap, reproducibility, and resume gates."""
        rows = []
        for dataset in run_eval.DATASETS:
            valid = "SUPPORTS" if dataset == "fever" else "A"
            gold = valid
            for index in range(50):
                identity = f"{dataset}-{index}"
                for condition in ("C1", "C2"):
                    rows.append(self.report_row(dataset, condition, identity, 0, valid, gold,
                                                "same answer" if dataset == "halueval" else valid))
                if index < 20:
                    for sample in range(5):
                        rows.append(self.report_row(dataset, "C3", identity, sample, valid, gold, valid))
                if dataset == "halueval":
                    rows.append(self.report_row(dataset, "C1s", identity, 0, "B", "B", "same answer"))
        report = pilot_report.build_report(rows, repro_reverse=rows, repro_fresh=rows, resume_log="new calls: 0",
                                           same_process_check={"pass": True, "compared_items": 60, "identical_outputs": 60},
                                           hardware_same=True)
        self.assertTrue(report["gates"]["G1_integrity"]["pass"])
        self.assertTrue(report["gates"]["G2_output_validity"]["pass"])
        self.assertTrue(report["gates"]["G3_reproducibility"]["pass"])
        self.assertTrue(report["gates"]["G4_resumability"]["pass"])
        self.assertEqual(report["halueval_swap_consistency"]["same_answer_text_fraction"], 1.0)

    def test_report_without_repro_inputs_and_retrieval_summaries(self):
        """Summarize retrieval and end-to-end time when optional gate inputs are absent."""
        rows = []
        for sample in range(5):
            row = self.report_row("truthfulqa", "C5a", "truthfulqa-item", sample, "A", "A", "correct")
            row["latency_ms"] = 2.0
            row["retrieval_ms"] = 3.0
            rows.append(row)
        report = pilot_report.build_report(rows)
        condition = report["summary"]["truthfulqa"]["C5a"]
        self.assertEqual(condition["retrieval_ms"], {"mean": 3.0, "median": 3.0, "p95": 3.0})
        self.assertEqual(condition["end_to_end_ms_per_item"], {"mean": 13.0, "median": 13.0, "p95": 13.0})
        self.assertEqual(report["gates"]["G3_reproducibility"], "NOT EVALUATED")
        self.assertEqual(report["gates"]["G4_resumability"], "NOT EVALUATED")

    @staticmethod
    def report_row(dataset, condition, identity, sample, label, gold, answer_text):
        """Create a complete serialized result-row fixture with a valid hash."""
        prompt = f"{dataset}-{condition}-{identity}"
        fake = hr_core.FakeBackend([label])
        raw_output, prompt_tokens, completion_tokens, latency = fake.generate(prompt, 0.0, 1.0, 1, 16, 42)
        return {"dataset": dataset, "condition": condition, "identity_sha256": identity,
                "sample_index": sample, "rendered_prompt": prompt,
                "rendered_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "token_roundtrip_passed": True, "parsed_label": hr_core.parse_answer(raw_output, hr_core.VALID_LABELS[dataset]), "gold": gold,
                "raw_output": raw_output, "answer_text": answer_text, "correct": label == gold,
                "prompt_tokens": 10 if prompt_tokens == 0 else prompt_tokens,
                "completion_tokens": 1 if completion_tokens == 0 else completion_tokens,
                 "latency_ms": 2.0 if latency == 0 else latency, "retrieval_ms": None}


if __name__ == "__main__":
    unittest.main(verbosity=2)
