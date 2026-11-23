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
    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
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
                         "sklearn_version": "test", "hardware": {}, "expected_model_sha256": self.model_hash}
        self.rows = {dataset: self.make_items(dataset) for dataset in run_eval.DATASETS}

    def tearDown(self):
        self.temp.cleanup()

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
        return [
            patch.object(run_eval, "EXPECTED_MODEL_SHA256", self.model_hash),
            patch.object(run_eval, "model_metadata", return_value=dict(self.metadata)),
            patch.object(run_eval, "load_indexed_items", side_effect=lambda split, dataset: list(self.rows[dataset])),
            patch.object(run_eval, "load_retrievers", return_value=({"tfidf": ToyRetriever(), "bm25": ToyRetriever()}, {"toy:record": record})),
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
        canonical = lambda values: sorted(values, key=lambda row: (row["dataset"], row["condition"], row["identity_sha256"], row["sample_index"]))
        self.assertEqual(canonical(normal_rows), canonical(reverse_rows))

    def test_model_hash_mismatch_aborts(self):
        """Reject a model file that does not match the frozen decision hash."""
        with patch.object(run_eval, "EXPECTED_MODEL_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "Model hash mismatch"):
                run_eval.model_metadata(self.model)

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
                "latency_ms": 2.0 if latency == 0 else latency}


if __name__ == "__main__":
    unittest.main(verbosity=2)
