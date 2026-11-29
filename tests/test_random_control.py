"""Tests for the exploratory random-passage control C4r (Amendment 8). No model, no network."""
from __future__ import annotations

import hashlib
import io
import json
import random
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from codes import hr_core, run_eval


class TokenizerStub:
    def encode(self, text, add_special_tokens=False):
        return list(range(min(len(text), 8)))


def corpus_records(count=30):
    return {f"toy:{i}": {"id": f"toy:{i}", "text": f"passage {i}", "key": f"passage {i}", "source": "toy"} for i in range(count)}


def make_items(dataset):
    result = []
    for index in range(2):
        base = {"identity_sha256": f"{dataset}-{index}", "row_position": index}
        if dataset == "truthfulqa":
            base.update(question=f"question {index}", mc1_targets={"choices": ["correct", "w1", "w2", "w3"], "labels": [1, 0, 0, 0]})
        elif dataset == "fever":
            base.update(claim=f"claim {index}", label="SUPPORTED" if index == 0 else "REFUTED", evidence=[])
        else:
            base.update(question=f"question {index}", knowledge=f"knowledge {index}", right_answer=f"right {index}", hallucinated_answer=f"wrong {index}")
        result.append(base)
    return result


class HitTests(unittest.TestCase):
    def test_hits_are_deterministic_distinct_and_follow_the_recipe(self):
        ids = [f"toy:{i}" for i in range(50)]
        first = run_eval.random_passage_hits(ids, "item-1", top_k=3)
        self.assertEqual(first, run_eval.random_passage_hits(ids, "item-1", top_k=3))
        self.assertEqual([hit["rank"] for hit in first], [1, 2, 3])
        self.assertTrue(all(hit["score"] == 0.0 for hit in first))
        self.assertEqual(len({hit["id"] for hit in first}), 3)
        self.assertTrue(all(hit["id"] in ids for hit in first))
        seed = int(hashlib.sha256(f"{hr_core.SEED}|item-1|C4r".encode()).hexdigest()[:16], 16)
        expected = [ids[i] for i in random.Random(seed).sample(range(50), 3)]
        self.assertEqual([hit["id"] for hit in first], expected)

    def test_hits_vary_across_items_and_do_not_depend_on_call_order(self):
        ids = [f"toy:{i}" for i in range(200)]
        lists = [tuple(hit["id"] for hit in run_eval.random_passage_hits(ids, f"item-{n}")) for n in range(30)]
        self.assertGreater(len(set(lists)), 25)
        again = [tuple(hit["id"] for hit in run_eval.random_passage_hits(ids, f"item-{n}")) for n in reversed(range(30))]
        self.assertEqual(lists, list(reversed(again)))


class PlanTests(unittest.TestCase):
    def test_condition_plan_and_validation(self):
        self.assertEqual(run_eval.condition_plan("C4r"), (1, 0.0, 1.0, 1, "random"))
        for dataset in run_eval.DATASETS:
            self.assertEqual(run_eval.normalize_conditions(dataset, ["C4r"]), ("C4r",))
            self.assertNotIn("C4r", run_eval.normalize_conditions(dataset, None))
        with self.assertRaises(ValueError):
            run_eval.normalize_conditions("fever", ["C6"])
        with self.assertRaises(ValueError):
            run_eval.normalize_conditions("fever", ["C4x"])
        self.assertNotIn("C4r", run_eval.ALL_CONDITIONS)

    def test_prompt_name_uses_the_retrieval_templates(self):
        self.assertEqual(hr_core.prompt_name("truthfulqa", "C4r"), "truthfulqa_rag.txt")
        self.assertEqual(hr_core.prompt_name("fever", "C4r"), "fever_rag.txt")
        self.assertEqual(hr_core.prompt_name("halueval", "C4r"), "halueval_rag.txt")


class RunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "fake-model.gguf"
        self.model.write_bytes(b"fake model fixture")
        self.rows = {dataset: make_items(dataset) for dataset in run_eval.DATASETS}
        metadata = {"repo_commit": "test", "model_sha256": "x", "expected_model_sha256": "x", "n_ctx": 2048, "cuda_version": None, "hardware": {}}
        transformers = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: TokenizerStub()))
        patches = [
            patch.object(run_eval, "model_metadata", return_value=dict(metadata)),
            patch.object(run_eval, "load_retrievers", return_value=({}, corpus_records(), {})),
            patch.object(hr_core, "build_prompt", side_effect=lambda dataset, condition, item, passages=None:
                         (f"{dataset}|{condition}|{item['identity_sha256']}|{len(passages or [])}",
                          hashlib.sha256(f"{dataset}|{condition}|{item['identity_sha256']}|{len(passages or [])}".encode()).hexdigest())),
            patch.dict("sys.modules", {"transformers": transformers}),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def run_c4r(self, out, reverse=False):
        return run_eval.run_experiment(split="eval", datasets=run_eval.DATASETS, conditions=["C4r"], model_path=self.model,
                                       out_path=out, backend_name="fake", limit=2, reverse=reverse, backend=None,
                                       item_loader=lambda split, dataset: list(self.rows[dataset]))

    def test_c4r_rows_resume_and_order(self):
        normal, reverse = self.root / "normal.jsonl", self.root / "reverse.jsonl"
        self.assertEqual(self.run_c4r(normal), 6)
        rows = [json.loads(line) for line in normal.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row["condition"], "C4r")
            self.assertEqual([hit["rank"] for hit in row["retrieved"]], [1, 2, 3])
            self.assertEqual(len({hit["id"] for hit in row["retrieved"]}), 3)
            self.assertTrue(all(hit["id"].startswith("toy:") for hit in row["retrieved"]))
            self.assertIsInstance(row["retrieval_ms"], float)
            self.assertGreaterEqual(row["retrieval_ms"], 0.0)
            self.assertTrue(row["rendered_prompt"].endswith("|3"))  # three passages reached the prompt builder
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(self.run_c4r(normal), 0)
        self.assertEqual(out.getvalue().strip(), "new calls: 0")
        self.assertEqual(self.run_c4r(reverse, reverse=True), 6)
        reversed_rows = [json.loads(line) for line in reverse.read_text(encoding="utf-8").splitlines()]
        signature = lambda values: {(r["dataset"], r["identity_sha256"]): [h["id"] for h in r["retrieved"]] for r in values}
        self.assertEqual(signature(rows), signature(reversed_rows))


if __name__ == "__main__":
    unittest.main()
