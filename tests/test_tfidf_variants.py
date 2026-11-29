"""Tests for the TF-IDF tie-order variants C4ta and C4td (Amendment 9). No model, no network."""
from __future__ import annotations

import hashlib
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from codes import hr_core, run_eval, tfidf_variants


class TokenizerStub:
    def encode(self, text, add_special_tokens=False):
        return list(range(min(len(text), 8)))


def toy_records(count=40):
    topics = ["river", "mountain", "ocean", "forest", "desert", "island", "valley", "glacier"]
    return [{"id": f"toy:{i}", "text": f"{topics[i % 8]} number {i} near the {topics[(i * 3) % 8]} region story {i % 5}",
             "key": f"k{i:03d}", "source": "toy"} for i in range(count)]


class VocabularyTests(unittest.TestCase):
    TEXTS = ["alpha beta gamma delta", "alpha beta epsilon zeta", "alpha eta theta iota"]

    def test_ties_follow_the_chosen_alphabetical_order(self):
        asc = tfidf_variants.select_vocabulary(self.TEXTS, "asc", max_features=5, ngram_range=(1, 1))
        desc = tfidf_variants.select_vocabulary(self.TEXTS, "desc", max_features=5, ngram_range=(1, 1))
        self.assertEqual(asc, sorted(["alpha", "beta", "delta", "epsilon", "eta"]))
        self.assertEqual(desc, sorted(["alpha", "beta", "zeta", "theta", "iota"]))
        with self.assertRaises(ValueError):
            tfidf_variants.select_vocabulary(self.TEXTS, "random")

    def test_no_cut_keeps_every_term(self):
        everything = tfidf_variants.select_vocabulary(self.TEXTS, "asc", max_features=100, ngram_range=(1, 1))
        self.assertEqual(len(everything), 9)


class RetrieverTests(unittest.TestCase):
    def test_equals_the_frozen_retriever_when_the_cut_does_not_bind(self):
        records = toy_records()
        frozen = hr_core.TfidfRetriever(records)
        for order in ("asc", "desc"):
            variant = tfidf_variants.TieOrderTfidfRetriever(records, order)
            for query in ("river near the island story 2", "glacier region number 7", "valley mountain forest"):
                expected, got = frozen.retrieve(query, 3), variant.retrieve(query, 3)
                self.assertEqual([h["id"] for h in expected], [h["id"] for h in got])
                np.testing.assert_allclose([h["score"] for h in expected], [h["score"] for h in got], rtol=1e-9)

    def test_deterministic_and_order_dependent_when_the_cut_binds(self):
        records = toy_records()
        first = tfidf_variants.TieOrderTfidfRetriever(records, "asc", max_features=12)
        second = tfidf_variants.TieOrderTfidfRetriever(records, "asc", max_features=12)
        desc = tfidf_variants.TieOrderTfidfRetriever(records, "desc", max_features=12)
        query = "river near the island story 2"
        self.assertEqual(first.retrieve(query), second.retrieve(query))
        self.assertNotEqual(sorted(first.vectorizer.vocabulary_), sorted(desc.vectorizer.vocabulary_))
        self.assertEqual(len(first.vectorizer.vocabulary_), 12)


class RunnerTests(unittest.TestCase):
    def test_conditions_and_plans(self):
        self.assertEqual(run_eval.condition_plan("C4ta"), (1, 0.0, 1.0, 1, "tfidf_asc"))
        self.assertEqual(run_eval.condition_plan("C4td"), (1, 0.0, 1.0, 1, "tfidf_desc"))
        for dataset in run_eval.DATASETS:
            self.assertEqual(run_eval.normalize_conditions(dataset, ["C4ta", "C4td", "C4r"]), ("C4ta", "C4td", "C4r"))
            for name in ("C4ta", "C4td", "C4r"):
                self.assertNotIn(name, run_eval.normalize_conditions(dataset, None))
        self.assertEqual(hr_core.prompt_name("fever", "C4ta"), "fever_rag.txt")

    def test_load_retrievers_builds_the_variants(self):
        records = toy_records()
        with patch.object(hr_core, "load_corpus", return_value=records):
            instances, by_id, build = run_eval.load_retrievers("fever", ("C4ta", "C4td"))
            self.assertEqual(set(instances), {"tfidf_asc", "tfidf_desc"})
            self.assertEqual(set(build), {"tfidf_asc", "tfidf_desc"})
            self.assertEqual(len(by_id), len(records))
            instances, by_id, build = run_eval.load_retrievers("fever", ("C1",))
            self.assertEqual((instances, by_id, build), ({}, {}, {}))
            instances, by_id, build = run_eval.load_retrievers("fever", ("C4a", "C4ta"))
            self.assertEqual(set(instances), {"tfidf", "tfidf_asc"})

    def test_run_experiment_uses_the_variant_rankers(self):
        class Ranker:
            def __init__(self, ident):
                self.ident = ident
                self.calls = 0

            def retrieve(self, query, top_k=3):
                self.calls += 1
                return [{"id": self.ident, "rank": 1, "score": 1.0}]

        rankers = {"tfidf_asc": Ranker("toy:asc"), "tfidf_desc": Ranker("toy:desc")}
        records = {"toy:asc": {"id": "toy:asc", "text": "a", "key": "a", "source": "t"}, "toy:desc": {"id": "toy:desc", "text": "d", "key": "d", "source": "t"}}
        items = {d: [{"identity_sha256": f"{d}-{i}", "row_position": i, **({"question": "q", "mc1_targets": {"choices": ["c", "w1", "w2", "w3"], "labels": [1, 0, 0, 0]}} if d == "truthfulqa" else {"claim": "c", "label": "SUPPORTED", "evidence": []} if d == "fever" else {"question": "q", "knowledge": "k", "right_answer": "r", "hallucinated_answer": "w"})} for i in range(2)] for d in run_eval.DATASETS}
        transformers = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: TokenizerStub()))
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.gguf"
            model.write_bytes(b"x")
            metadata = {"repo_commit": "t", "model_sha256": "x", "expected_model_sha256": "x", "n_ctx": 2048, "cuda_version": None, "hardware": {}}
            with patch.object(run_eval, "model_metadata", return_value=metadata), \
                    patch.object(run_eval, "load_retrievers", return_value=(rankers, records, {})), \
                    patch.object(hr_core, "build_prompt", side_effect=lambda dataset, condition, item, passages=None:
                                 (f"{dataset}|{condition}|{len(passages or [])}", hashlib.sha256(f"{dataset}|{condition}".encode()).hexdigest())), \
                    patch.dict("sys.modules", {"transformers": transformers}):
                out = Path(tmp) / "raw.jsonl"
                calls = run_eval.run_experiment(split="eval", datasets=run_eval.DATASETS, conditions=["C4ta", "C4td"], model_path=model,
                                                out_path=out, backend_name="fake", limit=2, backend=None,
                                                item_loader=lambda split, dataset: list(items[dataset]))
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(calls, 12)
        for row in rows:
            expected = "toy:asc" if row["condition"] == "C4ta" else "toy:desc"
            self.assertEqual([h["id"] for h in row["retrieved"]], [expected])
            self.assertIsInstance(row["retrieval_ms"], float)
        self.assertEqual(rankers["tfidf_asc"].calls, 6)
        self.assertEqual(rankers["tfidf_desc"].calls, 6)


if __name__ == "__main__":
    unittest.main()
