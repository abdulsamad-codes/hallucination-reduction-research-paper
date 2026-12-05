"""Tests for Amendment 11 gold-included corpus and retrieval helpers."""

import unittest

from codes import build_corpora, hr_core, run_eval


class GoldIncludedTests(unittest.TestCase):
    def test_gold_inclusion_and_normalized_deduplication(self):
        base = build_corpora.make_records({"base text": "Base text"}, "base")
        result = build_corpora.add_normalized_gold(
            base, ["New\u00a0 Passage", "new passage", "   ", "Base text"], "gold")
        self.assertEqual(len(result), 2)
        self.assertEqual({row["key"] for row in result}, {"base text", "new passage"})

    def test_gold_top3_flag_matches_normalized_text(self):
        fever = {"gold_evidence_texts": ["Evidence  ONE", "Second"]}
        self.assertEqual(set(hr_core.gold_included_texts("fever", fever)), {"evidence one", "second"})
        self.assertEqual(hr_core.gold_included_texts("halueval", {"knowledge": " Gold\u00a0Fact "}), ["gold fact"])
        self.assertEqual(hr_core.gold_included_texts("truthfulqa", {"best_answer": " Best\nAnswer "}), ["best answer"])
        top = [{"key": "evidence one"}, {"key": "unrelated"}, {"key": "other"}]
        gold = set(hr_core.gold_included_texts("fever", fever))
        self.assertTrue(any(record["key"] in gold for record in top[:3]))
        self.assertFalse(any(record["key"] in gold for record in [{"key": "unrelated"}] * 3))

    def test_conditions_not_default_and_seed_is_new_deterministic(self):
        for dataset in run_eval.DATASETS:
            defaults = run_eval.normalize_conditions(dataset, None)
            self.assertNotIn("C4ag", defaults)
            self.assertNotIn("C4bg", defaults)
            self.assertEqual(run_eval.normalize_conditions(dataset, ["C4ag", "C4bg"]), ("C4ag", "C4bg"))
        identity = "fixture-item"
        for condition in ("C4ag", "C4bg"):
            first = hr_core.per_sample_seed(identity, condition, 0)
            self.assertEqual(first, hr_core.per_sample_seed(identity, condition, 0))
            self.assertNotEqual(first, hr_core.per_sample_seed(identity, "C4a" if condition == "C4ag" else "C4b", 0))


if __name__ == "__main__":
    unittest.main()
