"""Unit tests for codes/analyze_results.py (no model, no network)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from codes import analyze_results as ar


def make_row(dataset, condition, identity, sample, label, gold, latency=10.0, retrieval=None, answer="x"):
    return {"dataset": dataset, "condition": condition, "identity_sha256": identity, "sample_index": sample,
            "parsed_label": label, "gold": gold, "correct": label == gold, "latency_ms": latency,
            "retrieval_ms": retrieval, "answer_text": answer, "prompt_tokens": 100, "_warmup": False}


class StatisticsTests(unittest.TestCase):
    def test_wilson_known_value(self):
        low, high = ar.wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)
        self.assertIsNone(ar.wilson(0, 0))

    def test_exact_mcnemar(self):
        self.assertAlmostEqual(ar.mcnemar_exact(3, 0), 0.25)
        self.assertAlmostEqual(ar.mcnemar_exact(10, 2), 2 * 79 / 4096)
        self.assertEqual(ar.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(ar.mcnemar_exact(5, 5), 1.0)

    def test_holm_adjustment(self):
        adjusted = ar.holm([0.01, 0.04, 0.03])
        for got, want in zip(adjusted, [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(ar.holm([0.5]), [0.5])
        self.assertTrue(all(value <= 1.0 for value in ar.holm([0.9, 0.8, 0.7])))

    def test_strict_vote_and_plurality(self):
        self.assertEqual(ar.strict_vote(["A", "A", "A", "B", "B"]), "A")
        self.assertIsNone(ar.strict_vote(["A", "A", "B", "B", "C"]))
        self.assertEqual(ar.strict_vote(["A", "A", "A", None, None]), "A")
        self.assertIsNone(ar.strict_vote(["A", "A", None, None, None]))
        self.assertIsNone(ar.strict_vote([None] * 5))
        self.assertEqual(ar.plurality(["A", "A", "B", "B", "C"]), (None, True))
        self.assertEqual(ar.plurality(["A", "A", "B", "C", "D"]), ("A", False))

    def test_bootstrap_is_deterministic_and_sensible(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
        self.assertEqual(ar.bootstrap_ci(values, "median"), ar.bootstrap_ci(values, "median"))
        self.assertEqual(ar.bootstrap_ci(np.full(20, 2.0), "mean"), (2.0, 2.0))
        low, high = ar.bootstrap_ci(values, "mean")
        self.assertLessEqual(low, values.mean())
        self.assertGreaterEqual(high, values.mean())


class ItemTests(unittest.TestCase):
    def test_voting_item_cost_and_correctness(self):
        rows = [make_row("fever", "C5a", "i1", s, "SUPPORTS" if s < 3 else "REFUTES", "SUPPORTS", 10.0, 3.0) for s in range(5)]
        items = ar.build_items(rows)
        record = items["fever"]["C5a"]["i1"]
        self.assertTrue(record["correct"])
        self.assertFalse(record["no_majority"])
        self.assertAlmostEqual(record["generation_ms"], 50.0)
        self.assertAlmostEqual(record["end_to_end_ms"], 53.0)

    def test_no_majority_counts_as_wrong(self):
        labels = ["A", "A", "B", "B", "C"]
        rows = [make_row("truthfulqa", "C3", "i1", s, labels[s], "A") for s in range(5)]
        record = ar.build_items(rows)["truthfulqa"]["C3"]["i1"]
        self.assertFalse(record["correct"])
        self.assertTrue(record["no_majority"])

    def test_invalid_output_counts_as_wrong_single_sample(self):
        record = ar.build_items([make_row("fever", "C1", "i1", 0, None, "SUPPORTS")])["fever"]["C1"]["i1"]
        self.assertFalse(record["correct"])
        self.assertEqual(record["invalid_rows"], 1)

    def test_warmup_flags_first_rows_of_each_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("a.jsonl", "b.jsonl"):
                path = Path(tmp) / name
                with path.open("w", encoding="utf-8") as target:
                    for i in range(7):
                        target.write(json.dumps(make_row("fever", "C1", f"{name}{i}", 0, "SUPPORTS", "SUPPORTS")) + "\n")
                paths.append(path)
            rows = ar.read_files(paths, 5)
        flags = [row["_warmup"] for row in rows]
        self.assertEqual(flags, ([True] * 5 + [False] * 2) * 2)


class ComparisonTests(unittest.TestCase):
    def test_paired_comparison_counts_and_p_value(self):
        rows = []
        for i in range(10):
            a_right = i < 3 or i >= 7        # items 0-2 and 7-9 right under C4a
            b_right = i >= 7                 # items 7-9 right under C1
            rows.append(make_row("fever", "C4a", f"i{i}", 0, "S" if a_right else "R", "S"))
            rows.append(make_row("fever", "C1", f"i{i}", 0, "S" if b_right else "R", "S"))
        result = ar.accuracy_comparisons(ar.build_items(rows))
        self.assertEqual(len(result), 1)
        row = result[0]
        self.assertEqual(row["comparison"], "C4a vs C1")
        self.assertEqual((row["help_a_right_b_wrong"], row["harm_a_wrong_b_right"]), (3, 0))
        self.assertAlmostEqual(row["p_exact_mcnemar"], 0.25)
        self.assertAlmostEqual(row["p_holm"], 0.25)
        self.assertAlmostEqual(row["difference"], 0.3)

    def test_time_comparison_excludes_warmup_items(self):
        rows = []
        for i in range(6):
            a = make_row("fever", "C4a", f"i{i}", 0, "S", "S", latency=20.0, retrieval=5.0)
            b = make_row("fever", "C1", f"i{i}", 0, "S", "S", latency=10.0)
            a["_warmup"] = i == 0
            rows += [a, b]
        items = ar.build_items(rows)
        main = ar.time_comparisons(items, True)[0]
        everything = ar.time_comparisons(items, False)[0]
        self.assertEqual(main["items"], 5)
        self.assertEqual(everything["items"], 6)
        self.assertAlmostEqual(main["end_to_end_median_diff_ms"], 15.0)
        self.assertAlmostEqual(main["generation_median_diff_ms"], 10.0)


class ExploratoryFamilyTests(unittest.TestCase):
    def test_exploratory_pairs_form_their_own_family(self):
        rows = []
        for i in range(10):
            rows.append(make_row("truthfulqa", "C1", f"i{i}", 0, "A" if i < 4 else "B", "A"))
            rows.append(make_row("truthfulqa", "C4a", f"i{i}", 0, "A" if i < 7 else "B", "A"))
            rows.append(make_row("truthfulqa", "C4b", f"i{i}", 0, "A" if i < 8 else "B", "A"))
            rows.append(make_row("truthfulqa", "C4r", f"i{i}", 0, "A" if i < 6 else "B", "A"))
        items = ar.build_items(rows)
        exploratory = ar.accuracy_comparisons(items, ar.exploratory_for, "exploratory")
        self.assertEqual([row["comparison"] for row in exploratory], ["C4r vs C1", "C4a vs C4r", "C4b vs C4r"])
        self.assertTrue(all(row["family"] == "exploratory" and row["holm_family_size"] == 3 for row in exploratory))
        confirmatory = ar.accuracy_comparisons(items)
        self.assertTrue(all("C4r" not in row["comparison"] for row in confirmatory))
        self.assertTrue(all("family" not in row for row in confirmatory))
        first = exploratory[0]
        self.assertEqual((first["help_a_right_b_wrong"], first["harm_a_wrong_b_right"]), (2, 0))
        self.assertAlmostEqual(first["p_exact_mcnemar"], 0.5)


    def test_six_comparisons_when_all_exploratory_conditions_exist(self):
        rows = []
        for i in range(10):
            for condition, cut in (("C1", 4), ("C4a", 7), ("C4b", 8), ("C4r", 6), ("C4ta", 7), ("C4td", 6)):
                rows.append(make_row("fever", condition, f"i{i}", 0, "S" if i < cut else "R", "S"))
        exploratory = ar.accuracy_comparisons(ar.build_items(rows), ar.exploratory_for, "exploratory")
        self.assertEqual([row["comparison"] for row in exploratory],
                         ["C4r vs C1", "C4a vs C4r", "C4b vs C4r", "C4ta vs C4a", "C4td vs C4a", "C4ta vs C4td"])
        self.assertTrue(all(row["holm_family_size"] == 6 for row in exploratory))


if __name__ == "__main__":
    unittest.main()
