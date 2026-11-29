"""Unit tests for codes/check_tfidf_hosts.py helpers (no model, no network, no corpora)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from codes import check_tfidf_hosts as chk


class HelperTests(unittest.TestCase):
    def test_saved_lists_reads_only_c4a_sample_zero(self):
        rows = [
            {"condition": "C4a", "identity_sha256": "i1", "sample_index": 0, "retrieved": [{"id": "a"}, {"id": "b"}, {"id": "c"}]},
            {"condition": "C4b", "identity_sha256": "i1", "sample_index": 0, "retrieved": [{"id": "z"}]},
            {"condition": "C5a", "identity_sha256": "i1", "sample_index": 1, "retrieved": [{"id": "y"}]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            self.assertEqual(chk.saved_lists(path), {"i1": ["a", "b", "c"]})

    def test_compare_lists(self):
        saved = {"i1": ["a", "b", "c"], "i2": ["a", "b", "c"], "i3": ["a", "b", "c"], "i4": ["a", "b", "c"]}
        local = {"i1": ["a", "b", "c"], "i2": ["b", "a", "c"], "i3": ["a", "b", "d"], "i5": ["a"]}
        result = chk.compare_lists(saved, local)
        self.assertEqual(result["items"], 3)
        self.assertEqual(result["identical_ordered_list"], 1)
        self.assertEqual(result["identical_set"], 2)
        self.assertEqual(result["identical_rank1"], 2)
        self.assertEqual(chk.compare_lists({"x": ["a"]}, {"y": ["a"]}), {"items": 0})

    def test_tie_report_small_and_cut_cases(self):
        small = chk.tie_report(["one two three", "two three four"])
        self.assertFalse(small["cut_applies"])
        texts = ["alpha beta gamma delta", "alpha beta epsilon zeta", "alpha eta theta iota"]
        cut = chk.tie_report(texts, ngram_range=(1, 1), max_features=5)
        self.assertTrue(cut["cut_applies"])
        self.assertEqual(cut["n_terms"], 9)
        self.assertEqual(cut["cutoff_total_count"], 1)
        self.assertEqual(cut["terms_above_cutoff"], 2)       # alpha (3) and beta (2)
        self.assertEqual(cut["terms_tied_at_cutoff"], 7)
        self.assertEqual(cut["tied_terms_kept"], 3)
        self.assertTrue(cut["tie_decides_selection"])


if __name__ == "__main__":
    unittest.main()
