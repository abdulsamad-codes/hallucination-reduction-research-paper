"""Synthetic fixtures for the descriptive extras tables."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codes"))
import descriptive_extras as extras


class IndependentScriptFixtureTests(unittest.TestCase):
    def test_descriptive_vote_counts_strict_labels(self):
        rows = [{"dataset": "truthfulqa", "condition": "C3", "identity_sha256": "x",
                 "raw_output": label, "sample_index": i}
                for i, label in enumerate(["A", "A", "A", "B", "not a label"])]
        result = extras.make_vote_rows(rows)[0]
        self.assertEqual(result["items"], 1)
        self.assertEqual(result["top_count_3"], 1)
        self.assertEqual(result["invalid_samples"], 1)

    def test_descriptive_labels_and_cpu_gpu_join(self):
        item = {"dataset": "fever", "condition": "C1", "identity_sha256": "i",
                "sample_index": 0, "gold": "SUPPORTS", "raw_output": "SUPPORTS.",
                "rendered_prompt_sha256": "p", "retrieved": [{"id": "d"}]}
        dist = extras.make_letter_rows([item])[0]
        self.assertEqual(json.loads(dist["predicted_distribution"]), {"SUPPORTS": 1})
        joined = extras.make_cpu_gpu_rows([item], [dict(item)])[0]
        self.assertEqual(joined["n_rows"], 1)
        self.assertEqual(joined["same_raw_output"], 1)


if __name__ == "__main__":
    unittest.main()
