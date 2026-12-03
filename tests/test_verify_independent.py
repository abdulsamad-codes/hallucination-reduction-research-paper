"""Synthetic fixtures for the independent results verifier."""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codes"))
import verify_independent as verify


class IndependentVerifierTests(unittest.TestCase):
    def test_record_parse_prompt_digest_and_seed(self):
        identity, condition, sample = "abc", "C1", 0
        seed_text = f"42|{identity}|{condition}|{sample}"
        row = {"dataset": "fever", "condition": condition, "identity_sha256": identity,
               "sample_index": sample, "raw_output": "SUPPORTS.", "parsed_label": "SUPPORTS",
               "correct": True, "gold": "SUPPORTS", "rendered_prompt": "fixture prompt",
               "rendered_prompt_sha256": hashlib.sha256(b"fixture prompt").hexdigest(),
               "seed": int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)}
        self.assertEqual(verify.verify_record(row), [])
        row["seed"] += 1
        self.assertIn("sample seed mismatch", verify.verify_record(row))

    def test_manifest_fixture_and_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.jsonl"
            content = b'{"row":1}\n'
            raw.write_bytes(content)
            manifest = {"files": {"raw.jsonl": {"bytes": len(content), "rows": 1,
                                                       "sha256": hashlib.sha256(content).hexdigest()}}}
            (root / "RAW_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            problems, loaded = verify.verify_manifest(root)
            self.assertEqual(problems, [])
            self.assertEqual(len(loaded["raw.jsonl"]), 1)
            manifest["files"]["raw.jsonl"]["rows"] = 2
            (root / "RAW_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            problems, _ = verify.verify_manifest(root)
            self.assertIn("row-count mismatch", problems[0])

    def test_absolute_and_relative_directory_paths(self):
        base = ROOT / "results" / "verification"
        with tempfile.TemporaryDirectory(dir=base) as temp:
            absolute = Path(temp)
            content = b'{"row":1}\n'
            raw = absolute / "raw.jsonl"
            raw.write_bytes(content)
            manifest = {"files": {"raw.jsonl": {"bytes": len(content), "rows": 1,
                                                       "sha256": hashlib.sha256(content).hexdigest()}}}
            (absolute / "RAW_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            with (absolute / "accuracy_table.csv").open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(["dataset", "condition", "items", "correct", "accuracy",
                                              "wilson_low", "wilson_high"])
            relative = absolute.relative_to(ROOT)
            for directory in (absolute, relative):
                problems, loaded = verify.verify_manifest(directory)
                self.assertEqual(problems, [])
                self.assertEqual(len(loaded["raw.jsonl"]), 1)
                self.assertEqual(verify.verify_accuracy({}, directory), [])

    def test_accuracy_and_comparison_math(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for condition, labels in (("C1", [True, False]), ("C2", [False, False])):
                for index, correct in enumerate(labels):
                    raw, gold = ("A", "A") if correct else ("B", "A")
                    prompt = f"{condition}-{index}"
                    rows.append({"dataset": "truthfulqa", "condition": condition,
                                 "identity_sha256": str(index), "sample_index": 0, "gold": gold,
                                 "raw_output": raw, "parsed_label": raw, "correct": correct,
                                 "rendered_prompt": prompt,
                                 "rendered_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                 "seed": int(hashlib.sha256(
                                     f"42|{index}|{condition}|0".encode()).hexdigest()[:8], 16)})
            items = verify.item_records(rows)
            accuracy = root / "accuracy_table.csv"
            with accuracy.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["dataset", "condition", "items", "correct",
                                                            "accuracy", "wilson_low", "wilson_high"])
                writer.writeheader()
                for condition, correct in (("C1", 1), ("C2", 0)):
                    low, high = verify.wilson(correct, 2)
                    writer.writerow({"dataset": "truthfulqa", "condition": condition, "items": 2,
                                     "correct": correct, "accuracy": correct / 2,
                                     "wilson_low": low, "wilson_high": high})
            self.assertEqual(verify.verify_accuracy(items, root), [])
            comparisons = root / "accuracy_comparisons.csv"
            with comparisons.open("w", newline="", encoding="utf-8") as stream:
                fields = ["dataset", "comparison", "items", "accuracy_a", "accuracy_b", "difference",
                          "help_a_right_b_wrong", "harm_a_wrong_b_right", "p_exact_mcnemar", "p_holm",
                          "holm_family_size"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({"dataset": "truthfulqa", "comparison": "C1 vs C2", "items": 2,
                                 "accuracy_a": 0.5, "accuracy_b": 0.0, "difference": 0.5,
                                 "help_a_right_b_wrong": 1, "harm_a_wrong_b_right": 0,
                                 "p_exact_mcnemar": 1.0, "p_holm": 1.0, "holm_family_size": 1})
            self.assertEqual(verify.verify_comparisons(items, comparisons, [("C1", "C2")]), [])


if __name__ == "__main__":
    unittest.main()
