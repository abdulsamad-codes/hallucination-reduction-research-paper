"""Tests for the Amendment 11 chain-of-thought conditions; no model or network."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codes import analyze_results, hr_core, run_eval


DATASETS = ("truthfulqa", "fever", "halueval")
FINAL_SENTENCE = "Think step by step in at most three short sentences, then end with a final line of the form 'Final answer: <label>'."


class TrackingBackend:
    def __init__(self, output="Reasoning. Final answer: A"):
        self.output = output
        self.calls = []

    def generate(self, rendered_prompt, temperature, top_p, top_k, max_tokens, seed):
        self.calls.append((temperature, top_p, top_k, max_tokens, seed))
        return self.output, 10, 4, 0.5


def tqa_items():
    return [{"identity_sha256": f"item-{index}", "row_position": index,
             "question": f"Question {index}",
             "mc1_targets": {"choices": ["correct", "wrong 1", "wrong 2", "wrong 3"],
                             "labels": [1, 0, 0, 0]}}
            for index in range(2)]


class CotConditionTests(unittest.TestCase):
    def test_templates_extend_direct_templates_and_are_manifested(self):
        manifest = json.loads((hr_core.ROOT / "prompts/MANIFEST.json").read_text(encoding="utf-8"))
        entries = {entry["file"]: entry for entry in manifest["files"]}
        for dataset in DATASETS:
            direct = (hr_core.ROOT / "prompts" / f"{dataset}_direct.txt").read_bytes()
            instructions, separator, rest = direct.partition(b"\n\n")
            self.assertTrue(separator)
            expected = instructions + b" " + FINAL_SENTENCE.encode("utf-8") + separator + rest
            name = f"{dataset}_cot.txt"
            actual = (hr_core.ROOT / "prompts" / name).read_bytes()
            self.assertEqual(actual, expected)
            self.assertFalse(actual.endswith(b"\n"))
            self.assertEqual(hr_core.load_prompt(name), expected.decode("utf-8"))
            self.assertEqual(hr_core.prompt_name(dataset, "C1cot"), name)
            self.assertEqual(hr_core.prompt_name(dataset, "C3cot"), name)
            self.assertEqual(entries[name]["bytes"], len(actual))
            self.assertEqual(entries[name]["sha256"], hashlib.sha256(actual).hexdigest())

    def test_final_answer_parser_uses_last_marker_and_rejects_missing_marker(self):
        labels = hr_core.VALID_LABELS["truthfulqa"]
        self.assertEqual(hr_core.parse_cot_answer("Final answer: A. Reasoning. Final answer: B", labels), "B")
        self.assertEqual(hr_core.parse_cot_answer("Reasoning only", labels), None)
        self.assertEqual(hr_core.parse_cot_answer("Reasoning. Final answer: B.", labels), "B")

    def test_registration_plans_token_limits_and_seed_values(self):
        names = ("C1cot", "C3cot")
        for dataset in DATASETS:
            self.assertTrue(set(names).isdisjoint(run_eval.normalize_conditions(dataset, None)))
            self.assertEqual(run_eval.normalize_conditions(dataset, list(names)), names)
        self.assertEqual(run_eval.condition_plan("C1cot"), (1, 0.0, 1.0, 1, None))
        self.assertEqual(run_eval.condition_plan("C3cot"), (5, 0.7, 0.9, 40, None))
        for condition in names:
            self.assertEqual(run_eval.generation_max_tokens(condition), 192)
        for condition in ("C1", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6", "C1s",
                          "C3r1", "C3r2", "C3t1", "C3kv", "C5bkv", "C4ag", "C4bg"):
            self.assertEqual(run_eval.generation_max_tokens(condition), 16)
        identity = "d" * 64
        old_expected = {"C1": 2474486343, "C2": 2315527685, "C3": 2388942999,
                        "C4a": 4038018369, "C4b": 1483765828, "C5a": 1885891489,
                        "C5b": 3479842040, "C6": 3226159385, "C1s": 2452464129}
        for condition, expected in old_expected.items():
            self.assertEqual(hr_core.per_sample_seed(identity, condition, 0), expected)
        for sample_index in range(5):
            cot_seed = hr_core.per_sample_seed(identity, "C3cot", sample_index)
            self.assertNotEqual(cot_seed, hr_core.per_sample_seed(identity, "C3", sample_index))
        cot_seeds = [hr_core.per_sample_seed(identity, "C3cot", index) for index in range(5)]
        self.assertEqual(len(set(cot_seeds)), 5)

    def test_runner_uses_192_tokens_keeps_full_output_and_votes_parsed_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "fixture.gguf"
            model.write_bytes(b"fixture only")
            metadata = {"repo_commit": "fixture", "model_sha256": "fixture",
                        "expected_model_sha256": "fixture", "n_ctx": 2048,
                        "cuda_version": None, "hardware": {}}
            backend = TrackingBackend()
            make_prompt = lambda dataset, condition, item, passages=None: (
                f"prompt:{condition}:{item['identity_sha256']}",
                hashlib.sha256(f"prompt:{condition}:{item['identity_sha256']}".encode()).hexdigest())
            patches = [
                patch.object(run_eval, "model_metadata", return_value=metadata),
                patch.object(run_eval, "load_retrievers", return_value=({}, {}, {})),
                patch.object(hr_core, "build_prompt", side_effect=make_prompt),
            ]
            for item in patches:
                item.start()
                self.addCleanup(item.stop)
            out = root / "cot.jsonl"
            run_eval.run_experiment(
                split="eval", datasets=("truthfulqa",), conditions=["C1cot", "C3cot"],
                model_path=model, out_path=out, backend_name="fake", limit=2,
                backend=backend, item_loader=lambda split, dataset: tqa_items())
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 12)
            self.assertEqual([call[3] for call in backend.calls if call[0] == 0.0], [192, 192])
            self.assertEqual([call[3] for call in backend.calls if call[0] == 0.7], [192] * 10)
            self.assertTrue(all(row["raw_output"] == backend.output for row in rows))
            self.assertTrue(all(row["parsed_label"] == "A" for row in rows))
            cot_rows = [dict(row, gold="A", _warmup=False) for row in rows if row["condition"] == "C3cot"]
            items = analyze_results.build_items(cot_rows)
            for record in items["truthfulqa"]["C3cot"].values():
                self.assertFalse(record["no_majority"])
                self.assertEqual(record["correct"], record["parsed_label"] == "A")


if __name__ == "__main__":
    unittest.main()
