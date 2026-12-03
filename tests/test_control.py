"""Tests for Amendment 10's C4e no-passage template control."""

import hashlib
import io
import json
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from codes import hr_core, run_eval


ROOT = Path(__file__).resolve().parents[1]


def make_items(dataset):
    items = []
    for index in range(2):
        item = {"identity_sha256": f"{dataset}-{index}", "row_position": index}
        if dataset == "truthfulqa":
            item.update(question=f"question {index}", mc1_targets={
                "choices": ["correct", "wrong1", "wrong2", "wrong3"], "labels": [1, 0, 0, 0]})
        elif dataset == "fever":
            item.update(claim=f"claim {index}", label="SUPPORTED" if index == 0 else "REFUTED", evidence=[])
        else:
            item.update(question=f"question {index}", knowledge=f"knowledge {index}",
                        right_answer=f"right {index}", hallucinated_answer=f"wrong {index}")
        items.append(item)
    return items


class ControlTests(unittest.TestCase):
    def test_prompt_is_c4a_template_with_only_passage_texts_replaced(self):
        identity = types.SimpleNamespace(render=lambda messages, **kwargs: messages[0]["content"])
        with patch.object(hr_core, "_compiled_chat_template", return_value=identity):
            for dataset in run_eval.DATASETS:
                item = make_items(dataset)[0]
                texts = ["fixture passage alpha", "fixture passage beta", "fixture passage gamma"]
                c4a, _ = hr_core.build_prompt(dataset, "C4a", item,
                                              [{"text": text} for text in texts])
                c4e, _ = hr_core.build_prompt(dataset, "C4e", item, hr_core.no_passage_slots())
                expected = c4a
                for text in texts:
                    expected = expected.replace(text, "(no passage)")
                self.assertEqual(c4e, expected)
                self.assertEqual(hr_core.prompt_name(dataset, "C4e"), hr_core.prompt_name(dataset, "C4a"))

    def test_defaults_exclude_c4e_and_explicit_selection_is_valid(self):
        self.assertNotIn("C4e", run_eval.ALL_CONDITIONS)
        for dataset in run_eval.DATASETS:
            self.assertNotIn("C4e", run_eval.normalize_conditions(dataset, None))
            self.assertEqual(run_eval.normalize_conditions(dataset, ["C4e"]), ("C4e",))
        self.assertEqual(run_eval.condition_plan("C4e"), (1, 0.0, 1.0, 1, None))

    def test_fake_run_rows_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "fixture.gguf"
            model.write_bytes(b"fixture")
            output = root / "c4e.jsonl"
            metadata = {"repo_commit": "fixture", "model_sha256": "fixture",
                        "expected_model_sha256": "fixture", "n_ctx": 2048,
                        "cuda_version": None, "hardware": {}}
            loader = lambda split, dataset: make_items(dataset)
            with patch.object(run_eval, "model_metadata", return_value=metadata), \
                    patch.object(hr_core, "load_corpus", side_effect=AssertionError("C4e must not load a corpus")), \
                    patch.object(hr_core, "_compiled_chat_template",
                                 return_value=types.SimpleNamespace(
                                     render=lambda messages, **kwargs: messages[0]["content"])):
                first_backend = hr_core.FakeBackend(["A"] * 6)
                self.assertEqual(run_eval.run_experiment(
                    split="eval", datasets=run_eval.DATASETS, conditions=["C4e"],
                    model_path=model, out_path=output, backend_name="fake", limit=2,
                    backend=first_backend, item_loader=loader), 6)
                rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 6)
                self.assertEqual({dataset: sum(row["dataset"] == dataset for row in rows)
                                  for dataset in run_eval.DATASETS}, {dataset: 2 for dataset in run_eval.DATASETS})
                for row in rows:
                    self.assertEqual(row["condition"], "C4e")
                    self.assertEqual(row["retrieved"], [])
                    self.assertIsNone(row["retrieval_ms"])
                    self.assertEqual((row["temperature"], row["top_p"], row["top_k"]), (0.0, 1.0, 1))
                    self.assertEqual(row["rendered_prompt_sha256"],
                                     hashlib.sha256(row["rendered_prompt"].encode("utf-8")).hexdigest())
                saved = output.read_bytes()
                captured = io.StringIO()
                with redirect_stdout(captured):
                    self.assertEqual(run_eval.run_experiment(
                        split="eval", datasets=run_eval.DATASETS, conditions=["C4e"],
                        model_path=model, out_path=output, backend_name="fake", limit=2,
                        backend=hr_core.FakeBackend([]), item_loader=loader), 0)
                self.assertIn("new calls: 0", captured.getvalue())
                self.assertEqual(output.read_bytes(), saved)
                self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 6)


if __name__ == "__main__":
    unittest.main()
