"""Static and fake-run coverage for the isolated Qwen2.5-7B notebook."""
import json
import hashlib
import tempfile
import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from codes import hr_core, run_eval

ROOT = Path(__file__).resolve().parents[1]
MODEL2_TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"


class _IdentityTemplate:
    def render(self, *, messages, **kwargs):
        return "<|im_start|>user\\n" + messages[0]["content"] + "<|im_end|>\\n<|im_start|>assistant\\n"


class _Ranker:
    def retrieve(self, query, top_k=3):
        return [{"id": f"record-{index}", "rank": index + 1, "score": 1.0 - index}
                for index in range(top_k)]


def _synthetic_items(dataset, count=5):
    rows = []
    for index in range(count):
        row = {"identity_sha256": hashlib.sha256(f"{dataset}-{index}".encode()).hexdigest(),
               "row_position": index}
        if dataset == "truthfulqa":
            row.update({"question": f"question {index}", "mc1_targets": {
                "choices": ["correct", "wrong 1", "wrong 2", "wrong 3", "wrong 4"],
                "labels": [1, 0, 0, 0, 0]}, "best_answer": "correct"})
        elif dataset == "fever":
            row.update({"claim": f"claim {index}", "label": "SUPPORTS", "evidence": []})
        else:
            row.update({"question": f"question {index}", "knowledge": "fixture knowledge",
                        "right_answer": "correct", "hallucinated_answer": "incorrect"})
        rows.append(row)
    return rows


def _fake_retrievers(dataset, conditions):
    records = {f"record-{index}": {"id": f"record-{index}", "key": f"key-{index}",
                                    "text": f"fixture passage {index}"} for index in range(3)}
    return {"tfidf": _Ranker(), "bm25": _Ranker()}, records, {"tfidf": 0.0, "bm25": 0.0}


class Model2NotebookTests(unittest.TestCase):
    def test_model2_notebook_is_compilable_and_keeps_outputs_separate(self):
        path = ROOT / "kaggle/s4_model2.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        sources = []
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            executable = "\n".join(line for line in source.splitlines()
                                     if not line.lstrip().startswith(("!", "%")))
            compile(executable, f"s4_model2.ipynb:cell-{index}", "exec")
            sources.append(source)
        source = "\n".join(sources)
        self.assertIn('lmstudio-community/Qwen2.5-7B-Instruct-GGUF', source)
        self.assertIn('Qwen2.5-7B-Instruct-Q4_K_M.gguf', source)
        self.assertIn('"/kaggle/working/results_model2"', source)
        self.assertIn('"--expected-model-sha256", model_sha256', source)
        self.assertIn('"--expected-template-sha256", MODEL2_TEMPLATE_SHA256', source)
        self.assertIn('"--model-repository", MODEL2_REPOSITORY', source)
        self.assertIn('"MODEL2 SHA-256:"', source)
        self.assertIn("HfApi(token=False)", source)
        self.assertIn("token=False", source)
        self.assertIn("results_model2.zip", source)
        self.assertNotIn("qwen2.5-3b-instruct-q4_k_m.gguf", source.lower())

    def test_model2_hash_can_be_run_with_fake_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "fixture-7b.gguf"
            model.write_bytes(b"fixture bytes standing in for the S4 model")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            output = root / "results_model2.jsonl"
            items = [{"identity_sha256": "a" * 64, "row_position": 0, "question": "fixture question",
                      "mc1_targets": {"choices": ["right", "wrong 1", "wrong 2", "wrong 3"],
                                       "labels": [1, 0, 0, 0]}}]
            hr_core._compiled_chat_template.cache_clear()
            with patch.object(hr_core, "_chat_template", return_value=(
                    "{% for message in messages %}<|im_start|>{{ message['role'] }}\\n"
                    "{{ message['content'] }}<|im_end|>\\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\\n{% endif %}")), \
                 patch.object(hr_core, "ACTIVE_CHAT_TEMPLATE_SHA256", None), \
                 patch.object(run_eval, "command_capture", return_value={"returncode": 1, "stdout": "", "stderr": "fixture"}), \
                 patch.object(run_eval, "package_version", return_value="fixture"):
                run_eval.run_experiment(
                    split="eval", datasets=("truthfulqa",), conditions=["C1"],
                    model_path=model, out_path=output, backend_name="fake",
                    expected_model_sha256=digest,
                    expected_template_sha256=MODEL2_TEMPLATE_SHA256,
                    model_repository="lmstudio-community/Qwen2.5-7B-Instruct-GGUF",
                    item_loader=lambda split, dataset: items,
                )
            hr_core._compiled_chat_template.cache_clear()
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            metadata = json.loads(Path(str(output) + ".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(metadata["model_sha256"], digest)
            self.assertEqual(metadata["expected_model_sha256"], digest)
            self.assertEqual(metadata["chat_template_sha256"], MODEL2_TEMPLATE_SHA256)
            self.assertEqual(metadata["model_repository"], "lmstudio-community/Qwen2.5-7B-Instruct-GGUF")
            self.assertEqual(rows[0]["model_sha256"], digest)
            self.assertEqual(rows[0]["chat_template_sha256"], MODEL2_TEMPLATE_SHA256)

    def test_s4_run_commands_use_the_explicit_template_pin(self):
        notebook = json.loads((ROOT / "kaggle/s4_model2.ipynb").read_text(encoding="utf-8"))
        run_cells = ["".join(cell["source"]) for cell in notebook["cells"]
                     if cell["cell_type"] == "code"
                     and "codes/run_eval.py" in "".join(cell["source"])
                     and "--expected-template-sha256" in "".join(cell["source"])]
        self.assertEqual(len(run_cells), 2)
        all_source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
        self.assertIn(f'MODEL2_TEMPLATE_SHA256 = "{MODEL2_TEMPLATE_SHA256}"', all_source)
        for source in run_cells:
            self.assertIn("--expected-template-sha256", source)
            self.assertIn("MODEL2_TEMPLATE_SHA256", source)
            self.assertIn("--model-repository", source)

    def test_fake_s4_smoke_all_datasets_and_resume_without_duplicate_rows(self):
        if os.environ.get("HR_CLEAN_BUNDLE_TEST") == "1":
            self.assertFalse((ROOT / "data/corpora").exists())
            self.assertFalse(any((ROOT / "results").rglob("raw_*.jsonl")))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "tiny-model.gguf"
            model.write_bytes(b"tiny model identity fixture")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            outputs = root / "outputs"
            outputs.mkdir()
            rows_by_dataset = {dataset: _synthetic_items(dataset) for dataset in run_eval.DATASETS}
            output_counts = {
                dataset: sum(run_eval.condition_plan(condition)[0]
                             for condition in run_eval.normalize_conditions(dataset, None)) * 3
                for dataset in run_eval.DATASETS
            }
            prescribed = (["A"] * output_counts["truthfulqa"]
                          + ["SUPPORTS"] * output_counts["fever"]
                          + ["A"] * output_counts["halueval"])
            common_patches = [
                patch.object(run_eval, "load_retrievers", side_effect=_fake_retrievers),
                patch.object(run_eval, "command_capture", return_value={"returncode": 1, "stdout": "", "stderr": "fixture"}),
                patch.object(run_eval, "package_version", return_value="fixture"),
                patch.object(hr_core, "_compiled_chat_template", return_value=_IdentityTemplate()),
                patch.object(hr_core, "ACTIVE_CHAT_TEMPLATE_SHA256", None),
                patch("time.perf_counter", return_value=10.0),
            ]
            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], common_patches[4], common_patches[5]:
                calls = run_eval.run_experiment(
                    split="eval", datasets=run_eval.DATASETS, conditions=None, model_path=model,
                    out_path=outputs / "s4_all.jsonl", backend_name="fake", limit=3,
                    expected_model_sha256=digest,
                    item_loader=lambda split, dataset: rows_by_dataset[dataset],
                    backend=hr_core.FakeBackend(prescribed),
                )
            self.assertEqual(calls, sum(output_counts.values()))
            generated = [json.loads(line) for line in (outputs / "s4_all.jsonl").read_text(encoding="utf-8").splitlines()]
            for dataset in run_eval.DATASETS:
                self.assertEqual(sum(row["dataset"] == dataset for row in generated), output_counts[dataset])
                for row in (item for item in generated if item["dataset"] == dataset):
                    self.assertEqual(row["model_sha256"], digest)
                    self.assertEqual(row["chat_template_sha256"], hr_core.expected_chat_template_sha256())

            def perform(out, backend):
                return run_eval.run_experiment(
                    split="eval", datasets=run_eval.DATASETS, conditions=["C1", "C3", "C5a", "C5b"],
                    model_path=model, out_path=out, backend_name="fake", limit=3,
                    expected_model_sha256=digest,
                    item_loader=lambda split, dataset: rows_by_dataset[dataset], backend=backend,
                )

            class StopAfter:
                def __init__(self, count):
                    self.count, self.calls = count, 0

                def generate(self, prompt, temperature, top_p, top_k, max_tokens, seed):
                    if self.calls >= self.count:
                        raise RuntimeError("simulated session interruption")
                    self.calls += 1
                    return "A", 0, 0, 0.0

            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], common_patches[4], common_patches[5]:
                with self.assertRaisesRegex(RuntimeError, "simulated session interruption"):
                    perform(outputs / "resume.jsonl", StopAfter(40))
                perform(outputs / "resume.jsonl", hr_core.FakeBackend(["A"] * 500))
                perform(outputs / "uninterrupted.jsonl", hr_core.FakeBackend(["A"] * 500))
            resumed = (outputs / "resume.jsonl").read_bytes()
            uninterrupted = (outputs / "uninterrupted.jsonl").read_bytes()
            self.assertEqual(resumed, uninterrupted)
            keys = [hr_core.JsonlResultWriter.key(json.loads(line)) for line in resumed.splitlines()]
            self.assertEqual(len(keys), len(set(keys)))


if __name__ == "__main__":
    unittest.main()
