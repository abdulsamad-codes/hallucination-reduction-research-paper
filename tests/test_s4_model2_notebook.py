"""Static and fake-run coverage for the isolated Qwen2.5-7B notebook."""
import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codes import hr_core, run_eval

ROOT = Path(__file__).resolve().parents[1]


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
                 patch.object(run_eval, "command_capture", return_value={"returncode": 1, "stdout": "", "stderr": "fixture"}), \
                 patch.object(run_eval, "package_version", return_value="fixture"):
                run_eval.run_experiment(
                    split="eval", datasets=("truthfulqa",), conditions=["C1"],
                    model_path=model, out_path=output, backend_name="fake",
                    expected_model_sha256=digest,
                    item_loader=lambda split, dataset: items,
                )
            hr_core._compiled_chat_template.cache_clear()
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            metadata = json.loads(Path(str(output) + ".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(metadata["model_sha256"], digest)
            self.assertEqual(metadata["expected_model_sha256"], digest)


if __name__ == "__main__":
    unittest.main()
