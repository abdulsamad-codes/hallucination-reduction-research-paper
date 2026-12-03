"""Static validation of the Amendment 10 Kaggle notebook."""

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ControlNotebookTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "kaggle" / "control_notebook.ipynb"
        self.notebook = json.loads(path.read_text(encoding="utf-8"))
        self.cells = ["".join(cell["source"]) for cell in self.notebook["cells"]
                      if cell["cell_type"] == "code"]

    def test_valid_and_sequential_cells(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        numbers = []
        for source in self.cells:
            compile(source, "<control cell>", "exec")
            match = re.match(r"# Cell (\d+):", source)
            self.assertIsNotNone(match)
            numbers.append(int(match.group(1)))
        self.assertEqual(numbers, list(range(1, len(self.cells) + 1)))
        self.assertEqual(len(self.cells), 11)

    def test_gpu_wheel_model_hash_and_single_gpu(self):
        helper = self.cells[0]
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = "0"', helper)
        self.assertIn("No NVIDIA GPU found", helper)
        install = next(source for source in self.cells if 'LLAMA_CPP_VERSION = "0.3.37"' in source)
        self.assertIn("nvidia-cuda-runtime-cu12==12.4.127", install)
        self.assertIn("nvidia-cublas-cu12==12.4.5.8", install)
        self.assertIn("--only-binary=:all:", install)
        model = next(source for source in self.cells if "hf_hub_download" in source)
        self.assertIn("model_file_sha256", model)
        self.assertIn("actual.lower() == decision", model)

    def test_three_c4e_processes_no_retrieval_and_archived_outputs(self):
        seen = []
        for dataset in ("truthfulqa", "fever", "halueval"):
            matches = [source for source in self.cells if f'"--dataset", "{dataset}"' in source]
            self.assertEqual(len(matches), 1)
            source = matches[0]
            self.assertIn('"--split", "eval"', source)
            self.assertIn('"--conditions", "C4e"', source)
            self.assertIn(f"raw_{dataset}.jsonl", source)
            self.assertNotIn('"--limit"', source)
            self.assertIn("run_streaming(command", source)
            seen.append(source)
        self.assertEqual(len(seen), 3)
        self.assertFalse(any('"--conditions", "C4r' in source for source in self.cells))
        self.assertFalse(any('"codes/build_corpora.py", "--audit-out"' in source for source in self.cells))
        manifest = next(source for source in self.cells if "RAW_MANIFEST.json" in source)
        self.assertIn('"rows"', manifest)
        self.assertIn(".meta", manifest)
        archive = next(source for source in self.cells if "make_archive" in source)
        self.assertIn("control_run.zip", archive)


if __name__ == "__main__":
    unittest.main()
