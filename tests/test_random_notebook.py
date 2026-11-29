"""Static checks for kaggle/random_control_notebook.ipynb (no network, no model)."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def only(indices, label):
    assert len(indices) == 1, f"{label}: expected exactly one cell, found {indices}"
    return indices[0]


class RandomNotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads((ROOT / "kaggle" / "random_control_notebook.ipynb").read_text(encoding="utf-8"))
        self.cells = ["".join(c["source"]) for c in self.notebook["cells"] if c["cell_type"] == "code"]

    def test_valid_and_numbered(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        numbers = []
        for source in self.cells:
            compile(source, "<cell>", "exec")
            numbers.append(int(re.match(r"# Cell (\d+):", source).group(1)))
        self.assertEqual(numbers, list(range(1, len(self.cells) + 1)))
        self.assertEqual(len(self.cells), 11)

    def test_gpu_setup_and_pins(self):
        self.assertIn('"llama_cpp" in sys.modules', self.cells[0])
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = "0"', self.cells[0])
        install = self.cells[only([i for i, s in enumerate(self.cells) if "LLAMA_CPP_VERSION =" in s], "install")]
        for text in ('LLAMA_CPP_VERSION = "0.3.37"', "nvidia-cuda-runtime-cu12==12.4.127", "nvidia-cublas-cu12==12.4.5.8", "--only-binary=:all:"):
            self.assertIn(text, install)
        for source in self.cells:
            self.assertNotIn("--force-reinstall", source)
            self.assertNotIn("CMAKE_ARGS", source)

    def test_only_the_exploratory_conditions_run(self):
        previous = only([i for i, s in enumerate(self.cells) if "hf_hub_download" in s], "download")
        for name in ("truthfulqa", "fever", "halueval"):
            index = only([i for i, s in enumerate(self.cells) if f'"--dataset", "{name}"' in s], name)
            source = self.cells[index]
            self.assertGreater(index, previous)
            self.assertIn('"--split", "eval"', source)
            self.assertIn('"--conditions", "C4r,C4ta,C4td"', source)
            self.assertNotIn('"--limit"', source)
            self.assertIn("env=os.environ.copy()", source)
            self.assertIn(f"/kaggle/working/random_run/raw_{name}.jsonl", source)
            previous = index
        archive = only([i for i, s in enumerate(self.cells) if "make_archive" in s], "zip")
        self.assertGreater(archive, previous)
        for source in self.cells:
            self.assertNotIn("/kaggle/working/full_run", source)


if __name__ == "__main__":
    unittest.main()
