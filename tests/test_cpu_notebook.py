"""Static checks for kaggle/cpu_latency_notebook.ipynb (no network, no model)."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    notebook = json.loads((ROOT / "kaggle" / "cpu_latency_notebook.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    return notebook, sources


def only(indices, label):
    assert len(indices) == 1, f"{label}: expected exactly one cell, found {indices}"
    return indices[0]


class CpuNotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook, self.cells = load()

    def test_valid_and_numbered(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(self.notebook["cells"][0]["cell_type"], "markdown")
        numbers = []
        for source in self.cells:
            compile(source, "<cell>", "exec")
            match = re.match(r"# Cell (\d+):", source)
            self.assertIsNotNone(match, source[:60])
            numbers.append(int(match.group(1)))
        self.assertEqual(numbers, list(range(1, len(self.cells) + 1)))
        self.assertEqual(len(self.cells), 13)

    def test_cpu_only_and_no_source_build(self):
        first = self.cells[0]
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = ""', first)
        self.assertIn("CPU latency only", first)
        for source in self.cells:
            self.assertNotIn("--force-reinstall", source)
            self.assertNotIn("CMAKE_ARGS", source)
            self.assertNotIn("n_gpu_layers=-1", source)
            self.assertNotIn('"--n-gpu-layers", "-1"', source)
        install = self.cells[only([i for i, s in enumerate(self.cells) if "LLAMA_CPP_VERSION =" in s], "install")]
        for text in ('LLAMA_CPP_VERSION = "0.3.38"', "whl/cpu", "--only-binary=:all:", "--no-deps"):
            self.assertIn(text, install)
        self.assertNotIn('"0.3.37"', install)

    def test_dataset_cells(self):
        previous = only([i for i, s in enumerate(self.cells) if "hf_hub_download" in s], "download")
        for name in ("truthfulqa", "fever", "halueval"):
            index = only([i for i, s in enumerate(self.cells) if f'"--dataset", "{name}"' in s], name)
            source = self.cells[index]
            self.assertGreater(index, previous)
            self.assertIn('"--split", "eval"', source)
            self.assertIn('"--conditions", "C1,C3,C4a,C4b,C5a,C5b"', source)
            self.assertIn('"--limit", "20"', source)
            self.assertIn('"--n-gpu-layers", "0"', source)
            self.assertIn('"--n-threads", str(N_THREADS)', source)
            self.assertIn("env=os.environ.copy()", source)
            self.assertIn(f"/kaggle/working/cpu_run/raw_{name}.jsonl", source)
            previous = index
        report = only([i for i, s in enumerate(self.cells) if 'sys.executable, "codes/analyze_results.py"' in s], "report")
        archive = only([i for i, s in enumerate(self.cells) if "make_archive" in s], "zip")
        self.assertTrue(previous < report < archive)

    def test_environment_and_load_time_cells(self):
        env = only([i for i, s in enumerate(self.cells) if "env_facts" in s], "env")
        load = only([i for i, s in enumerate(self.cells) if "model_load_seconds" in s], "load time")
        first_run = only([i for i, s in enumerate(self.cells) if '"--dataset", "truthfulqa"' in s], "first run")
        self.assertTrue(env < load < first_run)
        self.assertIn("lscpu_head", self.cells[env])
        self.assertIn("n_threads", self.cells[env])


if __name__ == "__main__":
    unittest.main()
