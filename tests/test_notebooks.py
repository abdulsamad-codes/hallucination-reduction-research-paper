"""Static and behavior checks for the generated Kaggle notebooks (no network, no GPU)."""
import ast
import ctypes
import glob
import json
import os
import re
import site
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER_NAMES = {"run_streaming", "run_checked", "cuda12_lib_dirs", "prepare_cuda12_environment"}


def load(name):
    notebook = json.loads((ROOT / "kaggle" / name).read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    return notebook, sources


def only(indices, label):
    assert len(indices) == 1, f"{label}: expected exactly one cell, found {indices}"
    return indices[0]


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.pilot_nb, self.pilot = load("pilot_notebook.ipynb")
        self.full_nb, self.full = load("full_notebook.ipynb")

    def test_valid_and_numbered(self):
        for notebook, sources in ((self.pilot_nb, self.pilot), (self.full_nb, self.full)):
            self.assertEqual(notebook["nbformat"], 4)
            self.assertEqual(notebook["cells"][0]["cell_type"], "markdown")
            numbers = []
            for source in sources:
                compile(source, "<cell>", "exec")
                match = re.match(r"# Cell (\d+):", source)
                self.assertIsNotNone(match, source[:60])
                numbers.append(int(match.group(1)))
            self.assertEqual(numbers, list(range(1, len(sources) + 1)))
        self.assertEqual(len(self.pilot), 12)
        self.assertEqual(len(self.full), 13)

    def test_helper_cell_contents(self):
        for sources in (self.pilot, self.full):
            first = sources[0]
            self.assertIn('"llama_cpp" in sys.modules', first)
            self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = "0"', first)
            tree = ast.parse(first)
            defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
            self.assertTrue(HELPER_NAMES <= defined)

    def test_no_source_build_and_pins(self):
        for sources in (self.pilot, self.full):
            for source in sources:
                self.assertNotIn("--force-reinstall", source)
                self.assertNotIn("CMAKE_ARGS", source)
            install = sources[only([i for i, s in enumerate(sources) if "LLAMA_CPP_VERSION =" in s], "install")]
            for text in ('LLAMA_CPP_VERSION = "0.3.37"', "nvidia-cuda-runtime-cu12==12.4.127",
                         "nvidia-cublas-cu12==12.4.5.8", "--only-binary=:all:", "--no-deps"):
                self.assertIn(text, install)

    def test_llama_import_locations(self):
        for sources in (self.pilot, self.full):
            hits = [i for i, s in enumerate(sources) if "import llama_cpp" in s]
            install_index = only([i for i, s in enumerate(sources) if "LLAMA_CPP_VERSION =" in s], "install")
            for index in hits:
                source = sources[index]
                self.assertTrue(index == install_index or "run_experiment" in source, source[:60])
        pilot_hits = [i for i, s in enumerate(self.pilot) if "run_experiment" in s]
        source = self.pilot[only(pilot_hits, "forward/reverse")]
        self.assertLess(source.index("prepare_cuda12_environment()"), source.index("import llama_cpp"))

    def test_run_eval_cells_forward_environment(self):
        for sources in (self.pilot, self.full):
            for source in sources:
                if 'sys.executable, "codes/run_eval.py"' in source:
                    self.assertIn("env=os.environ.copy()", source)

    def test_pilot_structure(self):
        s = self.pilot
        env = only([i for i, x in enumerate(s) if "FRESH_START" in x], "env")
        run = only([i for i, x in enumerate(s) if '"--split", "pilot", "--dataset", "all"' in x
                    and "new calls: 0" not in x and "--conditions" not in x], "pilot run")
        fwd = only([i for i, x in enumerate(s) if "run_experiment" in x], "forward/reverse")
        fresh = only([i for i, x in enumerate(s) if '"--conditions", "C1", "--limit", "20"' in x], "fresh")
        resume = only([i for i, x in enumerate(s) if "new calls: 0" in x], "resume")
        report = only([i for i, x in enumerate(s) if 'sys.executable, "codes/pilot_report.py"' in x], "report")
        self.assertTrue(env < run < fwd < fresh < resume < report)
        self.assertIn("resume_log.txt", s[resume])

    def test_full_structure(self):
        s = self.full
        guard = only([i for i, x in enumerate(s) if "CONFIRM_PILOT_PASSED = False" in x], "guard")
        download = only([i for i, x in enumerate(s) if "hf_hub_download" in x], "download")
        self.assertLess(guard, download)
        previous = download
        for name in ("truthfulqa", "fever", "halueval"):
            index = only([i for i, x in enumerate(s) if f'"--dataset", "{name}"' in x], name)
            self.assertGreater(index, previous)
            self.assertIn(f"/kaggle/working/full_run/raw_{name}.jsonl", s[index])
            self.assertIn('"--split", "eval"', s[index])
            previous = index
        report = only([i for i, x in enumerate(s) if 'sys.executable, "codes/pilot_report.py"' in x], "report")
        archive = only([i for i, x in enumerate(s) if "make_archive" in x], "zip")
        self.assertTrue(previous < report < archive)


class HelperBehaviorTests(unittest.TestCase):
    def setUp(self):
        _, sources = load("pilot_notebook.ipynb")
        tree = ast.parse(sources[0])
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPER_NAMES]
        module = ast.Module(body=functions, type_ignores=[])
        self.ns = {"os": __import__("os"), "sys": sys, "subprocess": subprocess, "glob": glob,
                   "site": site, "ctypes": ctypes, "Path": Path}
        exec(compile(module, "<cell1>", "exec"), self.ns)

    def test_run_streaming_success_and_failure(self):
        code, text = self.ns["run_streaming"]([sys.executable, "-c", "print('new calls: 0')"])
        self.assertEqual(code, 0)
        self.assertIn("new calls: 0", text)
        code, _ = self.ns["run_streaming"]([sys.executable, "-c", "import sys; sys.exit(3)"])
        self.assertEqual(code, 3)

    def test_run_checked_raises(self):
        with self.assertRaises(RuntimeError):
            self.ns["run_checked"]([sys.executable, "-c", "import sys; sys.exit(2)"])

    def test_cuda12_lib_dirs_finds_pip_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "site-packages"
            runtime = root / "nvidia" / "cuda_runtime" / "lib"
            blas = root / "nvidia" / "cublas" / "lib"
            runtime.mkdir(parents=True)
            blas.mkdir(parents=True)
            sys.path.append(str(root))
            try:
                found = self.ns["cuda12_lib_dirs"]()
            finally:
                sys.path.remove(str(root))
            # The notebook runs on Linux (forward slashes); compare normalized paths so this test also passes on Windows.
            normalize = lambda value: os.path.normcase(os.path.normpath(str(value)))
            found_set = {normalize(item) for item in found}
            self.assertIn(normalize(runtime), found_set)
            self.assertIn(normalize(blas), found_set)

    def test_prepare_raises_without_libraries(self):
        self.ns["cuda12_lib_dirs"] = lambda: []
        with self.assertRaises(RuntimeError):
            self.ns["prepare_cuda12_environment"]()


if __name__ == "__main__":
    unittest.main()
