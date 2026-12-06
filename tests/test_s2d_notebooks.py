"""Static validation of the generated Amendment 11 Kaggle notebooks."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("s1_gold_pools.ipynb", "s2_voting.ipynb", "s3_cot.ipynb")
import sys
sys.path.insert(0, str(ROOT))
from codes.kaggle_dryrun import check_notebook


class Amendment11NotebookTests(unittest.TestCase):
    def test_preflight_and_s1_output_directory_regressions(self):
        generator = (ROOT / "codes/make_s2d_notebooks.py").read_text(encoding="utf-8")
        self.assertIn('bundle_ok = (repo / "REPO_COMMIT.txt").exists()', generator)
        self.assertNotIn('bundle_ok = len(bundles) == 1', generator)
        s1 = json.loads((ROOT / "kaggle/s1_gold_pools.ipynb").read_text(encoding="utf-8"))
        common = ["".join(cell["source"]) for cell in s1["cells"]
                  if cell["cell_type"] == "code"
                  and "# Cell 8: Confirm commit, model hash and output context." in "".join(cell["source"])]
        self.assertTrue(common)
        self.assertIn('OUTPUT_DIR = "/kaggle/working/s1_gold_pools"', common[0].splitlines()[1])

    def test_all_notebooks_are_valid_json_nbformat_and_compilable(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                path = ROOT / "kaggle" / name
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                self.assertIn("cells", notebook)
                try:
                    import nbformat
                except ImportError:
                    nbformat = None
                if nbformat is not None:
                    nbformat.validate(nbformat.from_dict(notebook))
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] != "code":
                        continue
                    source = "".join(cell["source"])
                    source = "\n".join(line for line in source.splitlines()
                                         if not line.lstrip().startswith(("!", "%")))
                    compile(source, f"{name}:cell-{index}", "exec")
                all_code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
                self.assertIn("SANITY RAW OUTPUT", all_code)
                self.assertIn("626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d", all_code)
                report = check_notebook(path)
                self.assertTrue(report["llama_cpp_pinned"])
                self.assertEqual(report["missing_paths"], [])


if __name__ == "__main__":
    unittest.main()
