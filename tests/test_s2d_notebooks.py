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

    def test_s2_conditions_have_a_fail_loudly_completeness_guard(self):
        s2 = json.loads((ROOT / "kaggle/s2_voting.ipynb").read_text(encoding="utf-8"))
        cells = ["".join(cell["source"]) for cell in s2["cells"] if cell["cell_type"] == "code"]
        required = ("C3r1", "C3r2", "C3t1", "C3kv", "C5bkv")
        run_cells = [source for source in cells if "--conditions" in source]
        self.assertEqual(len(run_cells), 4)  # sanity plus one full run per dataset
        guards = [source for source in cells if "S2 incomplete" in source]
        self.assertEqual(len(guards), 1)
        for name in required:
            self.assertIn(name, guards[0])
        self.assertIn("count == 2500", guards[0])
        self.assertIn("'PASS' if passed else 'FAIL'", guards[0])
        self.assertIn("S2 VALIDATION: PASS", guards[0])
        self.assertIn('rglob("s2_voting.zip")', "\n".join(cells))
        self.assertIn('raw_truthfulqa_sanity_{condition}.jsonl', run_cells[0])
        self.assertIn('"--limit", "3"', run_cells[0])
        self.assertIn('"--conditions", "C3kv,C5bkv"', run_cells[1])
        self.assertIn("KV SANITY: PASS", run_cells[0])
        self.assertIn('"reused_prefix_tokens"', run_cells[0])
        self.assertIn('row["cached_tokens"] < 2048', run_cells[0])
        self.assertIn('condition == "C5bkv"', run_cells[0])
        for source in run_cells[1:]:
            self.assertIn('"--conditions", "C3kv,C5bkv"', source)
        for name in ("C3r1", "C3r2", "C3t1"):
            self.assertNotIn(f'"--conditions", "{name}', "\n".join(run_cells))

    def test_s3_dataset_value_is_explicit_locked_and_resume_safe(self):
        s3 = json.loads((ROOT / "kaggle/s3_cot.ipynb").read_text(encoding="utf-8"))
        sources = ["".join(cell["source"]) for cell in s3["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(any('DATASET = "truthfulqa"' in source for source in sources))
        self.assertFalse(any("DATASET_PICKER" in source or "widgets.Dropdown" in source for source in sources))
        self.assertTrue(any("SELECTED_DATASET = DATASET" in source for source in sources))
        self.assertTrue(any("DATASET SELECTED:" in source for source in sources))
        self.assertTrue(any("IGNORING PRIOR OUTPUT FOR OTHER DATASET" in source for source in sources))
        self.assertTrue(any("s3_cot_provenance.json" in source for source in sources))
        self.assertTrue(any('rglob("s3_cot_*.zip")' in source for source in sources))

    def test_s1_determinism_discovery_and_summary_distinguish_skips(self):
        s1 = json.loads((ROOT / "kaggle/s1_gold_pools.ipynb").read_text(encoding="utf-8"))
        cells = ["".join(cell["source"]) for cell in s1["cells"] if cell["cell_type"] == "code"]
        determinism = [source for source in cells if "DETERMINISM STATUS:" in source]
        self.assertEqual(len(determinism), 1)
        self.assertIn('os.environ.get("EXPLORATORY_RAW_DIR")', determinism[0])
        self.assertIn('input_root.glob("**/raw_truthfulqa.jsonl")', determinism[0])
        self.assertIn('DETERMINISM_STATUS = "ran"', determinism[0])
        self.assertIn('DETERMINISM_STATUS = f"skipped:', determinism[0])
        self.assertTrue(any('DETERMINISM STATUS", DETERMINISM_STATUS' in source for source in cells))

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
