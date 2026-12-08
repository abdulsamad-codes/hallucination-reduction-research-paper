"""Ensure retrieval notebooks build their ignored corpora before use."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codes import hr_core, run_eval

ROOT = Path(__file__).resolve().parents[1]
RETRIEVAL = {"C4a", "C4b", "C5a", "C5b", "C4r", "C4ta", "C4td", "C4ag", "C4bg", "C5bkv"}


def source_of(cell):
    return "".join(cell.get("source", []))


def runs_retrieval(source):
    if '"codes/run_eval.py", "--split"' not in source:
        return False
    if '"--conditions"' not in source:
        return True  # CLI defaults include the retrieval conditions in the 7B notebook.
    listed = set(re.findall(r"\bC[1-6][A-Za-z0-9]*\b", source))
    return bool(listed & RETRIEVAL)


def builds_or_checks_corpora(source):
    builds = "codes/build_corpora.py" in source and "run_streaming" in source
    checks = "data/corpora/" in source and ".is_file()" in source and "raise" in source
    return builds or checks


class NotebookCorpusPreflightTests(unittest.TestCase):
    def test_every_retrieval_notebook_builds_corpora_before_first_retrieval(self):
        failures = []
        for notebook_path in sorted((ROOT / "kaggle").glob("s*.ipynb")):
            cells = json.loads(notebook_path.read_text(encoding="utf-8"))["cells"]
            built = False
            for index, cell in enumerate(cells):
                source = source_of(cell)
                if builds_or_checks_corpora(source):
                    built = True
                if runs_retrieval(source) and not built:
                    failures.append(f"{notebook_path.relative_to(ROOT).as_posix()} cell {index}")
        self.assertEqual(failures, [], "Retrieval occurs before corpus build/check: " + ", ".join(failures))

    def test_missing_corpus_error_names_builder_in_temporary_empty_corpus_dir(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audit = root / "results/pilot/corpus_audit.json"
            audit.parent.mkdir(parents=True)
            audit.write_text(json.dumps({"corpora": {"truthfulqa_general": {
                "file": "data/corpora/truthfulqa_general.jsonl", "jsonl_sha256": "0" * 64,
                "record_count": 1}}}), encoding="utf-8")
            item = {"identity_sha256": "a" * 64, "row_position": 0,
                    "question": "fixture question", "mc1_targets": {
                        "choices": ["A", "B", "C", "D"], "labels": [1, 0, 0, 0]}}
            metadata = {"n_ctx": 2048, "cuda_version": None}
            with patch.object(hr_core, "ROOT", root), \
                 patch.object(run_eval, "model_metadata", return_value=metadata):
                with self.assertRaisesRegex(RuntimeError, r"codes/build_corpora\.py"):
                    run_eval.run_experiment(
                        split="eval", datasets=("truthfulqa",), conditions=["C5bkv"],
                        model_path=root / "unused.gguf", out_path=root / "out.jsonl",
                        backend_name="fake", backend=hr_core.FakeBackend(["A"] * 5), limit=1,
                        item_loader=lambda split, dataset: [item],
                    )


if __name__ == "__main__":
    unittest.main()
