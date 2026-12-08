"""Check that static package validation distinguishes built artifacts from prerequisites."""
import tempfile
import unittest
from pathlib import Path

from codes import kaggle_dryrun


class KaggleDryrunRuntimePathTests(unittest.TestCase):
    def test_missing_runtime_paths_are_allowed_but_required_files_still_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertFalse((root / "data/corpora").exists())
            self.assertFalse((root / "results/full").exists())
            missing = kaggle_dryrun.missing_repository_paths(
                ["data/corpora", "data/corpora/truthfulqa_general.jsonl",
                 "results/full", "results/full/raw_truthfulqa.jsonl",
                 "data/eval_indices.json", "results/pilot/corpus_audit.json",
                 "codes/run_eval.py"],
                root,
            )
            self.assertEqual(missing, ["data/eval_indices.json",
                                       "results/pilot/corpus_audit.json",
                                       "codes/run_eval.py"])


if __name__ == "__main__":
    unittest.main()
