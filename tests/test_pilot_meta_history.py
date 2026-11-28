"""Keep prior metadata files when a pilot output is resumed."""
import contextlib
import json
import unittest
from pathlib import Path

from codes import run_eval
from tests.test_run_eval import RunEvalTests


class PilotMetadataHistoryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = RunEvalTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.fixture.enter_patches(self.fixture.patched_runtime())
        self.out = self.fixture.root / "history.jsonl"
        self.common = dict(split="pilot", datasets=run_eval.DATASETS,
                           conditions=["C1", "C2", "C3", "C4a", "C4b", "C5a", "C5b"],
                           model_path=self.fixture.model, backend_name="fake", limit=2,
                           backend=None,
                           item_loader=lambda split, dataset: list(self.fixture.rows[dataset]))

    def tearDown(self):
        self.fixture.doCleanups()

    def invoke(self):
        with contextlib.redirect_stdout(open(Path(self.fixture.root / "run.log"), "a", encoding="utf-8")):
            return run_eval.run_experiment(out_path=self.out, reverse=False, **self.common)

    def test_resumed_runs_preserve_metadata_history(self):
        first_calls = self.invoke()
        current = Path(str(self.out) + ".meta.json")
        archived1 = Path(str(self.out) + ".meta.1.json")
        archived2 = Path(str(self.out) + ".meta.2.json")
        self.assertGreater(first_calls, 0)
        self.assertTrue(current.exists())
        self.assertFalse(archived1.exists())
        first_rows = self.out.read_text(encoding="utf-8").splitlines()
        first_metadata = json.loads(current.read_text(encoding="utf-8"))
        self.assertGreater(first_metadata["new_calls"], 0)

        second_calls = self.invoke()
        self.assertEqual(second_calls, 0)
        self.assertEqual(len(self.out.read_text(encoding="utf-8").splitlines()), len(first_rows))
        self.assertEqual(json.loads(current.read_text(encoding="utf-8"))["new_calls"], 0)
        self.assertTrue(archived1.exists())
        self.assertGreater(json.loads(archived1.read_text(encoding="utf-8"))["new_calls"], 0)

        self.assertEqual(self.invoke(), 0)
        self.assertTrue(archived2.exists())


if __name__ == "__main__":
    unittest.main()
