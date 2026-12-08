"""Regression checks for the atomic Kaggle bundle validation path."""
import tempfile
import unittest
from pathlib import Path

from codes import make_bundle

ROOT = Path(__file__).resolve().parents[1]


class MakeBundleTests(unittest.TestCase):
    def test_current_core_source_has_all_bundle_markers(self):
        source = (ROOT / "codes/hr_core.py").read_text(encoding="utf-8")
        self.assertEqual(make_bundle.missing_core_markers(source), [])
        make_bundle.validate_core_source(source)

    def test_missing_marker_fails_without_leaving_zip_in_temp_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            core_path = root / "codes/hr_core.py"
            core_path.parent.mkdir(parents=True)
            current_source = (ROOT / "codes/hr_core.py").read_text(encoding="utf-8")
            core_path.write_text(current_source.replace("longest_prefix", "longest_prefx"), encoding="utf-8")
            output = root / "dist/hr_repo.zip"
            output.parent.mkdir(parents=True)
            output.write_bytes(b"stale archive must be removed")

            with self.assertRaisesRegex(RuntimeError, "missing marker\\(s\\): prefix-reuse code path"):
                make_bundle.make_bundle(
                    root=root,
                    output=output,
                    commit="fixture-commit",
                    paths=[Path("codes/hr_core.py")],
                )

            self.assertFalse(output.exists())
            self.assertFalse(output.with_name(output.name + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
