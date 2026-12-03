"""Synthetic archive and analysis test for the C4e result preparation tool."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from codes import analyze_control, prepare_control_results


def raw_rows(dataset, condition, labels):
    golds = {"truthfulqa": ("A", "B"), "fever": ("SUPPORTS", "REFUTES"),
             "halueval": ("A", "B")}[dataset]
    rows = []
    for index, answer in enumerate(labels):
        rows.append({"dataset": dataset, "condition": condition,
                     "identity_sha256": f"{dataset}-item-{index}", "sample_index": 0,
                     "raw_output": answer, "parsed_label": answer,
                     "gold": golds[index], "correct": answer == golds[index]})
    return rows


class PrepareControlResultsTests(unittest.TestCase):
    def test_synthetic_archive_manifest_and_three_comparison_family(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full, exploratory, out = root / "full", root / "exploratory", root / "control"
            full.mkdir()
            exploratory.mkdir()
            files = {}
            for dataset in analyze_control.DATASETS:
                c4e = raw_rows(dataset, "C4e", ["A" if dataset != "fever" else "SUPPORTS",
                                                "A" if dataset != "fever" else "SUPPORTS"])
                c1 = raw_rows(dataset, "C1", ["B" if dataset != "fever" else "REFUTES",
                                              "B" if dataset != "fever" else "REFUTES"])
                c4a = raw_rows(dataset, "C4a", ["A" if dataset != "fever" else "SUPPORTS",
                                                "B" if dataset != "fever" else "REFUTES"])
                c4r = raw_rows(dataset, "C4r", ["A" if dataset != "fever" else "SUPPORTS",
                                                "A" if dataset != "fever" else "SUPPORTS"])
                (full / f"raw_{dataset}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in c1 + c4a), encoding="utf-8")
                (exploratory / f"raw_{dataset}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in c4r), encoding="utf-8")
                files[f"raw_{dataset}.jsonl"] = "".join(json.dumps(row) + "\n" for row in c4e).encode()
                files[f"raw_{dataset}.jsonl.meta.json"] = b'{"new_calls":2}\n'
            files["env.json"] = b'{"fixture":true}\n'
            archive_path = root / "download.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for name, data in files.items():
                    archive.writestr("control_run/" + name, data)

            result = prepare_control_results.prepare_archive(archive_path, out, full, exploratory, expected_rows=2)
            self.assertEqual(sum(entry.get("rows", 0) for name, entry in result["manifest"]["files"].items()
                                 if name.endswith(".jsonl")), 6)
            manifest = json.loads((out / "RAW_MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["files"]["raw_truthfulqa.jsonl"]["rows"], 2)
            self.assertEqual(len(result["accuracy_rows"]), 3)
            self.assertTrue(all(row["items"] == 2 for row in result["accuracy_rows"]))
            self.assertEqual(len(result["comparison_rows"]), 9)
            self.assertTrue(all(row["holm_family_size"] == 3 for row in result["comparison_rows"]))


if __name__ == "__main__":
    unittest.main()
