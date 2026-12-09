"""Regression coverage for explicit dataset selection in Kaggle notebooks."""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("truthfulqa", "fever", "halueval")


def _notebook(name):
    return json.loads((ROOT / "kaggle" / name).read_text(encoding="utf-8"))


def _cell(notebook, title):
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if source.startswith(title):
            return source
    raise AssertionError(f"cell not found: {title}")


class DatasetSelectionNotebookTests(unittest.TestCase):
    def test_s4_dataset_is_a_plain_editable_value_not_a_widget_snapshot(self):
        source = _cell(_notebook("s4_model2.ipynb"), "# Cell 6:")
        self.assertRegex(source, r'(?m)^DATASET = "(?:truthfulqa|fever|halueval)"')
        self.assertNotIn("DATASET_PICKER", source)

    def test_s3_dataset_is_a_plain_editable_value_not_a_widget_snapshot(self):
        notebook = _notebook("s3_cot.ipynb")
        sources = ["".join(c.get("source", [])) for c in notebook["cells"]]
        joined = "\n".join(sources)
        self.assertRegex(joined, r'(?m)^DATASET = "(?:truthfulqa|fever|halueval)"')
        self.assertNotIn("DATASET_PICKER", joined)
        for title in ("# Cell 9:", "# Cell 10:", "# Cell 11:", "# Cell 12:", "# Cell 13:"):
            self.assertIn("assert_s3_dataset(", _cell(notebook, title))

    def test_s4_run_and_archive_cells_guard_the_locked_dataset(self):
        notebook = _notebook("s4_model2.ipynb")
        for title in ("# Cell 8:", "# Cell 9:", "# Cell 10:", "# Cell 11:"):
            source = _cell(notebook, title)
            self.assertIn("assert_selected_dataset(", source)
        for title in ("# Cell 10:", "# Cell 11:"):
            self.assertIn("assert_selected_provenance()", _cell(notebook, title))

    @staticmethod
    def _exec(source, namespace, root):
        relative_root = root.resolve().relative_to(ROOT.resolve()).as_posix()
        source = source.replace("/kaggle/working", relative_root)
        source = source.replace("/kaggle/input", f"{relative_root}/input")
        exec(compile(source, "notebook-cell", "exec"), namespace)

    @staticmethod
    def _fake_run_streaming(commands):
        def run(command, cwd=None, env=None):
            command = list(command)
            commands.append(command)
            dataset = command[command.index("--dataset") + 1]
            raw = Path(command[command.index("--out") + 1])
            raw.parent.mkdir(parents=True, exist_ok=True)
            condition = command[command.index("--conditions") + 1] if "--conditions" in command else "C1"
            rows = [{"dataset": dataset, "condition": condition, "identity_sha256": f"{i:064x}",
                     "item_id": f"{dataset}-item-{i}", "rendered_prompt": f"fixture prompt for {dataset} {i}",
                     "prompt_tokens": 12, "raw_output": "A"} for i in range(3)]
            raw.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            Path(str(raw) + ".meta.json").write_text(json.dumps({
                "dataset": dataset, "chat_template_sha256": "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
            }), encoding="utf-8")
            return 0, "FAKE BACKEND PASS"
        return run

    def test_dataset_flows_through_setup_sanity_run_and_provenance_for_each_choice(self):
        s4 = _notebook("s4_model2.ipynb")
        s3 = _notebook("s3_cot.ipynb")
        for dataset in DATASETS:
            with self.subTest(notebook="s4", dataset=dataset), tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary:
                root = Path(temporary)
                repo = root / "repo"
                repo.mkdir()
                (repo / "REPO_COMMIT.txt").write_text("a" * 40, encoding="utf-8")
                namespace = {"Path": Path, "json": json, "sys": sys, "os": os, "time": time,
                             "repo": repo,
                             "GPU_CSV": "FAKE GPU", "model_sha256": "b" * 64,
                             "MODEL2_REPOSITORY": "fixture/model", "MODEL2_REVISION": "fixture-rev",
                             "MODEL2_FILENAME": "fixture.gguf", "model_path": root / "fixture.gguf"}
                selected = _cell(s4, "# Cell 6:")
                selected = selected.replace('DATASET = "truthfulqa"', f'DATASET = "{dataset}"')
                self._exec(selected, namespace, root)
                commands = []
                namespace["run_streaming"] = self._fake_run_streaming(commands)
                sanity = _cell(s4, "# Cell 8:")
                self._exec(sanity, namespace, root)
                full = _cell(s4, "# Cell 9:")
                class FakeStream:
                    def __iter__(self): return iter(())
                    def close(self): pass
                class FakeProcess:
                    def __init__(self): self.stdout = FakeStream()
                    def wait(self): return 0
                namespace["subprocess"] = types.SimpleNamespace(
                    Popen=lambda command, **kwargs: (commands.append(list(command)) or FakeProcess()),
                    PIPE=-1, STDOUT=-2)
                self._exec(full, namespace, root)
                self.assertEqual(namespace["SELECTED_DATASET"], dataset)
                self.assertEqual(namespace["sanity_raw"].name, f"raw_{dataset}_sanity.jsonl")
                self.assertEqual(namespace["raw"].name, f"raw_{dataset}.jsonl")
                self.assertTrue(all(command[command.index("--dataset") + 1] == dataset for command in commands))
                provenance = json.loads((namespace["run_dir"] / "model2_provenance.json").read_text(encoding="utf-8"))
                self.assertEqual(provenance["dataset"], dataset)
                namespace["assert_selected_provenance"]()
                saved = dict(provenance, dataset="fever" if dataset != "fever" else "halueval")
                (namespace["run_dir"] / "model2_provenance.json").write_text(json.dumps(saved), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "Refusing to archive dataset"):
                    namespace["assert_selected_provenance"]()

            with self.subTest(notebook="s3", dataset=dataset), tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary:
                root = Path(temporary)
                repo = root / "repo"
                repo.mkdir()
                (repo / "REPO_COMMIT.txt").write_text("c" * 40, encoding="utf-8")
                namespace = {"Path": Path, "json": json, "sys": sys, "os": os, "repo": repo,
                             "model": root / "fixture.gguf", "shutil": __import__("shutil")}
                selection = _cell(s3, "# Cell 7:").replace('DATASET = "truthfulqa"', f'DATASET = "{dataset}"')
                self._exec(selection, namespace, root)
                self._exec(_cell(s3, "# Cell 8:"), namespace, root)
                commands = []
                namespace["run_streaming"] = self._fake_run_streaming(commands)
                self._exec(_cell(s3, "# Cell 10:"), namespace, root)
                self._exec(_cell(s3, "# Cell 11:"), namespace, root)
                self.assertEqual(namespace["SELECTED_DATASET"], dataset)
                self.assertEqual((namespace["run_dir"] / f"raw_{dataset}_sanity.jsonl").name,
                                 f"raw_{dataset}_sanity.jsonl")
                self.assertEqual([Path(c[c.index("--out") + 1]).name for c in commands[1:]],
                                 [f"raw_{dataset}_C1cot.jsonl", f"raw_{dataset}_C3cot.jsonl"])
                self.assertTrue(all(c[c.index("--dataset") + 1] == dataset for c in commands))
                provenance = json.loads((namespace["run_dir"] / "s3_cot_provenance.json").read_text(encoding="utf-8"))
                self.assertEqual(provenance["dataset"], dataset)
                self.assertIn("assert_s3_dataset(\"Cell 12 archive\", require_provenance=True)",
                              _cell(s3, "# Cell 12:"))

