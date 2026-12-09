"""Regression checks for the pinned S4 template and Kaggle notebook code."""
import ast
import builtins
import hashlib
import json
import re
import symtable
import unittest
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

from codes import hr_core, run_eval

ROOT = Path(__file__).resolve().parents[1]
MODEL2_TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
KAGGLE_GLOBALS = {"display", "get_ipython", "In", "Out", "_ih", "_oh", "_dh", "_i", "_ii", "_iii"}


def notebook_code(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            source = "\n".join(line for line in source.splitlines()
                                if not line.lstrip().startswith(("!", "%")))
            yield index, source


def undefined_notebook_names(cells):
    """Approximate pyflakes F821 using Python's symbol table across ordered cells."""
    source = "\n\n".join(code for _, code in cells)
    table = symtable.symtable(source, "notebook", "exec")
    root_symbols = {name: table.lookup(name) for name in table.get_identifiers()}
    defined = {name for name, symbol in root_symbols.items()
               if symbol.is_assigned() or symbol.is_imported() or symbol.is_parameter()}
    allowed = set(dir(builtins)) | KAGGLE_GLOBALS | defined
    missing = set()

    def walk(scope):
        for name in scope.get_identifiers():
            symbol = scope.lookup(name)
            if symbol.is_referenced() and symbol.is_global() and name not in allowed:
                missing.add(name)
        for child in scope.get_children():
            walk(child)

    walk(table)
    return sorted(missing)


def command_lists(source, target):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            if not node.elts or not (isinstance(node.elts[0], ast.Attribute)
                                     and isinstance(node.elts[0].value, ast.Name)
                                     and node.elts[0].value.id == "sys"
                                     and node.elts[0].attr == "executable"):
                continue
            values = [item.value if isinstance(item, ast.Constant) else None for item in node.elts]
            if target in values:
                yield values


def argparse_options(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    options = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if node.args and isinstance(node.args[0], ast.Constant):
                value = node.args[0].value
                if isinstance(value, str) and value.startswith("--"):
                    options.add(value)
    return options


class S12SafetyTests(unittest.TestCase):
    def test_7b_template_fixture_hash_and_rendered_examples(self):
        fixture = ROOT / "tests/fixtures/qwen25_7b_chat_template.jinja"
        template_bytes = fixture.read_bytes()
        self.assertEqual(hashlib.sha256(template_bytes).hexdigest(), MODEL2_TEMPLATE_SHA256)
        examples = (ROOT / "prompts/rendered_examples.txt").read_bytes()
        sections = re.split(rb"(?m)^===== ([^=\r\n]+) =====\r?\n", examples)
        named = [(sections[i].decode("utf-8"), sections[i + 1])
                 for i in range(1, len(sections) - 1, 2)]
        self.assertEqual(len(named), 7)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        template = env.from_string(template_bytes.decode("utf-8"))
        for name, expected in named:
            start = expected.index(b"<|im_start|>user\n") + len(b"<|im_start|>user\n")
            end = expected.index(b"<|im_end|>", start)
            user_content = expected[start:end].decode("utf-8")
            rendered = template.render(messages=[{"role": "user", "content": user_content}],
                                       tools=None, add_generation_prompt=True, bos_token="", eos_token="")
            expected_render = expected.rstrip(b"\r\n") + b"\n"
            self.assertEqual(rendered.encode("utf-8"), expected_render, name)

    def test_template_pin_allows_only_default_and_explicit_7b(self):
        self.assertEqual(hr_core.expected_chat_template_sha256(MODEL2_TEMPLATE_SHA256), MODEL2_TEMPLATE_SHA256)
        with self.assertRaisesRegex(ValueError, "Unsupported --expected-template-sha256"):
            hr_core.expected_chat_template_sha256("0" * 64)
        with self.assertRaisesRegex(ValueError, "GGUF chat-template hash mismatch"):
            hr_core.validate_chat_template_hash(MODEL2_TEMPLATE_SHA256)
        with self.assertRaisesRegex(ValueError, "Unsupported --expected-template-sha256"):
            hr_core.validate_chat_template_hash("0" * 64, "0" * 64)

    def test_all_kaggle_notebooks_have_no_undefined_names(self):
        notebooks = sorted((ROOT / "kaggle").glob("*.ipynb"))
        self.assertTrue(notebooks)
        findings = {path.name: undefined_notebook_names(list(notebook_code(path)))
                    for path in notebooks}
        self.assertEqual({name: values for name, values in findings.items() if values}, {})

    def test_notebook_run_commands_match_argparse_and_registered_values(self):
        options = {
            "codes/run_eval.py": {option for action in run_eval.build_parser()._actions
                                  for option in action.option_strings},
            "codes/build_corpora.py": argparse_options(ROOT / "codes/build_corpora.py"),
        }
        valid_conditions = set(run_eval.ALL_CONDITIONS + run_eval.EXPLORATORY_CONDITIONS
                               + run_eval.CONTROL_CONDITIONS + run_eval.GOLD_CORPUS_CONDITIONS
                               + run_eval.VOTING_ROBUSTNESS_CONDITIONS + run_eval.COT_CONDITIONS)
        for path in sorted((ROOT / "kaggle").glob("*.ipynb")):
            cells = list(notebook_code(path))
            complete_source = "\n".join(source for _, source in cells)
            for cell_index, source in cells:
                for target, allowed in options.items():
                    for argv in command_lists(source, target):
                        if target == "codes/run_eval.py":
                            self.assertIn("--model-path", argv, f"{path.name}: run_eval command lacks --model-path")
                        for position, value in enumerate(argv):
                            if isinstance(value, str) and value.startswith("--"):
                                self.assertIn(value, allowed, f"{path.name}:cell-{cell_index}: {value}")
                                if value == "--model-path":
                                    self.assertLess(position + 1, len(argv), f"{path.name}: missing model path")
                            if value == "--dataset" and position + 1 < len(argv):
                                dataset = argv[position + 1]
                                if dataset is not None:
                                    self.assertIn(dataset, (*run_eval.DATASETS, "all", "DATASET"),
                                                  f"{path.name}: invalid dataset {dataset}")
                                else:
                                    self.assertTrue(all(name in complete_source for name in run_eval.DATASETS),
                                                    f"{path.name}: dynamic dataset is not limited to known choices")
                            if value == "--conditions" and position + 1 < len(argv):
                                cond_arg = argv[position + 1]
                                if isinstance(cond_arg, str):
                                    conditions = cond_arg.split(",")
                                else:
                                    conditions = re.findall(r"\bC[0-9][A-Za-z0-9]*\b", source)
                                for condition in conditions:
                                    if condition.startswith("C"):
                                        self.assertIn(condition, valid_conditions,
                                                      f"{path.name}: unregistered condition {condition}")


if __name__ == "__main__":
    unittest.main()
