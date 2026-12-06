"""Offline static dry-run checks for Amendment 11 notebook cells.

This never runs notebook cells, subprocesses, downloads, CUDA, or model inference.
It validates notebook structure, Python compilation, repository paths and explicit
condition names against the packaged source tree.
"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("s1_gold_pools.ipynb", "s2_voting.ipynb", "s3_cot.ipynb")
CONDITION_RE = re.compile(r'"--conditions",\s*"([A-Za-z0-9_,]+)"')
CONDITION_NAME_RE = re.compile(r'"(C[1-6][A-Za-z0-9]*)"')


def check_notebook(path: Path) -> dict:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    joined = "\n".join(code_cells)
    for number, source in enumerate(code_cells, 1):
        source = "\n".join(line for line in source.splitlines()
                             if not line.lstrip().startswith(("!", "%")))
        compile(source, f"{path.name}:cell-{number}", "exec")
    if "hr_repo.zip found" not in joined or "llama_cpp CUDA support" not in joined:
        raise AssertionError(f"{path.name}: required preflight checks are missing")
    conditions = sorted({condition for match in CONDITION_RE.findall(joined)
                         for condition in match.split(",")} | set(CONDITION_NAME_RE.findall(joined)))
    if conditions:
        source = (ROOT / "codes/run_eval.py").read_text(encoding="utf-8")
        registered = set(re.findall(r'"(C[A-Za-z0-9]+)"', source))
        registered.update(re.findall(r'"(C[A-Za-z0-9]+)"', (ROOT / "codes/hr_core.py").read_text(encoding="utf-8")))
        missing = sorted(set(conditions) - registered)
        if missing:
            raise AssertionError(f"{path.name}: unregistered conditions {missing}")
    path_refs = sorted(set(re.findall(r'"((?:codes|prompts|data|docs|results)/[^" ]+)"', joined)))
    missing_paths = [ref for ref in path_refs if not (ROOT / ref).exists()]
    if missing_paths:
        raise AssertionError(f"{path.name}: referenced repository paths not found: {missing_paths}")
    imports = sorted({node.names[0].name.split(".")[0] for source in code_cells
                      for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Import)})
    requirements = (ROOT / "requirements-kaggle.txt").read_text(encoding="utf-8").lower()
    return {"notebook": path.name, "cells": len(code_cells), "conditions": conditions,
            "imports": imports, "missing_paths": missing_paths,
            "llama_cpp_pinned": 'LLAMA_CPP_VERSION = "0.3.37"' in joined and "whl/cu124" in joined,
            "pinned_requirements_present": "requirements-kaggle.txt" in joined}


def main():
    results = [check_notebook(ROOT / "kaggle" / name) for name in NOTEBOOKS]
    for result in results:
        print(json.dumps(result, sort_keys=True))
    print("OFFLINE NOTEBOOK STATIC DRY-RUN: PASS")
    print("NOTE: no notebook code was executed; cloud behavior is not simulated.")


if __name__ == "__main__":
    main()
