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

# These are deliberately absent from a fresh code package and are built by notebook cells.
# Keep tracked prerequisites such as results/pilot/corpus_audit.json outside this allowlist.
RUNTIME_BUILT_PATHS = frozenset({
    "data/corpora",
    "results/full",
    "results/exploratory",
    "results/cpu",
    "results/control",
    "results/verification",
})
RUNTIME_BUILT_PREFIXES = tuple(path + "/" for path in RUNTIME_BUILT_PATHS)


def is_runtime_built_path(reference: str) -> bool:
    normalized = reference.replace("\\", "/").rstrip("/")
    return (normalized in RUNTIME_BUILT_PATHS
            or any(normalized.startswith(prefix) for prefix in RUNTIME_BUILT_PREFIXES))


def missing_repository_paths(path_refs: list[str], repo_root: Path = ROOT) -> list[str]:
    """Return missing required package files, excluding explicit runtime-built paths."""
    return [reference for reference in path_refs
            if not is_runtime_built_path(reference) and not (repo_root / reference).exists()]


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
    missing_paths = missing_repository_paths(path_refs)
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
