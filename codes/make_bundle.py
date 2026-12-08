"""Create a deterministic Kaggle input bundle from files known to Git."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "hr_repo.zip"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def tracked_paths(root: Path = ROOT) -> list[Path]:
    """Return tracked regular files, excluding Git internals and generated corpora."""
    result = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    names = [part.decode("utf-8") for part in result.stdout.split(b"\0") if part]
    paths = []
    for name in names:
        path = Path(name)
        normalized = path.as_posix()
        if normalized == ".git" or normalized.startswith(".git/"):
            continue
        if normalized == "data/corpora" or normalized.startswith("data/corpora/"):
            continue
        absolute = root / path
        if absolute.is_file():
            paths.append(path)
    return sorted(paths, key=lambda item: item.as_posix())


def missing_core_markers(source: str) -> list[str]:
    """Return missing or forbidden S8 behavior markers in hr_core.py source."""
    requirements = (
        ("prefix-reuse code path", "_cached_token_ids" in source and "longest_prefix" in source),
        ("reused_prefix_tokens field", "reused_prefix_tokens" in source),
        ("context-budget guard", "KV context budget exceeded before generation" in source
         and "required = reused_prefix_tokens + new_prompt_tokens + max_tokens" in source),
    )
    missing = [name for name, present in requirements if not present]
    if re.search(r"\breset\s*=\s*False\b", source):
        missing.append("no reset=False lower-level generator call")
    return missing


def validate_core_source(source: str) -> None:
    missing = missing_core_markers(source)
    if missing:
        raise RuntimeError("Bundle validation failed; missing marker(s): " + ", ".join(missing))


def make_bundle(
    root: Path = ROOT,
    output: Path | None = None,
    *,
    commit: str | None = None,
    paths: list[Path] | None = None,
) -> tuple[Path, str]:
    """Validate sources, write a temporary ZIP, validate it, then atomically publish it."""
    root = Path(root)
    output = Path(output) if output is not None else root / "dist" / "hr_repo.zip"
    output.unlink(missing_ok=True)  # An old, unverified archive must never survive a failed check.
    temporary = output.with_name(output.name + ".tmp")
    temporary.unlink(missing_ok=True)

    source_path = root / "codes" / "hr_core.py"
    if not source_path.is_file():
        raise RuntimeError("Bundle validation failed; missing file: codes/hr_core.py")
    validate_core_source(source_path.read_text(encoding="utf-8"))

    relative_paths = paths if paths is not None else tracked_paths(root)
    if Path("codes/hr_core.py") not in relative_paths:
        raise RuntimeError("Bundle validation failed; missing file from bundle: codes/hr_core.py")
    if commit is None:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for relative in sorted(relative_paths, key=lambda item: item.as_posix()):
                info = zipfile.ZipInfo(relative.as_posix(), FIXED_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, (root / relative).read_bytes())
            info = zipfile.ZipInfo("REPO_COMMIT.txt", FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (commit + "\n").encode("ascii"))

        with zipfile.ZipFile(temporary) as archive:
            commit_entries = [name for name in archive.namelist()
                              if Path(name).name == "REPO_COMMIT.txt"]
            if commit_entries != ["REPO_COMMIT.txt"]:
                raise RuntimeError(f"Expected exactly one root REPO_COMMIT.txt; found {commit_entries}")
            if archive.read("REPO_COMMIT.txt").decode("ascii").strip() != commit:
                raise RuntimeError("Packaged REPO_COMMIT.txt does not match HEAD")
            validate_core_source(archive.read("codes/hr_core.py").decode("utf-8"))
            if "kaggle/s2_voting.ipynb" not in archive.namelist():
                raise RuntimeError("Bundle validation failed; missing file: kaggle/s2_voting.ipynb")

        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        raise

    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"{output}\nbytes: {output.stat().st_size}\nsha256: {digest}\ncommit: {commit}\n"
          "REPO_COMMIT.txt entries: 1\ncompatibility checks: PASS")
    return output, digest


if __name__ == "__main__":
    make_bundle()
