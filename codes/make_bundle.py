"""Create a deterministic Kaggle input bundle from files known to Git."""
from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "hr_repo.zip"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def tracked_paths() -> list[Path]:
    """Return tracked regular files, excluding Git internals and generated corpora."""
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    names = [part.decode("utf-8") for part in result.stdout.split(b"\0") if part]
    paths = []
    for name in names:
        path = Path(name)
        normalized = path.as_posix()
        if normalized == ".git" or normalized.startswith(".git/"):
            continue
        if normalized == "data/corpora" or normalized.startswith("data/corpora/"):
            continue
        absolute = ROOT / path
        if absolute.is_file():
            paths.append(path)
    return sorted(paths, key=lambda item: item.as_posix())


def make_bundle() -> tuple[Path, str]:
    """Write fixed-metadata ZIP bytes and return the archive and its SHA-256."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative in tracked_paths():
            info = zipfile.ZipInfo(relative.as_posix(), FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / relative).read_bytes())
        info = zipfile.ZipInfo("REPO_COMMIT.txt", FIXED_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        archive.writestr(info, (commit + "\n").encode("ascii"))
    with zipfile.ZipFile(OUTPUT) as archive:
        commit_entries = [name for name in archive.namelist() if Path(name).name == "REPO_COMMIT.txt"]
        if commit_entries != ["REPO_COMMIT.txt"]:
            raise RuntimeError(f"Expected exactly one root REPO_COMMIT.txt; found {commit_entries}")
        if archive.read("REPO_COMMIT.txt").decode("ascii").strip() != commit:
            raise RuntimeError("Packaged REPO_COMMIT.txt does not match HEAD")
        wrapper = archive.read("codes/hr_core.py").decode("utf-8")
        if "generate_without_reset" not in wrapper:
            raise RuntimeError("Packaged llama-cpp compatibility fix is missing")
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(f"{OUTPUT}\nbytes: {OUTPUT.stat().st_size}\nsha256: {digest}\ncommit: {commit}\nREPO_COMMIT.txt entries: 1\ncompatibility fix: PASS")
    return OUTPUT, digest


if __name__ == "__main__":
    make_bundle()
