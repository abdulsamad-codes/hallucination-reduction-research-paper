"""Extract a code bundle into a clean directory and run its unittest suite."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def run_clean_bundle_tests(bundle: Path = ROOT / "dist/hr_repo.zip") -> int:
    bundle = Path(bundle).resolve()
    if not bundle.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle}")
    with tempfile.TemporaryDirectory(prefix="hr_clean_package_") as temp:
        destination = Path(temp)
        with zipfile.ZipFile(bundle) as archive:
            for member in archive.infolist():
                member_path = PurePosixPath(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise RuntimeError(f"Unsafe archive member: {member.filename}")
            archive.extractall(destination)

        if (destination / "data/corpora").exists():
            raise AssertionError("Clean package unexpectedly contains data/corpora")
        raw_result_files = list((destination / "results").rglob("raw_*.jsonl")) if (destination / "results").exists() else []
        print("EXTRACTED DATA/CORPORA:", "present" if (destination / "data/corpora").exists() else "absent")
        print("EXTRACTED LOCAL RAW RESULT FILES:", len(raw_result_files))
        print("PACKAGED CORPUS AUDIT:", (destination / "results/pilot/corpus_audit.json").is_file())

        env = {name: os.environ[name] for name in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
               if name in os.environ}
        env["HR_CLEAN_BUNDLE_TEST"] = "1"
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
        result = subprocess.run(command, cwd=destination, env=env, capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(run_clean_bundle_tests())
