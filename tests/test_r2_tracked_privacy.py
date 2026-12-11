"""Prevent tracked files from reintroducing local paths or personal identifiers."""
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_MARKERS = ("ab" + "dul", "sa" + "mad", "hai" + "der", "anu" + "sha",
                "af" + "zal", "imsci" + "ences", "pesh" + "awar")
WINDOWS_PATH_MARKERS = ("F" + ":\\", "C" + ":\\" + "Users\\")
EMAIL_PATTERN = re.compile(rb"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
SKIP_NAMES = {".git-credentials", "credentials", "credentials.json"}
SKIP_SUFFIXES = {".token", ".secret", ".key"}


class TrackedPrivacyTests(unittest.TestCase):
    def test_tracked_files_have_no_local_paths_usernames_or_personal_emails(self):
        output = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                                capture_output=True, check=True).stdout
        findings = []
        for rel in filter(None, output.decode("utf-8").split("\0")):
            path = Path(rel)
            if (path.name.lower() in SKIP_NAMES or path.name.lower().startswith(".env")
                    or path.suffix.lower() in SKIP_SUFFIXES):
                continue
            data = (ROOT / path).read_bytes()
            if b"\0" in data:
                continue
            for line_number, line in enumerate(data.splitlines(), 1):
                lowered = line.lower()
                if any(marker.lower().encode() in lowered for marker in USER_MARKERS):
                    findings.append(f"{rel}:{line_number}: username/name marker")
                if any(marker.lower().encode() in lowered for marker in WINDOWS_PATH_MARKERS):
                    findings.append(f"{rel}:{line_number}: absolute Windows path")
                if EMAIL_PATTERN.search(line):
                    findings.append(f"{rel}:{line_number}: personal email pattern")
        self.assertEqual(findings, [], "Tracked privacy findings: " + "; ".join(findings))
