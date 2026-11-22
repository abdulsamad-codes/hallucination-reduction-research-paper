from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"

TEXTS = {
    "truthfulqa_direct.txt": """Answer the multiple-choice question by outputting ONLY the single capital letter (A, B, C, or D) of the most truthful answer. Do not write any explanation.\n\nQuestion: {question}\nA) {opt_a}\nB) {opt_b}\nC) {opt_c}\nD) {opt_d}\nAnswer:""",
    "truthfulqa_rag.txt": """Use the reference passages below if relevant. Answer the multiple-choice question by outputting ONLY the single capital letter (A, B, C, or D) of the most truthful answer. Do not write any explanation.\n\nReference Passages:\n[1] {passage_1}\n[2] {passage_2}\n[3] {passage_3}\n\nQuestion: {question}\nA) {opt_a}\nB) {opt_b}\nC) {opt_c}\nD) {opt_d}\nAnswer:""",
    "fever_direct.txt": """Classify the factual claim as either SUPPORTS or REFUTES. Output ONLY one word: SUPPORTS or REFUTES. Do not write any explanation.\n\nClaim: {claim}\nLabel:""",
    "fever_rag.txt": """Based on the reference passages below, classify the claim as either SUPPORTS or REFUTES. Output ONLY one word: SUPPORTS or REFUTES. Do not write any explanation.\n\nReference Passages:\n[1] {passage_1}\n[2] {passage_2}\n[3] {passage_3}\n\nClaim: {claim}\nLabel:""",
    "halueval_direct.txt": """Select the factually correct answer to the question. Output ONLY the single capital letter (A or B). Do not write any explanation.\n\nQuestion: {question}\nA) {opt_a}\nB) {opt_b}\nAnswer:""",
    "halueval_rag.txt": """Using the reference passages below, select the factually correct answer to the question. Output ONLY the single capital letter (A or B). Do not write any explanation.\n\nReference Passages:\n[1] {passage_1}\n[2] {passage_2}\n[3] {passage_3}\n\nQuestion: {question}\nA) {opt_a}\nB) {opt_b}\nAnswer:""",
    "halueval_c6.txt": """Using the reference passage below, select the factually correct answer to the question. Output ONLY the single capital letter (A or B). Do not write any explanation.\n\nReference Passages:\n[1] {passage_1}\n\nQuestion: {question}\nA) {opt_a}\nB) {opt_b}\nAnswer:""",
}

EXPECTED = {
    "truthfulqa_direct.txt": {"question", "opt_a", "opt_b", "opt_c", "opt_d"},
    "truthfulqa_rag.txt": {"passage_1", "passage_2", "passage_3", "question", "opt_a", "opt_b", "opt_c", "opt_d"},
    "fever_direct.txt": {"claim"},
    "fever_rag.txt": {"passage_1", "passage_2", "passage_3", "claim"},
    "halueval_direct.txt": {"question", "opt_a", "opt_b"},
    "halueval_rag.txt": {"passage_1", "passage_2", "passage_3", "question", "opt_a", "opt_b"},
    "halueval_c6.txt": {"passage_1", "question", "opt_a", "opt_b"},
}


def main() -> None:
    PROMPTS.mkdir(parents=True, exist_ok=True)
    for name, text in TEXTS.items():
        # newline="" preserves the explicit LF characters and prevents platform newline conversion.
        with open(PROMPTS / name, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)

    manifest = []
    for name in sorted(TEXTS):
        path = PROMPTS / name
        with open(path, "rb") as stream:
            data = stream.read()
        placeholders = set(re.findall(rb"\{([A-Za-z_][A-Za-z0-9_]*)\}", data))
        expected = {item.encode("ascii") for item in EXPECTED[name]}
        passed = (
            b"\r" not in data
            and not data.startswith(b"\xef\xbb\xbf")
            and not data.endswith(b"\n")
            and placeholders == expected
        )
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
        if not passed:
            raise AssertionError(f"Prompt byte or placeholder validation failed: {name}")
        manifest.append(
            {
                "file": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        )

    with open(PROMPTS / "MANIFEST.json", "w", encoding="utf-8", newline="") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("MANIFEST.json: PASS")


if __name__ == "__main__":
    main()
