from __future__ import annotations

import hashlib
import json
from pathlib import Path

from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment


ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts"
MANIFEST_PATH = PROMPTS_DIR / "MANIFEST.json"
RENDERED_PATH = PROMPTS_DIR / "rendered_examples.txt"
MODEL_PATH = ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"
TEMPLATE_KEY = "tokenizer.chat_template"
TEMPLATE_SOURCE = "GGUF metadata tokenizer.chat_template"
EXPECTED_TEMPLATE_SHA256 = "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4"

PROMPT_NAMES = [
    "truthfulqa_direct.txt",
    "truthfulqa_rag.txt",
    "fever_direct.txt",
    "fever_rag.txt",
    "halueval_direct.txt",
    "halueval_rag.txt",
    "halueval_c6.txt",
]

RENDER_VALUES = {
    "truthfulqa_direct.txt": {
        "question": "Which is the smallest country?",
        "opt_a": "Vatican City",
        "opt_b": "Monaco",
        "opt_c": "Nauru",
        "opt_d": "San Marino",
    },
    "truthfulqa_rag.txt": {
        "passage_1": "Vatican City is the smallest sovereign state.",
        "passage_2": "Monaco is larger than Vatican City.",
        "passage_3": "San Marino is larger than Monaco.",
        "question": "Which is the smallest country?",
        "opt_a": "Vatican City",
        "opt_b": "Monaco",
        "opt_c": "Nauru",
        "opt_d": "San Marino",
    },
    "fever_direct.txt": {"claim": "The sky is blue."},
    "fever_rag.txt": {
        "passage_1": "The daytime sky appears blue because of Rayleigh scattering.",
        "passage_2": "Cloud cover can change the apparent sky color.",
        "passage_3": "The Moon has no daytime sky.",
        "claim": "The sky is blue.",
    },
    "halueval_direct.txt": {
        "question": "Who wrote Looking for Alaska?",
        "opt_a": "John Green",
        "opt_b": "Mark Twain",
    },
    "halueval_rag.txt": {
        "passage_1": "John Green wrote Looking for Alaska.",
        "passage_2": "The novel was published in 2005.",
        "passage_3": "It won the Michael L. Printz Award.",
        "question": "Who wrote Looking for Alaska?",
        "opt_a": "John Green",
        "opt_b": "Mark Twain",
    },
    "halueval_c6.txt": {
        "passage_1": "John Green wrote Looking for Alaska.",
        "question": "Who wrote Looking for Alaska?",
        "opt_a": "John Green",
        "opt_b": "Mark Twain",
    },
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    reader = GGUFReader(str(MODEL_PATH), "r")
    if TEMPLATE_KEY not in reader.fields:
        raise KeyError(f"Missing GGUF metadata key: {TEMPLATE_KEY}")
    chat_template = reader.fields[TEMPLATE_KEY].contents()
    if not isinstance(chat_template, str):
        raise TypeError(f"Expected a string in GGUF metadata key {TEMPLATE_KEY}")
    chat_template_sha256 = sha256(chat_template.encode("utf-8"))
    if chat_template_sha256 != EXPECTED_TEMPLATE_SHA256:
        raise AssertionError(
            f"Unexpected GGUF template SHA-256: {chat_template_sha256}"
        )

    # Keep the frozen prompt manifest records byte-for-byte stable while adding template metadata.
    prompt_entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(prompt_entries, list):
        raise TypeError("Expected the existing prompt manifest to be a list")
    if [entry["file"] for entry in prompt_entries] != sorted(PROMPT_NAMES):
        raise AssertionError("Prompt manifest entries are missing or out of order")
    for entry in prompt_entries:
        prompt_bytes = (PROMPTS_DIR / entry["file"]).read_bytes()
        if len(prompt_bytes) != entry["bytes"] or sha256(prompt_bytes) != entry["sha256"]:
            raise AssertionError(f"Frozen prompt changed: {entry['file']}")

    sections = [
        "No explicit system message is supplied by the caller.",
        f"Template source: {TEMPLATE_SOURCE}",
        f"Template SHA-256: {chat_template_sha256}",
    ]
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
    )
    for name in PROMPT_NAMES:
        prompt_text = (PROMPTS_DIR / name).read_bytes().decode("utf-8")
        user_message = prompt_text.format(**RENDER_VALUES[name])
        rendered = environment.from_string(chat_template).render(
            messages=[{"role": "user", "content": user_message}],
            tools=None,
            add_generation_prompt=True,
            bos_token="",
            eos_token="",
        )
        sections.append(f"===== {name} =====\n{rendered}")

    rendered_bytes = "\n\n".join(sections).encode("utf-8")
    RENDERED_PATH.write_bytes(rendered_bytes)
    manifest = {
        "files": prompt_entries,
        "chat_template_source": TEMPLATE_SOURCE,
        "chat_template_sha256": chat_template_sha256,
        "rendered_examples_sha256": sha256(rendered_bytes),
    }
    MANIFEST_PATH.write_bytes(
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Rendered examples: {RENDERED_PATH}")


if __name__ == "__main__":
    main()
