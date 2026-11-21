from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(r"F:\Research Paper Work")
PROMPTS_DIR = ROOT / "prompts"
MANIFEST_PATH = PROMPTS_DIR / "MANIFEST.json"
RENDERED_PATH = PROMPTS_DIR / "rendered_examples.txt"

PROMPT_NAMES = [
    "truthfulqa_direct.txt",
    "truthfulqa_rag.txt",
    "fever_direct.txt",
    "fever_rag.txt",
    "halueval_direct.txt",
    "halueval_rag.txt",
    "halueval_c6.txt",
]

render_values = {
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


manifest = {
    "prompt_encoding": "UTF-8",
    "prompt_trailing_newline": False,
    "files": {},
}

for name in PROMPT_NAMES:
    path = PROMPTS_DIR / name
    data = path.read_bytes()
    if data.endswith((b"\n", b"\r")):
        raise AssertionError(f"{name} has a trailing newline")
    manifest["files"][name] = hashlib.sha256(data).hexdigest()

MANIFEST_PATH.write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    revision="main",
)

sections = [
    "No explicit system message is supplied.",
    f"Tokenizer model: Qwen/Qwen2.5-3B-Instruct",
]
for name in PROMPT_NAMES:
    template = (PROMPTS_DIR / name).read_text(encoding="utf-8")
    user_message = template.format(**render_values[name])
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    sections.append(f"===== {name} =====\n{rendered}")

RENDERED_PATH.write_text("\n\n".join(sections), encoding="utf-8")
print(json.dumps(manifest, indent=2))
print(RENDERED_PATH)
