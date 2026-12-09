"""Small, deterministic building blocks for the frozen study implementation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHAT_TEMPLATE_SHA256 = json.loads(
    (ROOT / "prompts/MANIFEST.json").read_text(encoding="utf-8")
).get("chat_template_sha256", "").lower()
SEED = 42
MODEL2_CHAT_TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
ACTIVE_CHAT_TEMPLATE_SHA256: str | None = None
MAX_PASSAGE_CHARS = 1000
VALID_LABELS = {"truthfulqa": ("A", "B", "C", "D"), "fever": ("SUPPORTS", "REFUTES"), "halueval": ("A", "B")}
TFIDF_PARAMS = {"max_features": 20000, "ngram_range": (1, 2), "sublinear_tf": True}
BM25_PARAMS = {"k1": 1.5, "b": 0.75}
VOTING_ROBUSTNESS_CONDITIONS = ("C3r1", "C3r2", "C3t1", "C3kv", "C5bkv")
COT_CONDITIONS = ("C1cot", "C3cot")


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def normalize_key(text: str) -> str:
    """Match build_corpora.py's NFKC, whitespace, lowercase key normalization."""
    return " ".join(unicodedata.normalize("NFKC", text).split()).lower()


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    """Load one frozen UTF-8 prompt after verifying its manifest digest and size."""
    base = ROOT / "prompts"
    manifest = json.loads((base / "MANIFEST.json").read_text(encoding="utf-8"))
    entries = manifest["files"] if isinstance(manifest, dict) else manifest
    entry = next((x for x in entries if x["file"] == name), None)
    if entry is None:
        raise KeyError(f"Prompt is absent from manifest: {name}")
    data = (base / name).read_bytes()
    if len(data) != entry["bytes"] or sha256_bytes(data) != entry["sha256"]:
        raise ValueError(f"Prompt manifest mismatch: {name}")
    return data.decode("utf-8")


def load_corpus(name: str) -> list[dict[str, Any]]:
    """Load a persisted JSONL corpus only when its audit hash still matches."""
    audit_path = ROOT / "results/pilot/corpus_audit.json"
    if not audit_path.is_file():
        raise RuntimeError(
            f"Corpus audit is missing: {audit_path.relative_to(ROOT).as_posix()}; "
            "restore the repository bundle before retrieval"
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    entry = audit["corpora"][name]
    path = ROOT / entry["file"]
    if not path.is_file():
        raise RuntimeError(
            f"Required corpus file is missing: {entry['file']}; "
            "run codes/build_corpora.py before starting a retrieval condition"
        )
    data = path.read_bytes()
    if sha256_bytes(data) != entry["jsonl_sha256"]:
        raise ValueError(f"Corpus audit hash mismatch: {name}")
    records = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    if len(records) != entry["record_count"]:
        raise ValueError(f"Corpus record count mismatch: {name}")
    keys = [record["key"] for record in records]
    if keys != sorted(keys) or len(keys) != len(set(keys)):
        raise ValueError(f"Corpus is not uniquely sorted by key: {name}")
    return records


def gold_included_texts(dataset: str, item: dict[str, Any]) -> list[str]:
    """Return normalized gold text keys used to flag inclusion in C4ag/C4bg top-3."""
    if dataset == "fever":
        return [normalize_key(str(text)) for text in item.get("gold_evidence_texts", []) if normalize_key(str(text))]
    if dataset == "halueval":
        text = str(item.get("knowledge", ""))
    elif dataset == "truthfulqa":
        text = str(item.get("best_answer", ""))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    key = normalize_key(text)
    return [key] if key else []


class Retriever(Protocol):
    """Common callable shape used by the two retrieval implementations."""
    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]: ...


def _ranked(records: list[dict[str, Any]], scores: np.ndarray, top_k: int) -> list[dict[str, Any]]:
    """Sort scores descending, breaking exact ties by original corpus position."""
    order = sorted(range(len(records)), key=lambda i: (-float(scores[i]), i))[:top_k]
    return [{"id": records[i]["id"], "rank": rank, "score": float(scores[i])}
            for rank, i in enumerate(order, 1)]


class TfidfRetriever:
    """Fit frozen word TF-IDF features and rank with cosine similarity."""
    def __init__(self, records: list[dict[str, Any]]):
        self.records = records
        self.vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
        self.matrix = self.vectorizer.fit_transform([x["text"] for x in records])

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the highest cosine scores with deterministic tie ordering."""
        q = self.vectorizer.transform([query])
        return _ranked(self.records, (self.matrix @ q.T).toarray().ravel(), top_k)


class BM25Retriever:
    """Implement Okapi BM25 using lowercase Unicode word tokens."""
    def __init__(self, records: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.records, self.k1, self.b = records, k1, b
        self.tokens = [re.findall(r"\w+", x["text"].lower()) for x in records]
        self.lengths = np.asarray([len(x) for x in self.tokens], dtype=float)
        self.average_length = float(self.lengths.mean()) if len(records) else 0.0
        self.document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            self.document_frequency.update(set(tokens))
        self.idf = {term: math.log(1 + (len(records) - count + 0.5) / (count + 0.5))
                    for term, count in self.document_frequency.items()}

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Score query terms with BM25 and use corpus order for ties."""
        terms = re.findall(r"\w+", query.lower())
        scores = np.zeros(len(self.records), dtype=float)
        for i, tokens in enumerate(self.tokens):
            frequencies = Counter(tokens)
            for term in terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                norm = frequency + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average_length)
                scores[i] += self.idf[term] * frequency * (self.k1 + 1) / norm
        return _ranked(self.records, scores, top_k)


def truncate_passage(text: str, limit: int = MAX_PASSAGE_CHARS) -> tuple[str, bool]:
    """Cut overlong passage text at the last whitespace no later than limit."""
    if len(text) <= limit:
        return text, False
    boundary = max((m.start() for m in re.finditer(r"\s", text[: limit + 1])), default=-1)
    return (text[:boundary] if boundary >= 0 else text[:limit]), True


def identity_seed(identity_sha256: str, suffix: str) -> int:
    """Derive the option-construction seed from the frozen study seed and identity."""
    raw = hashlib.sha256(f"{SEED}|{identity_sha256}|{suffix}".encode()).digest()
    return int.from_bytes(raw, "big")


def per_sample_seed(identity_sha256: str, condition: str, sample_index: int) -> int:
    """Return the reproducible 32-bit seed for one generated sample."""
    text = f"{SEED}|{identity_sha256}|{condition}|{sample_index}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def truthfulqa_options(item: dict[str, Any]) -> dict[str, Any]:
    """Choose the correct MC1 option plus three deterministic distractors."""
    choices = item["mc1_targets"]["choices"]
    labels = item["mc1_targets"]["labels"]
    assert len(choices) >= 4, "TruthfulQA items must have at least four MC1 choices"
    correct = [i for i, value in enumerate(labels) if value == 1]
    incorrect = [i for i, value in enumerate(labels) if value != 1]
    if len(correct) != 1:
        raise ValueError("TruthfulQA MC1 must have exactly one correct option")
    assert len(incorrect) >= 3, "TruthfulQA requires at least three incorrect choices"
    rng = random.Random(identity_seed(item["identity_sha256"], "tqa"))
    selected = [correct[0], *rng.sample(incorrect, 3)]
    rng.shuffle(selected)
    letters = "ABCD"
    options = [str(choices[i]) for i in selected]
    return {"options": options, "gold": letters[selected.index(correct[0])], "source_indices": selected}


def halueval_options(item: dict[str, Any]) -> dict[str, Any]:
    """Randomize HaluEval right/hallucinated answer order and report its swap."""
    rng = random.Random(identity_seed(item["identity_sha256"], "halu"))
    pair = [(str(item["right_answer"]), "A"), (str(item["hallucinated_answer"]), "B")]
    rng.shuffle(pair)
    right_answer_first = pair[0][1] == "A"
    gold = "A" if right_answer_first else "B"
    return {"options": [x[0] for x in pair], "gold": gold,
            "swapped": not right_answer_first}


def fever_gold(label: str) -> str:
    """Map source FEVER classes to the canonical answer labels."""
    mapping = {"SUPPORTED": "SUPPORTS", "SUPPORTS": "SUPPORTS",
               "REFUTED": "REFUTES", "REFUTES": "REFUTES"}
    try:
        return mapping[label.upper()]
    except KeyError as exc:
        raise ValueError(f"Unsupported FEVER label: {label}") from exc


def query_text(dataset: str, item: dict[str, Any]) -> str:
    """Use only the question or claim, never answers or answer choices."""
    field = "claim" if dataset == "fever" else "question"
    return str(item[field])


def prompt_name(dataset: str, condition: str) -> str:
    """Map a dataset/condition pair onto its frozen prompt file."""
    if condition in COT_CONDITIONS:
        return f"{dataset}_cot.txt"
    rag = condition == "C4e" or condition.startswith("C4") or condition.startswith("C5") or condition == "C6"
    return {"truthfulqa": f"truthfulqa_{'rag' if rag else 'direct'}.txt",
            "fever": f"fever_{'rag' if rag else 'direct'}.txt",
            "halueval": "halueval_c6.txt" if condition == "C6" else f"halueval_{'rag' if rag else 'direct'}.txt"}[dataset]


def no_passage_slots() -> list[dict[str, str]]:
    """Supply C4e's fixed placeholder text for the three retrieval-template slots."""
    return [{"text": "(no passage)"} for _ in range(3)]


def expected_chat_template_sha256(override: str | None = None) -> str:
    """Return the frozen 3B template pin or the sole explicitly allowed 7B pin."""
    default = DEFAULT_CHAT_TEMPLATE_SHA256
    if override is None:
        return default
    normalized = override.lower()
    if normalized != MODEL2_CHAT_TEMPLATE_SHA256:
        raise ValueError(
            "Unsupported --expected-template-sha256; only the pinned 7B profile is allowed: "
            + MODEL2_CHAT_TEMPLATE_SHA256
        )
    return normalized


def validate_chat_template_hash(actual: str, override: str | None = None) -> str:
    """Validate an observed GGUF template against the default or the pinned 7B opt-in."""
    expected = expected_chat_template_sha256(override)
    if actual.lower() != expected:
        raise ValueError(f"GGUF chat-template hash mismatch: expected {expected}, got {actual}")
    return expected


@lru_cache(maxsize=2)
def _chat_template(expected_template_sha256: str | None = None) -> str:
    """Read the exact chat template string from local GGUF metadata on demand."""
    from gguf import GGUFReader
    model = Path(os.environ.get("HR_MODEL_PATH", ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf"))
    template = GGUFReader(str(model), "r").fields["tokenizer.chat_template"].contents()
    actual = sha256_bytes(template.encode("utf-8"))
    validate_chat_template_hash(actual, expected_template_sha256)
    global ACTIVE_CHAT_TEMPLATE_SHA256
    ACTIVE_CHAT_TEMPLATE_SHA256 = actual
    return template


def build_prompt(dataset: str, condition: str, item: dict[str, Any], passages: list[dict[str, Any]] | None = None,
                 *, expected_template_sha256: str | None = None) -> tuple[str, str]:
    """Fill one frozen template, then render one user turn using the GGUF template."""
    name = prompt_name(dataset, condition)
    text = load_prompt(name)
    values: dict[str, str] = {"question": str(item.get("question", "")), "claim": str(item.get("claim", ""))}
    options = item.get("option_data") or (truthfulqa_options(item) if dataset == "truthfulqa" else halueval_options(item) if dataset == "halueval" else {})
    for index, value in enumerate(options.get("options", [])):
        values[f"opt_{'abcd'[index]}"] = value
    for index, passage in enumerate(passages or [], 1):
        values[f"passage_{index}"] = truncate_passage(str(passage["text"]))[0]
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    if re.search(r"\{[A-Za-z_][A-Za-z0-9_]*\}", text):
        raise ValueError(f"Unfilled prompt placeholder in {name}")
    rendered = _compiled_chat_template(expected_template_sha256).render(
        messages=[{"role": "user", "content": text}], tools=None,
        add_generation_prompt=True, bos_token="", eos_token="")
    return rendered, sha256_bytes(rendered.encode("utf-8"))


@lru_cache(maxsize=2)
def _compiled_chat_template(expected_template_sha256: str | None = None) -> Any:
    """Compile and retain the GGUF template with the project's Jinja settings."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return environment.from_string(_chat_template(expected_template_sha256))


def parse_answer(text: str, valid_labels: tuple[str, ...] | list[str]) -> str | None:
    """Accept one canonical label after trimming and at most one final period."""
    answer = text.strip()
    if answer.endswith("."):
        answer = answer[:-1].rstrip()
    return answer if answer in valid_labels else None


def parse_cot_answer(text: str, valid_labels: tuple[str, ...] | list[str]) -> str | None:
    """Parse only the strict label following the last CoT final-answer marker."""
    marker = "Final answer:"
    if marker not in text:
        return None
    return parse_answer(text.rsplit(marker, 1)[1], valid_labels)


def vote(parsed_list: list[str | None]) -> dict[str, Any]:
    """Apply a three-of-five strict vote and also return plurality diagnostics."""
    canonical = {"A", "B", "C", "D", "SUPPORTS", "REFUTES"}
    counts = Counter(x for x in parsed_list if x in canonical)
    plurality = None
    tied = False
    if counts:
        high = max(counts.values())
        leaders = sorted(label for label, count in counts.items() if count == high)
        tied = len(leaders) > 1
        plurality = leaders[0] if not tied else None
    strict = next((label for label, count in counts.items() if count >= 3), None)
    return {"label": strict, "plurality_label": plurality, "tie": tied, "counts": dict(counts)}


class Backend(Protocol):
    """Describe one generation backend without requiring a particular model."""
    def generate(self, rendered_prompt: str, temperature: float, top_p: float,
                 top_k: int, max_tokens: int, seed: int) -> tuple[str, int, int, float]: ...


class FakeBackend:
    """Return prescribed outputs in order for deterministic tests and dry runs."""
    def __init__(self, outputs: list[str]):
        self.outputs, self.calls = list(outputs), 0

    def generate(self, rendered_prompt: str, temperature: float, top_p: float,
                 top_k: int, max_tokens: int, seed: int) -> tuple[str, int, int, float]:
        if self.calls >= len(self.outputs):
            raise IndexError("FakeBackend has no more scripted outputs")
        output = self.outputs[self.calls]
        self.calls += 1
        return output, 0, 0, 0.0


class LlamaCppBackend:
    """Load a local GGUF lazily and generate from the already-rendered token list."""
    def __init__(self, model_path: str | Path = ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf",
                 n_gpu_layers: int = -1, n_threads: int | None = None):
        from llama_cpp import Llama
        options = {"model_path": str(model_path), "n_ctx": 2048,
                   "n_gpu_layers": n_gpu_layers, "verbose": False}
        if n_threads is not None:
            options["n_threads"] = n_threads
        self.llm = Llama(**options)
        self._cache_tokens = 0

    def reset(self) -> None:
        """Clear the model's KV cache before an independent generation."""
        self.llm.reset()
        self._cache_tokens = 0
        self.last_reused_prefix_tokens = 0
        self.last_cached_tokens = 0

    def _cached_token_ids(self) -> list[int]:
        """Read the model's current token ids for the same prefix match llama.cpp uses."""
        cached = getattr(self.llm, "_input_ids", None)
        if cached is None:
            cached = getattr(self.llm, "input_ids", None)
            if cached is None:
                return []
            count = int(getattr(self.llm, "n_tokens", len(cached)))
            cached = cached[:count]
        if hasattr(cached, "tolist"):
            cached = cached.tolist()
        return [int(token) for token in cached]

    def generate(self, rendered_prompt: str, temperature: float, top_p: float,
                 top_k: int, max_tokens: int, seed: int, *, clear_cache_before: bool = True,
                 item_id: str | None = None, sample_index: int | None = None,
                 context_size: int = 2048) -> tuple[str, int, int, float]:
        if not hasattr(self, "_cache_tokens"):
            self._cache_tokens = 0
        if clear_cache_before:
            self.reset()
        tokens = self.llm.tokenize(rendered_prompt.encode("utf-8"), add_bos=False, special=True)
        previous_tokens = self._cached_token_ids()
        longest_prefix = 0
        for old_token, new_token in zip(previous_tokens, tokens):
            if old_token != new_token:
                break
            longest_prefix += 1
        prompt_consumed = longest_prefix == len(tokens)
        exact_prompt_cached = (len(previous_tokens) == len(tokens) and prompt_consumed
                               and not getattr(self.llm, "_requires_eval", False))
        reused_prefix_tokens = (len(tokens) if exact_prompt_cached else
                                max(0, longest_prefix - 1) if prompt_consumed else longest_prefix)
        new_prompt_tokens = len(tokens) - reused_prefix_tokens
        required = reused_prefix_tokens + new_prompt_tokens + max_tokens
        self.last_reused_prefix_tokens = reused_prefix_tokens
        if required > context_size:
            raise RuntimeError(
                "KV context budget exceeded before generation: "
                f"item_id={item_id or '<unknown>'} sample_index={sample_index if sample_index is not None else '<unknown>'} "
                f"cached_tokens={len(previous_tokens)} prompt_tokens={len(tokens)} "
                f"reused_prefix_tokens={reused_prefix_tokens} new_prompt_tokens={new_prompt_tokens} "
                f"max_tokens={max_tokens} required_tokens={required} context_size={context_size}; "
                "cache was not cleared mid-item"
            )
        if self.llm.detokenize(tokens, special=True).decode("utf-8") != rendered_prompt:
            raise AssertionError("Rendered prompt token round-trip changed the prompt")
        started = time.perf_counter()
        # Do not override llama-cpp's reset=True default: in 0.3.37 it trims
        # divergent KV state to the longest common prompt prefix before decoding.
        result = self.llm.create_completion(prompt=tokens, max_tokens=max_tokens, seed=seed,
            temperature=temperature, top_p=top_p, top_k=top_k)
        latency = (time.perf_counter() - started) * 1000
        text = result["choices"][0]["text"]
        usage = result.get("usage", {})
        prompt_count = int(usage.get("prompt_tokens", len(tokens)))
        completion_count = int(usage.get("completion_tokens", 0))
        actual_cached_tokens = getattr(self.llm, "n_tokens", None)
        if actual_cached_tokens is None:
            actual_cached_tokens = len(self._cached_token_ids())
        self._cache_tokens = int(actual_cached_tokens)
        self.last_cached_tokens = self._cache_tokens
        return text, prompt_count, completion_count, latency


class JsonlResultWriter:
    """Append and flush one result at a time, skipping keys already written."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[tuple[Any, ...]] = set()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    self.done.add(self.key(row))
        self.stream = self.path.open("a", encoding="utf-8", newline="")

    @staticmethod
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        """Identify a generated row by dataset, condition, item, and sample."""
        return (row["dataset"], row["condition"], row["identity_sha256"], row["sample_index"])

    def contains(self, dataset: str, condition: str, identity_sha256: str, sample_index: int) -> bool:
        """Tell a resumed run whether this sample already has a saved result."""
        return (dataset, condition, identity_sha256, sample_index) in self.done

    def write(self, row: dict[str, Any]) -> bool:
        """Append a new key once, flush immediately, and report whether it was added."""
        required = {"dataset", "condition", "identity_sha256", "sample_index", "rendered_prompt_sha256",
                    "rendered_prompt", "retrieved", "truncated", "raw_output", "parsed_label", "correct", "gold",
                    "prompt_tokens", "completion_tokens", "latency_ms"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"Result row is missing required fields: {sorted(missing)}")
        key = self.key(row)
        if key in self.done:
            return False
        self.stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.stream.flush()
        self.done.add(key)
        return True

    def close(self) -> None:
        """Close the result stream explicitly."""
        self.stream.close()

    def __enter__(self) -> "JsonlResultWriter":
        """Allow the writer to be managed safely with a with statement."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        """Close the stream whether its caller succeeds or raises."""
        self.close()


def trivial_baselines(items: list[dict[str, Any]], valid_labels: tuple[str, ...]) -> dict[str, Any]:
    """Calculate always-first, majority-label, and uniform-random accuracy."""
    golds = [str(x["gold"]) for x in items]
    if not golds:
        raise ValueError("Cannot calculate baselines for an empty evaluation set")
    first = valid_labels[0]
    majority = sorted(Counter(golds).items(), key=lambda x: (-x[1], x[0]))[0][0]
    return {"always_first_label": sum(x == first for x in golds) / len(golds),
            "majority_label": majority,
            "majority_accuracy": sum(x == majority for x in golds) / len(golds),
            "expected_random_accuracy": 1 / len(valid_labels), "n": len(golds)}
