"""Unit tests for deterministic helpers; these tests never create a model."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codes import hr_core


class CoreTests(unittest.TestCase):
    """Exercise the frozen helper behaviors with small local fixtures."""

    def test_answer_parser(self):
        """Accept one label and reject malformed or noncanonical output."""
        labels = ("A", "B", "C", "D")
        self.assertEqual(hr_core.parse_answer(" A ", labels), "A")
        self.assertEqual(hr_core.parse_answer("B.", labels), "B")
        for text in ("A B", "a", "", "answer A", "A.."):
            self.assertIsNone(hr_core.parse_answer(text, labels), text)

    def test_strict_voting_and_plurality(self):
        """Check strict threshold, invalid handling, ties, and secondary fields."""
        self.assertEqual(hr_core.vote(["A"] * 5)["label"], "A")
        self.assertEqual(hr_core.vote(["A"] * 3 + ["B"] * 2)["label"], "A")
        self.assertEqual(hr_core.vote(["A"] * 3 + [None, "B"])["label"], "A")
        tie = hr_core.vote(["A", "A", "B", "B", "C"])
        self.assertIsNone(tie["label"])
        self.assertIsNone(tie["plurality_label"])
        self.assertTrue(tie["tie"])
        invalid = hr_core.vote([None] * 5)
        self.assertIsNone(invalid["plurality_label"])
        self.assertFalse(invalid["tie"])

    def test_manifest_mismatch_in_temporary_copy(self):
        """Reject changed prompt bytes without changing the repository prompt."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "prompts").mkdir()
            (root / "prompts/p.txt").write_bytes(b"changed")
            manifest = [{"file": "p.txt", "bytes": 7, "sha256": hashlib.sha256(b"original").hexdigest()}]
            (root / "prompts/MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(hr_core, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                    hr_core.load_prompt("p.txt")

    def test_retrievers_and_frozen_parameters(self):
        """Rank a toy collection and verify its fixed vectorizer and BM25 values."""
        records = [{"id": "x", "text": "apple fruit red", "key": "apple fruit red"},
                   {"id": "y", "text": "banana fruit yellow", "key": "banana fruit yellow"},
                   {"id": "z", "text": "apple computer laptop", "key": "apple computer laptop"}]
        tfidf = hr_core.TfidfRetriever(records)
        bm25 = hr_core.BM25Retriever(records)
        self.assertEqual(tfidf.vectorizer.get_params()["max_features"], 20000)
        self.assertEqual(tfidf.vectorizer.get_params()["ngram_range"], (1, 2))
        self.assertTrue(tfidf.vectorizer.get_params()["sublinear_tf"])
        self.assertEqual((bm25.k1, bm25.b), (1.5, 0.75))
        self.assertEqual(tfidf.retrieve("apple", 1)[0]["id"], "x")
        self.assertEqual(bm25.retrieve("apple", 1)[0]["id"], "x")
        self.assertEqual(tfidf.retrieve("missing", 3)[0]["id"], "x")

    def test_truncation_boundaries(self):
        """Preserve short text and cut long text at whitespace or hard limit."""
        self.assertEqual(hr_core.truncate_passage("short", 5), ("short", False))
        self.assertEqual(hr_core.truncate_passage("abc def", 5), ("abc", True))
        self.assertEqual(hr_core.truncate_passage("abcdef", 5), ("abcde", True))
        self.assertEqual(hr_core.truncate_passage("abc def", 4), ("abc", True))

    def test_truthfulqa_options_are_deterministic_and_valid(self):
        """Choose three distractors reproducibly and locate the gold option."""
        item = {"identity_sha256": "a" * 64,
                "mc1_targets": {"choices": ["right", "wrong1", "wrong2", "wrong3", "wrong4"],
                                "labels": [1, 0, 0, 0, 0]}}
        a, b = hr_core.truthfulqa_options(item), hr_core.truthfulqa_options(item)
        self.assertEqual(a, b)
        self.assertEqual(len(a["options"]), 4)
        self.assertEqual(a["options"]["ABCD".index(a["gold"])], "right")
        other = dict(item, identity_sha256="b" * 64)
        self.assertNotEqual(a["options"], hr_core.truthfulqa_options(other)["options"])
        too_small = {"identity_sha256": "c" * 64,
                     "mc1_targets": {"choices": ["right", "one", "two"],
                                     "labels": [1, 0, 0]}}
        with self.assertRaises(AssertionError):
            hr_core.truthfulqa_options(too_small)

    def test_halueval_options_track_gold_and_swap(self):
        """Ensure randomized display letters still identify the right answer."""
        for value in ("a" * 64, "b" * 64):
            item = {"identity_sha256": value, "right_answer": "correct", "hallucinated_answer": "wrong"}
            result = hr_core.halueval_options(item)
            self.assertEqual(result["options"]["AB".index(result["gold"])], "correct")
            self.assertEqual(result["swapped"], result["gold"] == "B")

    def test_llama_round_trip_uses_special_detokenize(self):
        prompt = "<|im_start|>user\nCafé? <|im_end|>"

        class FakeLLM:
            def reset(self):
                pass

            def tokenize(self, data, add_bos, special):
                return [11, 12, 13]

            def detokenize(self, tokens, special=False):
                decoded = prompt if special else prompt.replace("<|im_start|>", "").replace("<|im_end|>", "")
                return decoded.encode("utf-8")

            def create_completion(self, **kwargs):
                return {"choices": [{"text": "A"}],
                        "usage": {"prompt_tokens": len(kwargs["prompt"]), "completion_tokens": 1}}

        backend = hr_core.LlamaCppBackend.__new__(hr_core.LlamaCppBackend)
        backend.llm = FakeLLM()
        result = backend.generate(prompt, temperature=0.0, top_p=1.0, top_k=1, max_tokens=16, seed=7)
        self.assertEqual(result[0], "A")

    def test_llama_round_trip_still_detects_changes(self):
        prompt = "<|im_start|>user\nCafé? <|im_end|>"

        class FakeLLM:
            def reset(self):
                pass

            def tokenize(self, data, add_bos, special):
                return [11, 12, 13]

            def detokenize(self, tokens, special=False):
                if special:
                    return (prompt + " altered").encode("utf-8")
                return prompt.replace("<|im_start|>", "").replace("<|im_end|>", "").encode("utf-8")

            def create_completion(self, **kwargs):
                return {"choices": [{"text": "A"}],
                        "usage": {"prompt_tokens": len(kwargs["prompt"]), "completion_tokens": 1}}

        backend = hr_core.LlamaCppBackend.__new__(hr_core.LlamaCppBackend)
        backend.llm = FakeLLM()
        with self.assertRaisesRegex(AssertionError, "round-trip"):
            backend.generate(prompt, temperature=0.0, top_p=1.0, top_k=1, max_tokens=16, seed=7)

    def test_frozen_example_prompt_rendering_with_fixture_template(self):
        """Check placeholder replacement and one-user rendering without a local GGUF."""
        item = {"question": "Which is the smallest country?", "identity_sha256": "c" * 64,
                "option_data": {"options": ["Vatican City", "Monaco", "Nauru", "San Marino"], "gold": "A"}}
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        template = ("{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
        prompt = hr_core.load_prompt("truthfulqa_direct.txt")
        values = {"question": item["question"], "opt_a": "Vatican City", "opt_b": "Monaco", "opt_c": "Nauru", "opt_d": "San Marino"}
        for key, value in values.items():
            prompt = prompt.replace("{" + key + "}", value)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        expected = env.from_string(template).render(messages=[{"role": "user", "content": prompt}], tools=None, add_generation_prompt=True, bos_token="", eos_token="")
        hr_core._compiled_chat_template.cache_clear()
        try:
            with patch.object(hr_core, "_chat_template", return_value=template):
                actual, digest = hr_core.build_prompt("truthfulqa", "C1", item)
        finally:
            hr_core._compiled_chat_template.cache_clear()
        self.assertEqual(actual, expected)
        self.assertEqual(digest, hashlib.sha256(actual.encode()).hexdigest())
        self.assertNotRegex(actual, r"\{(?:question|opt_[a-d]|passage_[1-3])\}")

    def test_resumable_writer(self):
        """Skip keys found in a previous JSONL file and append new keys once."""
        row = {"dataset": "fever", "condition": "C1", "identity_sha256": "id", "sample_index": 0,
               "rendered_prompt": "prompt", "rendered_prompt_sha256": "hash", "retrieved": [], "truncated": [], "raw_output": "SUPPORTS",
               "parsed_label": "SUPPORTS", "correct": True, "gold": "SUPPORTS", "prompt_tokens": 5,
               "completion_tokens": 1, "latency_ms": 1.0}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.jsonl"
            with hr_core.JsonlResultWriter(path) as writer:
                self.assertTrue(writer.write(row))
            with hr_core.JsonlResultWriter(path) as writer:
                self.assertTrue(writer.contains("fever", "C1", "id", 0))
                self.assertFalse(writer.write(row))
                self.assertTrue(writer.write(dict(row, sample_index=1)))
                writer.close()
                self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)

    def test_per_sample_seeds(self):
        """Ensure sample seeds repeat for the same sample and vary across samples."""
        values = [hr_core.per_sample_seed("d" * 64, "C3", i) for i in range(5)]
        self.assertEqual(values, [hr_core.per_sample_seed("d" * 64, "C3", i) for i in range(5)])
        self.assertEqual(len(set(values)), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
