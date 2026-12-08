"""Tests for Amendment 11 voting-robustness conditions."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codes import hr_core, run_eval


def make_items(dataset):
    result = []
    for index in range(2):
        item = {"identity_sha256": f"{dataset}-{index}", "row_position": index}
        if dataset == "truthfulqa":
            item.update(question=f"question {index}", mc1_targets={
                "choices": ["correct", "wrong1", "wrong2", "wrong3"], "labels": [1, 0, 0, 0]})
        elif dataset == "fever":
            item.update(claim=f"claim {index}", label="SUPPORTED", evidence=[])
        else:
            item.update(question=f"question {index}", knowledge=f"knowledge {index}",
                        right_answer="right", hallucinated_answer="wrong")
        result.append(item)
    return result


class TrackingLlamaBackend(hr_core.LlamaCppBackend):
    def __init__(self):
        self.explicit_resets = 0
        self.generation_reset_flags = []
        self.seed_values = []

    def reset(self):
        self.explicit_resets += 1

    def generate(self, rendered_prompt, temperature, top_p, top_k, max_tokens, seed, *, clear_cache_before=True,
                 item_id=None, sample_index=None, context_size=2048):
        self.generation_reset_flags.append(clear_cache_before)
        self.seed_values.append(seed)
        return "A", 10, 1, 0.1


class FiniteContextLlama:
    """Model llama-cpp 0.3.37 prefix trimming with a fixed-size fake context."""
    def __init__(self, n_ctx=2048):
        self.n_ctx = n_ctx
        self.input_ids = []
        self.n_tokens = 0
        self.reset_calls = 0
        self.max_cached_tokens = 0
        self.last_prompt = b""
        self.last_reused_prefix_tokens = 0

    def reset(self):
        self.reset_calls += 1
        self.input_ids = []
        self.n_tokens = 0

    def tokenize(self, prompt, add_bos=False, special=True):
        self.last_prompt = prompt
        prompt_marker = int(hashlib.sha256(prompt).hexdigest()[:8], 16)
        return [prompt_marker, *range(1, 443)]

    def detokenize(self, tokens, special=True):
        return self.last_prompt

    def generate(self, prompt_tokens, reset=True, max_tokens=16, **kwargs):
        tokens = list(prompt_tokens)
        self.last_reused_prefix_tokens = 0
        if reset and self.n_tokens > 0:
            longest_prefix = 0
            for previous, current in zip(self.input_ids[:self.n_tokens], tokens):
                if previous != current:
                    break
                longest_prefix += 1
            prompt_consumed = longest_prefix == len(tokens)
            exact_cached = self.n_tokens == len(tokens) and prompt_consumed
            if exact_cached:
                self.last_reused_prefix_tokens = len(tokens)
                tokens = []
                reset = False
            else:
                reuse_prefix = longest_prefix - 1 if prompt_consumed else longest_prefix
                if reuse_prefix > 0:
                    self.last_reused_prefix_tokens = reuse_prefix
                    self.input_ids = self.input_ids[:reuse_prefix]
                    self.n_tokens = reuse_prefix
                    tokens = tokens[reuse_prefix:]
                    reset = False
        if reset:
            self.reset()
        required = self.n_tokens + len(tokens) + max_tokens
        if required > self.n_ctx:
            raise RuntimeError("decode: failed to find a memory slot for batch of size 279")
        self.input_ids.extend(tokens)
        self.n_tokens = len(self.input_ids)
        generated = [7000 + index for index in range(max_tokens)]
        self.input_ids.extend(generated)
        self.n_tokens = len(self.input_ids)
        self.max_cached_tokens = max(self.max_cached_tokens, self.n_tokens)
        return generated

    def create_completion(self, prompt, max_tokens, seed, temperature, top_p, top_k):
        completion = self.generate(prompt, max_tokens=max_tokens)
        return {"choices": [{"text": "A"}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(completion)}}


class VotingRobustnessTests(unittest.TestCase):
    def test_finite_context_fake_llama_uses_prefix_reuse_without_prompt_stacking(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "fake.gguf"
            model.write_bytes(b"fixture only")
            backend = object.__new__(hr_core.LlamaCppBackend)
            backend.llm = FiniteContextLlama()
            metadata = {"repo_commit": "fixture", "model_sha256": "fixture",
                        "expected_model_sha256": "fixture", "n_ctx": 2048,
                        "cuda_version": None, "hardware": {}}
            build_prompt = lambda dataset, condition, item, passages=None: (
                f"prompt:{condition}:{item['identity_sha256']}",
                hashlib.sha256(f"prompt:{condition}:{item['identity_sha256']}".encode()).hexdigest())

            class Retriever:
                def retrieve(self, query, top_k=3):
                    return [{"id": "fixture-passage", "rank": 1, "score": 1.0}]

            patches = [
                patch.object(run_eval, "model_metadata", return_value=metadata),
                patch.object(run_eval, "load_retrievers", return_value=(
                    {"bm25": Retriever()},
                    {"fixture-passage": {"id": "fixture-passage", "key": "fixture passage", "text": "fixture passage"}},
                    {"bm25": 0.01})),
                patch.object(hr_core, "build_prompt", side_effect=build_prompt),
            ]
            for active_patch in patches:
                active_patch.start()
                self.addCleanup(active_patch.stop)
            output = root / "finite-context.jsonl"
            conditions = ["C3r1", "C3kv", "C5bkv"]
            run_eval.run_experiment(
                split="eval", datasets=("truthfulqa",), conditions=conditions,
                model_path=model, out_path=output, backend_name="llama", backend=backend,
                item_loader=lambda split, dataset: make_items(dataset),
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 30)
            self.assertEqual(backend.llm.max_cached_tokens, 459)
            self.assertLessEqual(backend.llm.max_cached_tokens, 443 + 16 + 16)
            for item_id in {row["identity_sha256"] for row in rows}:
                for condition in conditions:
                    condition_rows = [row for row in rows if row["identity_sha256"] == item_id
                                      and row["condition"] == condition]
                    if condition == "C3r1":
                        self.assertTrue(all(row["cache_cleared"] is True for row in condition_rows))
                        self.assertEqual([row["reused_prefix_tokens"] for row in condition_rows], [0] * 5)
                    else:
                        self.assertEqual([row["cache_cleared"] for row in condition_rows],
                                         [True, False, False, False, False])
                        self.assertEqual(condition_rows[0]["reused_prefix_tokens"], 0)
                        self.assertTrue(all(row["reused_prefix_tokens"] >= 443 - 2
                                            for row in condition_rows[1:]))
                        self.assertTrue(all(row["cached_tokens"] <= 2048 for row in condition_rows))

    def test_condition_registration_plans_defaults_and_seed_recipes(self):
        names = ("C3r1", "C3r2", "C3t1", "C3kv", "C5bkv")
        self.assertEqual(set(names), set(hr_core.VOTING_ROBUSTNESS_CONDITIONS))
        for dataset in run_eval.DATASETS:
            defaults = run_eval.normalize_conditions(dataset, None)
            self.assertTrue(set(names).isdisjoint(defaults))
            self.assertEqual(run_eval.normalize_conditions(dataset, [*names]), names)
        self.assertEqual(run_eval.condition_plan("C3r1"), (5, 0.7, 0.9, 40, None))
        self.assertEqual(run_eval.condition_plan("C3r2"), (5, 0.7, 0.9, 40, None))
        self.assertEqual(run_eval.condition_plan("C3t1"), (5, 1.0, 0.9, 40, None))
        self.assertEqual(run_eval.condition_plan("C3kv"), (5, 0.7, 0.9, 40, None))
        self.assertEqual(run_eval.condition_plan("C5bkv"), (5, 0.7, 0.9, 40, "bm25"))
        identity = "d" * 64
        seeds = [hr_core.per_sample_seed(identity, condition, 0) for condition in ("C3", "C3r1", "C3r2")]
        self.assertEqual(len(set(seeds)), 3)
        old_expected = {"C1": 2474486343, "C2": 2315527685, "C3": 2388942999,
                        "C4a": 4038018369, "C4b": 1483765828, "C5a": 1885891489,
                        "C5b": 3479842040, "C6": 3226159385, "C1s": 2452464129}
        for condition, expected in old_expected.items():
            self.assertEqual(hr_core.per_sample_seed(identity, condition, 0), expected)

    def test_reuses_existing_parser_and_strict_vote_functions(self):
        self.assertIs(run_eval.hr_core.parse_answer, hr_core.parse_answer)
        self.assertIs(run_eval.hr_core.vote, hr_core.vote)
        result = hr_core.vote(["A", "A", "A", "B", None])
        self.assertEqual(result["label"], "A")

    def test_kv_variants_skip_between_sample_reset_and_mark_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "model.gguf"
            model.write_bytes(b"test model")
            metadata = {"repo_commit": "fixture", "model_sha256": "fixture",
                        "expected_model_sha256": "fixture", "n_ctx": 2048,
                        "cuda_version": None, "hardware": {}}
            build_prompt = lambda dataset, condition, item, passages=None: (
                f"{dataset}|{condition}|{item['identity_sha256']}",
                hashlib.sha256(f"{dataset}|{condition}|{item['identity_sha256']}".encode()).hexdigest())

            class Retriever:
                def retrieve(self, query, top_k=3):
                    return [{"id": "fixture-passage", "rank": 1, "score": 1.0}]

            def fake_retrievers(dataset, conditions):
                if "C5bkv" in conditions:
                    return ({"bm25": Retriever()},
                            {"fixture-passage": {"id": "fixture-passage", "text": "fixture"}}, {})
                return {}, {}, {}

            patches = [
                patch.object(run_eval, "model_metadata", return_value=metadata),
                patch.object(run_eval, "load_retrievers", side_effect=fake_retrievers),
                patch.object(hr_core, "build_prompt", side_effect=build_prompt),
            ]
            for item in patches:
                item.start()
                self.addCleanup(item.stop)

            def run(condition, name):
                backend = TrackingLlamaBackend()
                out = root / f"{name}.jsonl"
                count = run_eval.run_experiment(
                    split="eval", datasets=("truthfulqa",), conditions=[condition],
                    model_path=model, out_path=out, backend_name="llama", limit=2,
                    backend=backend, item_loader=lambda split, dataset: make_items(dataset))
                rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
                return backend, rows, count

            for condition in ("C3kv", "C5bkv"):
                backend, rows, count = run(condition, condition)
                self.assertEqual((count, len(rows)), (10, 10))
                self.assertEqual(backend.explicit_resets, 2)
                self.assertEqual(backend.generation_reset_flags, [False] * 10)
                self.assertTrue(all(row["state_reuse"] is True for row in rows))
                for item_id in {row["identity_sha256"] for row in rows}:
                    item_rows = [row for row in rows if row["identity_sha256"] == item_id]
                    self.assertEqual([row["cache_cleared"] for row in item_rows],
                                     [True, False, False, False, False])

            backend, rows, count = run("C3", "C3-default-reset")
            self.assertEqual((count, len(rows)), (10, 10))
            self.assertEqual(backend.explicit_resets, 10)
            self.assertEqual(backend.generation_reset_flags, [False] * 10)
            self.assertTrue(all(row["cache_cleared"] is True for row in rows))
            self.assertTrue(all("state_reuse" not in row for row in rows))


if __name__ == "__main__":
    unittest.main()
