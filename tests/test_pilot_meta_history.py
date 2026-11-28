"""Keep prior metadata files when a pilot output is resumed."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from codes import hr_core, run_eval


class TokenizerStub:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(min(len(text), 8)))


def make_items(dataset: str) -> list[dict[str, object]]:
    result = []
    for index in range(2):
        base: dict[str, object] = {"identity_sha256": f"{dataset}-{index}", "row_position": index}
        if dataset == "truthfulqa":
            base.update(question=f"question {index}", mc1_targets={"choices": ["correct", "wrong1", "wrong2", "wrong3"], "labels": [1, 0, 0, 0]})
        elif dataset == "fever":
            base.update(claim=f"claim {index}", label="SUPPORTED" if index == 0 else "REFUTED", evidence=[])
        else:
            base.update(question=f"question {index}", knowledge=f"knowledge {index}",
                        right_answer=f"right {index}", hallucinated_answer=f"wrong {index}")
        result.append(base)
    return result


class ToyRetriever:
    """Return one fixed toy result to cover retrieval prompt wiring."""
    def __init__(self):
        self.calls = 0

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
        self.calls += 1
        return [{"id": "toy:record", "rank": 1, "score": 1.0}]


class PilotMetaHistoryTests(unittest.TestCase):
    def test_pilot_meta_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "fake-model.gguf"
            model.write_bytes(b"fake model fixture")
            model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
            metadata = {"repo_commit": "test", "prompt_manifest_sha256": "manifest",
                        "corpus_audit_sha256": "audit", "model_sha256": model_hash,
                        "expected_model_sha256": model_hash, "python_version": "test",
                        "llama_cpp_version": "not installed", "gguf_version": "test",
                        "sklearn_version": "test", "hardware": {}, "n_ctx": 2048,
                        "cuda_version": None}
            transformer_module = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: TokenizerStub()))
            records = {"id": "toy:record", "text": "toy passage", "key": "toy passage", "source": "toy"}
            retrievers = {"tfidf": ToyRetriever(), "bm25": ToyRetriever()}
            item_rows = {dataset: make_items(dataset) for dataset in run_eval.DATASETS}
            def build_prompt(dataset, condition, item, passages=None):
                rendered = f"{dataset}|{condition}|{item['identity_sha256']}|{len(passages or [])}"
                return rendered, hashlib.sha256(rendered.encode()).hexdigest()
            patches = [
                patch.object(run_eval, "EXPECTED_MODEL_SHA256", model_hash),
                patch.object(run_eval, "model_metadata", return_value=dict(metadata)),
                patch.object(run_eval, "load_indexed_items", side_effect=lambda split, dataset: list(item_rows[dataset])),
                patch.object(run_eval, "load_retrievers", return_value=(retrievers, {"toy:record": records}, {"tfidf": 0.01, "bm25": 0.02})),
                patch.object(hr_core, "build_prompt", side_effect=build_prompt),
                patch.dict("sys.modules", {"transformers": transformer_module}),
            ]
            for item in patches:
                item.start()
                self.addCleanup(item.stop)
            out = root / "history.jsonl"
            common = dict(split="pilot", datasets=run_eval.DATASETS,
                          conditions=["C1", "C2", "C3", "C4a", "C4b", "C5a", "C5b"],
                          model_path=model, backend_name="fake", limit=2, backend=None,
                          item_loader=lambda split, dataset: list(item_rows[dataset]))
            run_eval.run_experiment(out_path=out, reverse=False, **common)
            current = Path(str(out) + ".meta.json")
            archived1 = Path(str(out) + ".meta.1.json")
            archived2 = Path(str(out) + ".meta.2.json")
            self.assertTrue(current.exists())
            self.assertFalse(archived1.exists())
            first_rows = out.read_text(encoding="utf-8").splitlines()
            first_meta = json.loads(current.read_text(encoding="utf-8"))
            self.assertGreater(first_meta["new_calls"], 0)

            second_calls = run_eval.run_experiment(out_path=out, reverse=False, **common)
            self.assertEqual(second_calls, 0)
            self.assertEqual(json.loads(current.read_text(encoding="utf-8"))["new_calls"], 0)
            self.assertTrue(archived1.exists())
            self.assertGreater(json.loads(archived1.read_text(encoding="utf-8"))["new_calls"], 0)
            self.assertEqual(len(out.read_text(encoding="utf-8").splitlines()), len(first_rows))

            self.assertEqual(run_eval.run_experiment(out_path=out, reverse=False, **common), 0)
            self.assertTrue(archived2.exists())


if __name__ == "__main__":
    unittest.main()
