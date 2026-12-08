"""Exercise the llama-cpp reset adapter without loading a model."""
import unittest

from codes.hr_core import LlamaCppBackend


class FakeLlama:
    def __init__(self):
        self.reset_calls = 0
        self.generate_reset_values = []

    def reset(self):
        self.reset_calls += 1

    def tokenize(self, text, add_bos=False, special=True):
        return [1]

    def detokenize(self, tokens, special=True):
        return b"prompt"

    def generate(self, tokens, reset=True, **kwargs):
        self.generate_reset_values.append(reset)
        return iter([2])

    def create_completion(self, prompt, max_tokens, seed, temperature, top_p, top_k):
        list(self.generate(prompt, top_k=top_k, top_p=top_p, temp=temperature))
        return {"choices": [{"text": "A"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


class LlamaResetApiTests(unittest.TestCase):
    def test_completion_uses_pinned_api_and_respects_generation_reset_flag(self):
        backend = LlamaCppBackend.__new__(LlamaCppBackend)
        backend.llm = FakeLlama()
        backend.generate("prompt", 0.0, 1.0, 1, 16, 1)
        self.assertEqual(backend.llm.reset_calls, 1)
        self.assertEqual(backend.llm.generate_reset_values, [True])
        backend.generate("prompt", 0.7, 0.9, 40, 16, 2, clear_cache_before=False)
        self.assertEqual(backend.llm.reset_calls, 1)
        self.assertEqual(backend.llm.generate_reset_values, [True, True])
        self.assertEqual(backend.llm.generate.__func__, FakeLlama.generate)


if __name__ == "__main__":
    unittest.main()
