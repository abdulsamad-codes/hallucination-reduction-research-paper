# Protocol v1

## Frozen scope

This study evaluates accuracy and CPU wall-clock latency for retrieval-augmented
generation and label-free voting with Qwen2.5-3B-Instruct in Q4_K_M GGUF
format. The primary target is the Journal of King Saud University Computer and
Information Sciences. No author or institution identifiers are included in this
protocol.

The core conditions are:

- C0: legacy TF-IDF proxy, diagnostic only
- C1: greedy baseline
- C2: single sample at temperature 0.7
- C3: strict five-sample label-free voting
- C4a: TF-IDF retrieval, single sample
- C4b: BM25 retrieval, single sample
- C5a: TF-IDF retrieval plus strict voting
- C5b: BM25 retrieval plus strict voting
- C6: HaluEval oracle-context control

Each dataset contributes 500 fixed items selected with seed 42. The final
protocol must save the exact prompt files, tokenizer chat-template output,
model-file hash, split checksums, software versions, and complete generation
logs before the full run.

## Decision rules

Voting requires at least three of five identical valid canonical answers.
Invalid answers and ties count as incorrect. Plurality without the strict
threshold is secondary only.

Primary accuracy uses exact canonical-label matching. Report confidence
intervals and paired tests. Report CPU wall-clock latency using the same
hardware and timing boundaries for every condition.

## Dataset checks

The data-check script must print each dataset's repository, configuration,
splits, row count, and columns before sampling. The current verified sources
are:

- TruthfulQA: `truthfulqa/truthful_qa`, `multiple_choice`, validation Parquet.
- FEVER: `copenlu/fever_gold_evidence`, loaded with `datasets<4` and explicit
  remote code trust; the `evidence` field must contain evidence text.
- HaluEval: `pminervini/HaluEval`, `qa`.

For FEVER, gold evidence text must be removed from the retrieval corpus before
retrieval evaluation, and evidence recall@3 must be computed from the text
field. For HaluEval, every evaluated knowledge passage and every duplicate
occurrence must be excluded from the retrieval corpus. The final corpus must
pass the leak assertion.

## Reproducibility gates

Before the full run:

1. Run the data check and archive its JSON output.
2. Verify prompts match the committed prompt files byte-for-byte.
3. Run a small sample from fresh model loads and compare outputs.
4. Confirm every cached generation has the expected item/condition rows.
5. Record trivial baselines, HaluEval A/B swap consistency, and label parsing
   failures.

Claims in the manuscript must be supported by saved CSV or JSON results.
