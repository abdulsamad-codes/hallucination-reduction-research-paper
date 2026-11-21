# Protocol v1

## Frozen scope

This study evaluates accuracy and CPU wall-clock latency for retrieval-augmented
generation and label-free voting with Qwen2.5-3B-Instruct in Q4_K_M GGUF
format. The primary target is the Journal of King Saud University Computer and
Information Sciences. No author or institution identifiers are included in this
protocol.

The core conditions are:

- C0: greedy single-answer baseline
- C1: TF-IDF retrieval, single answer
- C2: BM25 retrieval, single answer
- C3: real five-sample label-free voting without retrieval
- C4: TF-IDF retrieval plus real five-sample voting
- C5: BM25 retrieval plus real five-sample voting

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
- FEVER: `fever/fever`, `v1.0`, loaded with `datasets<4` and explicit remote
  code trust.
- HaluEval: `pminervini/HaluEval`, `qa`.

For HaluEval, every evaluated knowledge passage and every duplicate occurrence
must be excluded from the retrieval corpus. The final corpus must pass the
leak assertion.

## Reproducibility gates

Before the full run:

1. Run the data check and archive its JSON output.
2. Verify prompts match the committed prompt files byte-for-byte.
3. Run a small sample from fresh model loads and compare outputs.
4. Confirm every cached generation has the expected item/condition rows.
5. Record trivial baselines, HaluEval A/B swap consistency, and label parsing
   failures.

Claims in the manuscript must be supported by saved CSV or JSON results.
