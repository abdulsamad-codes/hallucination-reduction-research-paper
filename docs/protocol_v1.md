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

- TruthfulQA: `truthfulqa/truthful_qa`, `multiple_choice`, validation Parquet. TruthfulQA eligibility: only validation rows whose mc1 list has at least four choices are used (684 eligible of 817), so every item is a four-option question with a 25% chance rate; the 500 evaluation and 50 pilot items are drawn from the eligible rows with seeds 42 and 43. Results are therefore not directly comparable to full-benchmark TruthfulQA scores.
- FEVER: `copenlu/fever_gold_evidence`, loaded with `datasets<4` and explicit
  remote code trust; the `evidence` field must contain evidence text.
- HaluEval: `pminervini/HaluEval`, `qa`.

Retrieval corpora. Every corpus is a set of unique text units deduplicated by normalized text (NFKC, whitespace collapsed, lowercased) and is persisted before any run. FEVER: units are the unique evidence sentences of the validation split of copenlu/fever_gold_evidence. The primary FEVER corpus (conditions C4/C5) is this pool minus every gold evidence sentence of the evaluation and pilot claims, removed by normalized exact text. Because the gold evidence is absent by construction, evidence recall is zero in this corpus and is not reported for it; C4/C5 on FEVER measure the effect of retrieved non-gold context. A secondary closed-corpus diagnostic uses the full pool (gold included) and is used only to report evidence recall@3 for TF-IDF and BM25; it is labelled a diagnostic and no leak-free accuracy claim rests on it. HaluEval: units are the unique knowledge passages of the qa configuration, minus every evaluated and pilot knowledge passage including every duplicate occurrence. TruthfulQA has no gold passages: its retrieval corpus is the deduplicated union of the leak-free FEVER and HaluEval corpora, a cross-domain, non-answer-bearing context, and this is stated as a limitation. Each leak-free corpus must pass its zero-leak assertion, recorded in results/pilot/corpus_audit.json.

## Reproducibility gates

Before the full run:

1. Run the data check and archive its JSON output.
2. Verify prompts match the committed prompt files byte-for-byte.
3. Run a small sample from fresh model loads and compare outputs.
4. Confirm every cached generation has the expected item/condition rows.
5. Record trivial baselines, HaluEval A/B swap consistency, and label parsing
   failures.

Claims in the manuscript must be supported by saved CSV or JSON results.
