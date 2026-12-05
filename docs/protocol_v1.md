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

Retrieval corpora. Every corpus is a set of unique text units deduplicated by normalized text (NFKC, whitespace collapsed, lowercased) and is persisted before any run. FEVER: units are the unique evidence sentences of the validation split of copenlu/fever_gold_evidence. The primary FEVER corpus (conditions C4/C5) is this pool minus every gold evidence sentence of the evaluation and pilot claims, removed by normalized exact text. Because the gold evidence is absent by construction, evidence recall is zero in this corpus and is not reported for it; C4/C5 on FEVER measure the effect of retrieved non-gold context. A secondary closed-corpus diagnostic uses the full pool (gold included) and is used only to report evidence recall@3 for TF-IDF and BM25; it is labelled a diagnostic and no leak-free accuracy claim rests on it. HaluEval: units are the unique knowledge passages of the qa configuration, minus every evaluated and pilot knowledge passage including every duplicate occurrence. TruthfulQA has no gold passages: its retrieval corpus is the deduplicated union of the leak-free FEVER and HaluEval corpora, a cross-domain context with zero exact-match overlap with evaluated answers (paraphrased overlap is not excluded), and this is stated as a limitation. Each leak-free corpus must pass its zero-leak assertion, recorded in results/pilot/corpus_audit.json.

## Reproducibility gates

Before the full run:

1. Run the data check and archive its JSON output.
2. Verify prompts match the committed prompt files byte-for-byte.
3. Run a small sample from fresh model loads and compare outputs.
4. Confirm every cached generation has the expected item/condition rows.
5. Record trivial baselines, HaluEval A/B swap consistency, and label parsing
   failures.

Claims in the manuscript must be supported by saved CSV or JSON results.

## Frozen implementation details

TruthfulQA retrieval queries use only the question text, FEVER queries use only the claim text, and HaluEval queries use only the question text; answer text and options are never used as queries. TF-IDF uses `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)` and cosine similarity. BM25 uses Okapi scoring with `k1=1.5`, `b=0.75`, IDF `ln(1 + (N - n + 0.5)/(n + 0.5))`, and lowercase `re.findall(r"\w+", text.lower())` tokens without stopword removal or stemming. Both retrievers return the top three records and break score ties by lower corpus index.

Each retrieved passage is limited to 1000 characters by cutting at the last whitespace at or before character 1000, with a hard cut at 1000 if no whitespace occurs; each passage's truncated status is recorded. No other prompt content is truncated. TruthfulQA options contain the correct MC1 choice and three randomly selected incorrect choices, and an assertion requires at least three incorrect choices; the selected options are shuffled with the same RNG seeded from `sha256(f"42|{identity_sha256}|tqa")`. HaluEval answer order is randomized with an RNG seeded from `sha256(f"42|{identity_sha256}|halu")`, and the gold letter and swapped variant are recorded. FEVER `SUPPORTED` maps to `SUPPORTS` and `REFUTED` maps to `REFUTES`.

Answer parsing strips surrounding whitespace and one optional trailing period, then accepts only an exact case-sensitive canonical label (`A`–`D`, `A`/`B`, or `SUPPORTS`/`REFUTES` for the matching dataset). Five-sample voting returns a label only when at least three valid answers are identical; invalid answers count as wrong, and plurality and tie information are secondary. Each generation sample seed is `int(sha256(f"42|{identity_sha256}|{condition}|{sample_index}").hexdigest()[:8], 16)`. Prompts are rendered as one user message through the chat template embedded in the GGUF metadata, with no system message, then tokenized and passed to generation as a token list. The model context is 2048 tokens and generation uses `max_tokens=16`; the diagnostic asserts for every item and condition that prompt token count plus 16 is no more than 2048.

C0 is listed only as “legacy TF-IDF proxy, diagnostic only.” The protocol does not specify its corpus, query, vectorizer or retrieval parameters, output metric, or how it differs from the frozen TF-IDF retriever, so C0 is not implemented.

## Pilot gates

Pilot gates (fixed before the pilot is run). The pilot uses the 50 pilot items per dataset (seed 43), disjoint from evaluation. G1 integrity: every recorded rendered-prompt sha256 recomputes from the stored fields; the token round-trip assertion never fails; prompt tokens + 16 <= 2048 for every call. G2 output validity: for C1 and C2, the invalid-output rate is at most 10% (5 of 50) per dataset. G3 reproducibility: C1 greedy outputs for the first 20 items per dataset are identical (a) when the same items are run in reverse order in the same process and (b) across two fresh process loads on the same hardware; llm.reset() is called before every generation so no KV-cache prefix is reused. G4 resumability: re-running a finished pilot command makes zero new model calls and creates no duplicate rows. If any gate fails, the pilot stops, the failure is reported with the exact outputs, and no frozen prompt, rule or setting is changed silently; any change requires a documented protocol amendment, a new manifest and a pilot re-run before the protocol-v1 tag. Pilot accuracies are reported descriptively only and are never used to select prompts or conditions.

## Amendment 1 (pre-pilot)

This amendment changes no frozen value of the model, prompts, seeds, samples or conditions. It records behavior that already exists, fills documentation gaps, and adds a retrieval-time field to the result rows before any pilot is run.

1. C0 is not executed in the pilot or in the full run of protocol v1, because its definition is incomplete. It is listed for traceability only.
2. C1s is a HaluEval-only diagnostic condition: greedy direct answering with the A/B answer order swapped relative to C1. It is reported separately from C1-C6.
3. Generation latency is the wall-clock time of one create_completion call, measured per generation with perf_counter. It excludes model loading, prompt building, tokenization and retrieval. Retrieval time is recorded separately as retrieval_ms (one measurement per item and retriever, excluding index construction, which is recorded once per run in the run metadata). The end-to-end cost of an item is the sum of its generation latencies plus retrieval_ms.
4. The pilot and the full evaluation (accuracy, voting and generation-time measurements) are run on Kaggle with an NVIDIA GPU (n_gpu_layers=-1). Times from these runs are reported as GPU wall-clock times on the recorded hardware and are not described as CPU latency. CPU wall-clock latency, as stated in the study scope, is measured separately in a CPU-only latency subsample of 60 items, run on a single recorded CPU machine with n_gpu_layers=0 and measured cold and warm. The item selection and procedure of this subsample are fixed in a later amendment before it is run.
5. No stop strings are passed to generation. No warm-up generation is excluded from latency statistics in the pilot. The full-run warm-up policy is fixed after the pilot latency distribution is reviewed and is recorded in a later amendment.
6. Full-run analysis plan: accuracy is reported with 95% Wilson intervals. Paired comparisons between conditions on the same items use the exact McNemar test. P-values within each dataset are adjusted with the Holm method. Time differences are reported as paired median differences with 95% bootstrap intervals (10,000 resamples, seed 42). The list of comparisons is fixed before the full run and not changed afterwards.

## Amendment 2 (pilot attempt 1)

The first pilot attempt on Kaggle stopped at gate G1 before any generation was scored: the token round-trip assertion in LlamaCppBackend.generate failed. Diagnosis: the prompt was tokenized with special=True, but the round-trip check detokenized without special=True, which omits special tokens (for example <|im_start|>), so every chat-formatted prompt failed the check. The check is corrected to detokenize with special=True. The frozen prompt templates, the GGUF chat template, the rendered prompts, the token lists passed to the model, the model file, the seeds, the sampling parameters and the conditions are unchanged, and the prompt manifest is unchanged. A unit test with a fake tokenizer covers both behaviors. No result from the stopped attempt is used. The pilot is rerun in full on the corrected bundle.

## Amendment 3 (run environment)

This amendment changes no frozen value of the model, prompts, seeds, samples, conditions or sampling parameters. It records the software environment used for the Kaggle runs. The notebooks install llama-cpp-python 0.3.37 from the prebuilt CUDA 12.4 wheel together with the CUDA 12.4 runtime libraries, restrict every run to a single GPU (CUDA_VISIBLE_DEVICES=0), never build llama.cpp from source, and stop with an error if GPU offload is not available instead of running on CPU. The Python and package versions, the GPUs seen by the machine, the repository commit and the preloaded CUDA libraries are recorded in env.json beside each run, and the model, hardware and timing metadata are recorded in the run metadata files as before.

## Amendment 4 (pilot attempt 2)

The first pilot attempt on Kaggle (repository commit 0c8b68f6bae1c5a15885c459e7c5074c95fbb58c, one Tesla T4) passed gates G1, G2 and G4. Gate G3 was reported as FAIL although every compared output was identical (reverse order: 60 of 60 items, fresh process: 60 of 60 items, same-process reverse run: 60 of 60 items). The only failing field was same_hardware, which compared the complete nvidia-smi text, including its timestamp, temperature, memory usage and process list, and therefore differed between runs on identical hardware. The comparison is corrected to use the GPU names, the driver version, the CUDA version, the CPU model name and the CPU count. In addition, a repeated invocation with the same output path no longer overwrites the metadata file of the earlier invocation; that file is kept under a numbered name. The frozen prompt templates, the GGUF chat template, the rendered prompts, the token lists, the model file, the seeds, the sampling parameters, the conditions and the gate thresholds are unchanged. No result of the first pilot attempt is used for any analysis or selection. The pilot is rerun in full on the corrected bundle.

## Amendment 5 (pilot result and freeze)

The second pilot attempt on Kaggle (repository commit 5b647d1418817b5a210b2312aba1be21640fc71e, one Tesla T4, llama-cpp-python 0.3.37) passed gates G1, G2, G3 and G4. It made 2950 model calls in 7.5 minutes. All 2950 raw outputs, rendered-prompt hashes and retrieved passage lists were identical to those of the first attempt, which was run in a separate session. Pilot accuracies are descriptive only and are not used to select prompts, conditions or settings. This amendment changes no frozen value of the model, prompts, seeds, samples, conditions, sampling parameters or gate thresholds.

1. Warm-up policy. In the pilot only the first generation after the model was loaded was slower than the others (365 ms against a median of 129 ms). In the full evaluation the first 5 generations after each model load (that is, of each dataset run, which is a separate process) are flagged as warm-up and are excluded from all time statistics. They stay in the raw result files and in the accuracy analysis, and a sensitivity analysis of the time statistics that includes them is reported.
2. Confirmatory comparisons. For each dataset the following paired comparisons on the same items are fixed: C4a vs C1; C4b vs C1; C4a vs C4b; C3 vs C1; C3 vs C2; C5a vs C4a; C5b vs C4b; C5a vs C5b. For HaluEval two more are fixed: C6 vs C1 and C1s vs C1. Accuracy differences use the exact McNemar test with the Holm adjustment within each dataset (8 comparisons, 10 for HaluEval); time differences use paired median differences with bootstrap intervals as in Amendment 1. These descriptive quantities are reported without tests: invalid-output rates, no-majority rates, plurality accuracy, help and harm counts, FEVER evidence recall at 3 on the closed pool, and the HaluEval swap consistency. No other comparison is reported as confirmatory.
3. C0 is not executed, as stated in Amendment 1, and is reported as an omission together with its reason.
4. The full evaluation runs the eval split (500 items per dataset) with kaggle/full_notebook.ipynb at the commit tagged protocol-v1, on the pinned environment of Amendment 3 and one GPU, in three separate processes (one per dataset). The CPU latency subsample is fixed in a separate amendment before it is run.
5. The tag protocol-v1 marks the commit that contains this amendment. After the tag no frozen item is changed without a new amendment.

## Amendment 6 (CPU latency subsample)

This amendment fixes the procedure of the CPU latency measurement announced in Amendment 2. It changes no frozen value of the model, prompts, seeds, samples, conditions or sampling parameters, and it is written before the measurement is run.

1. The subsample consists of the first 20 items of the eval split of each dataset, in the order of data/eval_indices.json (60 items in total).
2. The conditions measured are C1, C3, C4a, C4b, C5a and C5b, with the same prompts, retrievers, sampling parameters, seeds and answer parsing as in the full evaluation. The same runner (codes/run_eval.py) is used with n_gpu_layers=0.
3. The measurement runs in a Kaggle notebook session without accelerator. The number of threads equals the number of logical CPUs of the session. The notebook stops if a GPU is visible. The CPU model, the number of CPUs, the memory, the package versions and the repository commit are recorded in env.json.
4. Each dataset is run in a separate process. The first 5 generations of each process are flagged as warm-up and are excluded from the main time statistics (Amendment 5). Cold start is reported separately as the model load time, measured in a fresh process, and the latency of the first generation after load.
5. Times are reported per item (end-to-end, as defined in Amendment 1) as medians with 95% bootstrap intervals, and as paired median differences for the comparisons of Amendment 5 that involve these conditions. Accuracy is not analysed on this subsample.
6. The CPU measurement is descriptive. It does not replace the GPU times of the full evaluation.

## Amendment 7 (CPU latency library version)

This amendment changes no frozen value of the model, prompts, seeds, samples, conditions or sampling parameters. The prebuilt CPU wheels of llama-cpp-python are not published for version 0.3.37, the version used for the GPU runs. The CPU latency measurement of Amendment 6 therefore uses llama-cpp-python 0.3.38, installed from the prebuilt CPU wheel index, with the other packages, the model file, the prompts, the seeds and the runner unchanged. The library version is recorded in env.json. The CPU run is a timing measurement only: no accuracy claim is based on it, and its answers are compared with those of the GPU run on the same items as a consistency check.

## Amendment 8 (exploratory random-passage control, added after the main results)

This amendment adds one exploratory condition after the full evaluation of protocol v1 was completed and analysed. It changes no frozen value of the model, prompts, seeds, samples, conditions or sampling parameters of the confirmatory evaluation, and no result of that evaluation is altered.

1. Motivation. In the full evaluation, retrieval from a general corpus improved TruthfulQA accuracy although the corpus contains no passage written for TruthfulQA. The control asks whether this gain depends on the relevance of the retrieved passages or only on the presence of context.
2. Condition C4r. One greedy sample (temperature 0, top_p 1, top_k 1) with the retrieval prompt template of the dataset (the template of C4a), in which the three passages are drawn uniformly at random without replacement from the corpus that the retrievers use for that dataset (truthfulqa_general, fever_leakfree, halueval_leakfree), without using the question. For one item the draw is random.Random(int(sha256(f"{SEED}|{identity_sha256}|C4r").hexdigest()[:16], 16)).sample(range(N), 3) over the corpus records in file order, with SEED = 42 and N the number of corpus records. Passage truncation, prompt rendering, parsing and scoring are those of C4a. C4r is never part of the default conditions of the runner.
3. C4r runs on the 500 eval items of each dataset in the Kaggle GPU setting of Amendment 3.
4. Three comparisons are defined, in one exploratory family per dataset with the Holm adjustment: C4r vs C1, C4a vs C4r and C4b vs C4r. The values of C1, C4a and C4b are those of the full evaluation. The family is reported as exploratory and is never combined with the confirmatory family of Amendment 5.
5. A read-only diagnostic (codes/check_tfidf_hosts.py) recomputes the TF-IDF top-3 lists on the local machine for the eval items and compares them with the lists saved in the raw result files of the full evaluation, and it counts the terms that tie at the max_features cut-off of the TF-IDF vocabulary. It runs no model and changes no result.
6. Because the control and the diagnostic were defined after the main results were seen, they are reported as post hoc in the paper.

## Amendment 9 (TF-IDF tie-order robustness, added after the main results)

This amendment adds two exploratory conditions and extends the exploratory family of Amendment 8. It changes no frozen value of the confirmatory evaluation and no result of it.

1. Finding. The TF-IDF retrieval of the frozen design keeps the 20000 terms with the largest total counts (max_features). The read-only diagnostic of Amendment 8 showed that many terms tie at the cut-off count (for the TruthfulQA corpus 3370 terms tie and 1702 of them are kept), so the selected vocabulary depends on how the sort inside scikit-learn breaks ties, and this order can differ between machines. On the local machine the saved TF-IDF top-3 lists of the full evaluation were reproduced exactly (same passages in the same order) for 72.0% of the TruthfulQA items, 98.6% of the FEVER items and 70.0% of the HaluEval items (500 eval items each). In the CPU latency run, which used a different host, the BM25 lists were identical to those of the full evaluation for all 60 items, and the TF-IDF lists differed for 9 of the 40 TruthfulQA and HaluEval items.
2. Conditions. C4ta and C4td are greedy conditions like C4a, with the same retrieval prompt template, top-3 passages, truncation, sampling parameters, parsing and scoring, and with TF-IDF vectors identical in every parameter to those of C4a (word 1-2 grams, sublinear tf, cosine similarity), except that the 20000 terms are chosen by total count with ties broken by ascending alphabetical order of the term (C4ta) or by descending alphabetical order (C4td). Neither is part of the default conditions of the runner.
3. The conditions run on the 500 eval items of each dataset in the Kaggle GPU setting of Amendment 3, together with C4r of Amendment 8.
4. The exploratory family of each dataset, with the Holm adjustment within the family, contains six comparisons: C4r vs C1, C4a vs C4r, C4b vs C4r, C4ta vs C4a, C4td vs C4a and C4ta vs C4td. This replaces the three comparisons listed in Amendment 8. The family is never combined with the confirmatory family of Amendment 5. The accuracies of C4a, C4ta and C4td are also reported side by side as the sensitivity of the TF-IDF results to the tie order.
5. Because these conditions were defined after the main results were seen, they are reported as post hoc in the paper.

## Amendment 10 (exploratory template-wording control, added after the main and exploratory results)

This amendment adds one exploratory condition after the full evaluation and the exploratory runs of Amendments 8 and 9 were completed and analysed. It changes no frozen value of the confirmatory evaluation and no result of it.

1. Motivation. In the control of Amendment 8, passages drawn at random from the corpus (C4r) gave TruthfulQA accuracy at least as high as retrieved passages. The retrieval prompt template differs from the direct template by an extra instruction sentence and a passage block, so the difference between C4r and C1 can come from the passage content, the presence of a passage block, or the instruction wording. This control removes the passage content and keeps the template.
2. Condition C4e. One greedy sample (temperature 0, top_p 1, top_k 1) with the retrieval prompt template of the dataset (the template of C4a), in which each of the three passage slots is filled with the fixed string "(no passage)". No retrieval is performed and no corpus is used. Prompt rendering, parsing and scoring are those of C4a. C4e is never part of the default conditions of the runner.
3. C4e runs on the 500 eval items of each dataset in the Kaggle GPU setting of Amendment 3, in three separate processes.
4. Three comparisons form one exploratory family per dataset with the Holm adjustment: C4e vs C1, C4r vs C4e and C4a vs C4e. This family is separate from the families of Amendments 5, 8 and 9 and is never combined with them.
5. Because the condition was defined after the main results were seen, it is reported as post hoc in the paper.

## Amendment 11 (exploratory robustness and scope extensions, added after the main results)

This amendment adds exploratory conditions defined after the full evaluation and Amendments 8-10 were complete. It changes no frozen value of the confirmatory evaluation. Every result below is reported as post hoc, and each family below is separate and never combined with earlier families.
1. Gold-included corpora (greedy, T 0, top_p 1, top_k 1, retrieval template of C4a, top-3, 1000-character cut). Conditions C4ag (TF-IDF) and C4bg (BM25). TF-IDF uses a deterministic vocabulary: when terms tie at the max_features cutoff, ties are broken by ascending term order (same as C4ta). Corpora: FEVER = fever_closed_pool; HaluEval = halueval_leakfree plus the normalized knowledge passages of the 500 eval items (deduplicated); TruthfulQA = truthfulqa_general plus the normalized best_answer text of the 500 eval items (deduplicated). Each row records whether the gold item (FEVER: any gold evidence sentence; HaluEval: the knowledge passage; TruthfulQA: the best answer) is in the top 3 (comparison on normalized text before truncation). Family per dataset (Holm): C4ag vs C1, C4bg vs C1, C4ag vs C4a, C4bg vs C4b. Descriptive: accuracy split by gold-in-top-3.
2. Voting robustness (no retrieval unless stated). C3r1 and C3r2: identical to C3 (five samples, T 0.7, top_p 0.9, top_k 40, strict vote) under new condition names, which give new per-sample seeds. C3t1: as C3 with T 1.0. C3kv: as C3 but without resetting the model state between the five samples of one item (the prompt prefix is reused); the state is reset between items. C5bkv: as C5b with the same reuse. Time and agreement with C3 / C5b outputs are reported. Descriptive: accuracy range over C3, C3r1, C3r2; accuracy by agreement level (5/5, 4/5, 3/5).
3. Chain of thought. Template = the direct template of the dataset plus one extra sentence before the answer line: "Think step by step in at most three short sentences, then end with a final line of the form 'Final answer: <label>'." max_tokens 192. Parser: text after the LAST occurrence of "Final answer:" trimmed, one optional trailing period removed, exact valid label required; otherwise invalid and wrong. C1cot: greedy. C3cot: five samples T 0.7, top_p 0.9, top_k 40, strict vote (>=3 of 5 identical valid labels). Family per dataset (Holm): C1cot vs C1, C3cot vs C1cot, C3cot vs C3.
4. Second model: Qwen2.5-7B-Instruct, Q4_K_M, single-file GGUF. Conditions C1, C3, C4ta, C4b, C5b with the frozen settings of the main run. Results in a separate directory and a separate model SHA-256 in the manifest; never pooled with Qwen2.5-3B results. Descriptive comparison only.
5. Timing check of BM25 implementations: our implementation versus rank_bm25 (BM25Okapi) on the leak-free corpora, 500 queries per dataset, median ms per query and top-3 overlap with ours; run inside a Kaggle notebook cell.
6. Deterministic TF-IDF check: recompute the saved C4ta and C4td top-3 lists locally and report the exact-match rate.
