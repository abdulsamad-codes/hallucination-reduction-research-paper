# Kaggle run guide

Use one Kaggle T4 GPU, Internet On, and a persistent session. Build `dist/hr_repo.zip` from the latest pushed commit, place that exact file in a private Kaggle dataset, and attach it to each notebook as input. The setup pins `llama-cpp-python==0.3.37` with CUDA 12.4 and runs the repository tests before generation.

## Run order and outputs

1. `kaggle/s1_gold_pools.ipynb` — about 30 minutes on one T4. Run the sanity cell before continuing. It writes `s1_gold_pools.zip`, three 1,000-row raw files (500 C4ag + 500 C4bg per dataset), a three-row TruthfulQA sanity file, corpus hashes, timing JSON, and determinism status.
2. `kaggle/s2_voting.ipynb` — about 30 minutes on one T4. It writes `s2_voting.zip`. Each `raw_<dataset>_eval.jsonl` must contain exactly 2,500 rows for each of C3r1, C3r2, C3t1, C3kv, and C5bkv (12,500 rows per dataset), plus a separate 15-row sanity file. A final table fails the notebook if any condition is absent or has the wrong count. To resume, attach the prior `s2_voting.zip` as another input or keep the existing persistent session; the setup restores extracted or zipped raw files before running.
3. `kaggle/s3_cot.ipynb` — about two hours per dataset on one T4. Run once each for truthfulqa, fever, and halueval using the dataset dropdown; no code edit is needed. Outputs are `s3_cot_truthfulqa.zip`, `s3_cot_fever.zip`, and `s3_cot_halueval.zip`. Each has 500 C1cot rows, 2,500 C3cot rows, and a separate three-row sanity file. For a new session, attach the prior dataset-specific zip to resume.
4. `kaggle/s4_model2.ipynb` — Qwen2.5-7B-Instruct Q4_K_M extension. The notebook downloads one GGUF file from `lmstudio-community/Qwen2.5-7B-Instruct-GGUF`, records the resolved source revision and computed SHA-256, and keeps all artifacts in `results_model2/` / `results_model2.zip`. Per dataset, expected default-condition totals are 9,500 rows for TruthfulQA and FEVER, and 10,500 for HaluEval. Runtime on a T4 is not measured; plan for several hours. This notebook has not been run on Kaggle.

## Inputs and resume

- Every notebook needs the private code-package dataset containing `hr_repo.zip`.
- S1 determinism is optional. Attach the exploratory raw outputs as a private Kaggle input; the cell first uses the `EXPLORATORY_RAW_DIR` environment variable, then searches `/kaggle/input/**/raw_truthfulqa.jsonl`. The selected folder must also contain `raw_fever.jsonl` and `raw_halueval.jsonl`. If not, the cell prints `skipped: <reason>` and the final S1 summary repeats that status; it is not reported as a pass.
- S2, S3, and S4 can resume in the same persistent session. For a new session, attach the previous output zip (S2: `s2_voting.zip`; S3: the selected `s3_cot_<dataset>.zip`; S4: `results_model2.zip`). S4 refuses a resume archive whose recorded model SHA-256 differs from the newly downloaded model.
- Inspect the three-item sanity output before running the long cells. If a guard fails or a cell raises, stop and copy that cell’s complete output and traceback.
