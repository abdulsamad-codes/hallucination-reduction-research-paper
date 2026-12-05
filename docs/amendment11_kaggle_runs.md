# Amendment 11 Kaggle runs

Run the notebooks in this order on Kaggle with a **T4 GPU**, **Internet On**, and **persistent session / saved version output enabled**. Upload the pushed repository bundle as a Kaggle input. The setup cells reuse the study's pinned `llama-cpp-python==0.3.37` CUDA 12.4 wheel and verify the frozen model SHA-256 before runs.

1. `kaggle/s1_gold_pools.ipynb` — build gold-included corpora, run C4ag/C4bg, compare BM25 timings, then archive as `/kaggle/working/s1_gold_pools.zip`. Expected time: about 30 minutes on one T4.
2. `kaggle/s2_voting.ipynb` — C3r1/C3r2/C3t1/C3kv/C5bkv, dataset by dataset; archive `/kaggle/working/s2_voting.zip`. Expected time: about 30 minutes on one T4.
3. `kaggle/s3_cot.ipynb` — set `DATASET` to each of `truthfulqa`, `fever`, and `halueval`, run once per dataset; archives are `/kaggle/working/s3_cot_truthfulqa.zip`, `/kaggle/working/s3_cot_fever.zip`, and `/kaggle/working/s3_cot_halueval.zip`. Expected time: about 2 hours per dataset.

Each notebook has a three-item sanity run before its full generation cells. Inspect the printed raw answer before continuing. Full-run JSONL files are retained and the runner skips finished rows on rerun; keep the same `/kaggle/working` session to resume. The S3 sanity file is separate from the two resumable condition files.

S1's optional determinism check reads these private Kaggle input files from `EXPLORATORY_RAW_DIR` (default `/kaggle/input/hr-exploratory-raw`): `raw_truthfulqa.jsonl`, `raw_fever.jsonl`, and `raw_halueval.jsonl`. If they are absent, only that check is skipped; S1 continues. The exact input SHA-256 values are written to `tfidf_determinism.json` when the check runs.
