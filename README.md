# Accuracy–Latency Trade-offs of Retrieval and Label-Free Voting for a 3B Open Language Model

Authors: Abdul Samad, Abdul Haseeb, Ali Haider

This repository contains the protocol, code, notebooks, tests, and evaluation evidence for comparing TF-IDF and BM25 retrieval and label-free self-consistency voting with Qwen2.5-3B-Instruct Q4_K_M on TruthfulQA, FEVER, and HaluEval.

## Model and runtime

- Model: Qwen2.5-3B-Instruct, Q4_K_M GGUF.
- Model SHA-256: `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
- Main Kaggle evaluation hardware: one Tesla T4.
- The model file is not included; its original licence applies.
- Kaggle runtime setup pins `llama-cpp-python==0.3.37` with CUDA 12.4.

## Repository folders

- `.git/`: local version-control metadata; not part of a deposit.
- `.pytest_cache/`: generated test cache; not part of a deposit.
- `.venv/`: local Python environment; not part of a deposit.
- `codes/`: evaluation, corpus construction, analysis, verification, and bundle utilities.
- `configs/`: example model configuration; set the local model path on the execution machine.
- `data/`: frozen evaluation and pilot indices plus local data/corpus inputs and generated corpora.
- `dist/`: locally generated packages, run archives, and deposit archives; not committed.
- `docs/`: frozen protocol and the Kaggle run guide; `docs/versions/` is excluded from the deposit.
- `kaggle/`: Kaggle notebooks for pilot, full, control, CPU, and Amendment 11 runs.
- `logs/`: local helper scripts and run logs; not part of a deposit.
- `models/`: local model files; not included in the repository or deposit.
- `notes/`: project notes; currently empty.
- `prompts/`: frozen prompt templates, manifest, and rendered examples.
- `results/`: run metadata, manifests, analysis tables, and local raw outputs. Raw JSONL files and ZIPs are excluded from Git and selected raw evidence is added to the deposit separately.
- `tests/`: unit, integration, notebook, and verification tests.

## Reproduction order

1. Read `docs/protocol_v1.md` and `experiment_decisions.json`; use them as the design authority.
2. Create the local Python environment from `requirements.txt`, configure the model path in `configs/model_config.example.json`, and run `python codes/data_check.py`.
3. Build or verify the corpora with `python codes/build_corpora.py`; complete the 50-item pilot before the 500-item evaluation, following the protocol.
4. Run `kaggle/full_notebook.ipynb` on one Tesla T4 for the confirmatory evaluation. Follow `docs/amendment11_kaggle_runs.md` for the post hoc S1, S2, S3, and S4 notebook sequence and required inputs.
5. Recompute tables with `codes/analyze_results.py` and run `codes/verify_independent.py` against the saved raw results.

## Recorded run source commits

The commit IDs below are read from each run's metadata. Short IDs are shown for readability.

| Run | Metadata source commit |
|---|---|
| Pilot attempt 1 | `0c8b68f` |
| Pilot attempt 2 | `5b647d1` |
| Confirmatory full evaluation (3B) | `05fb5e6` |
| Exploratory retrieval run | `579f962` |
| CPU latency run | `b7c4860` |
| C4e control run | `7342ea8` |
| S1 gold-pool run | `9917e7a` |
| S2 voting clean run | `518b150` |
| S2 KV-reuse rerun | `bcabd22` |
| S3 TruthfulQA run 1 | `518b150` |
| S3 TruthfulQA run 2, FEVER, and HaluEval runs | `8f770b6` |
| S4 7B FEVER and HaluEval runs | `2c0ecdd` |
| S4 7B TruthfulQA run | `bd9ad17` |

## Data and licensing

The MIT licence covers the code in this repository only. TruthfulQA, FEVER, HaluEval, and Qwen model files retain their original licences and are not relicensed by this repository.
