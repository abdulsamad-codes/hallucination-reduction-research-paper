# Accuracy–Latency Trade-offs of Retrieval and Label-Free Voting

This private repository contains the reproducibility materials for an empirical
evaluation of retrieval and strict label-free voting with a small open language
model. It is intentionally anonymized for double-anonymous review.

## Frozen model reference

- Model: `Qwen2.5-3B-Instruct`
- Hugging Face repository: `Qwen/Qwen2.5-3B-Instruct-GGUF`
- File: `qwen2.5-3b-instruct-q4_k_m.gguf`
- File SHA-256/LFS OID: `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`

The model file is not included in this repository. Set the local path in
`configs/model_config.example.json` on the execution machine.

## Repository contents

- `codes/`: executable data checks and experiment utilities
- `configs/`: non-secret configuration examples
- `docs/protocol_v1.md`: frozen protocol
- `experiment_decisions.json`: experiment and model decisions
- `prompts/`: prompt artifacts, to be frozen before the evaluation run

Raw data, model files, logs, drafts, credentials, and tokens are excluded by
`.gitignore`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python codes\data_check.py
```

The data check must pass before any downstream evaluation. It writes its
summary under `results/pilot/`, which is not committed until the result is
reviewed.
