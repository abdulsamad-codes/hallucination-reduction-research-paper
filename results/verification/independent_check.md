# Independent verification

Status: PASS
Manifest errors: 0
Failures: 0

## Run coverage
- {"conditions": ["C1", "C1s", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6"], "datasets": ["fever", "halueval", "truthfulqa"], "rows": 29500, "run": "results/full"}
- {"conditions": ["C4r", "C4ta", "C4td"], "datasets": ["fever", "halueval", "truthfulqa"], "rows": 4500, "run": "results/exploratory"}
- {"conditions": ["C1", "C3", "C4a", "C4b", "C5a", "C5b"], "datasets": ["fever", "halueval", "truthfulqa"], "rows": 1080, "run": "results/cpu"}
- {"conditions": ["C1", "C1s", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6"], "datasets": ["fever", "halueval", "truthfulqa"], "rows": 3130, "run": "results/pilot/attempt1"}
- {"conditions": ["C1", "C1s", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6"], "datasets": ["fever", "halueval", "truthfulqa"], "rows": 3130, "run": "results/pilot/attempt2"}
- {"conditions": ["C4e"], "datasets": ["fever", "halueval", "truthfulqa"], "rows": 1500, "run": "results/control"}
- {"conditions": ["C1", "C1s", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6"], "items": 150, "pilot_summary": "results/pilot/attempt1", "rows": 3130}
- {"conditions": ["C1", "C1s", "C2", "C3", "C4a", "C4b", "C5a", "C5b", "C6"], "items": 150, "pilot_summary": "results/pilot/attempt2", "rows": 3130}
- {"field_comparison": {"raw_output": {"different": 0, "same": 2950}, "rendered_prompt_sha256": {"different": 0, "same": 2950}, "retrieved_ids": {"different": 0, "same": 2950}, "seed": {"different": 0, "same": 2950}}, "overlapping_keys": 2950, "pilot_comparison": "attempt1 vs attempt2"}
