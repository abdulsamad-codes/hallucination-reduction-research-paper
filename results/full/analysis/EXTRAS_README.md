# Descriptive extras

These tables add descriptive summaries without changing the frozen evaluation.

- `vote_agreement.csv`: one row per dataset and C3/C5 condition. `top_count_0` through `top_count_5` count items by the largest number of identical valid labels among five samples. `share_unanimous` is the 5/5 share; `invalid_samples` counts samples rejected by the strict parser.
- `letter_distribution.csv`: gold and strictly parsed predicted-label counts for sample index 0 in C1, C4a, C4b, C4r, and C6 where present. `None` denotes invalid output.
- `cpu_gpu_consistency.csv`: CPU rows matched to full GPU rows by dataset, condition, item identity hash, and sample index. Equality counts compare raw output, rendered-prompt digest, and retrieved passage IDs only.
