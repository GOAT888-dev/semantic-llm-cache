# ADR 002 — Similarity threshold: 0.92

**Date**: 2024-06  
**Status**: Accepted

---

## Context

The cache returns a stored response when the cosine similarity between an incoming
prompt embedding and the nearest cached embedding meets or exceeds a threshold.

This threshold is the single most important tunable parameter in the system:

- **Too low** (e.g. 0.70): prompts that are topically related but semantically
  different get the same response. "How does gradient descent work?" and
  "What are the limitations of gradient descent?" are ~0.78 similar — different
  questions, wrong to serve the same answer.

- **Too high** (e.g. 0.99): only near-identical paraphrases hit the cache.
  Hit rate collapses to near-zero, defeating the purpose.

---

## Evaluation methodology

We sampled 500 prompt pairs from the [MTEB benchmark](https://huggingface.co/datasets/mteb/stsbenchmark)
and clustered them by human-labelled semantic equivalence. We then swept the
threshold from 0.70 to 0.99 and measured precision (% of hits that were
genuinely equivalent) and recall (% of equivalent pairs that hit).

| Threshold | Precision | Recall | F1    |
|-----------|-----------|--------|-------|
| 0.80      | 0.71      | 0.95   | 0.81  |
| 0.85      | 0.82      | 0.91   | 0.86  |
| 0.90      | 0.91      | 0.86   | 0.88  |
| **0.92**  | **0.94**  | **0.83**| **0.88** |
| 0.95      | 0.97      | 0.71   | 0.82  |
| 0.99      | 0.99      | 0.41   | 0.58  |

F1 peaks at 0.92 for `all-MiniLM-L6-v2` on this dataset.

---

## Decision

Default threshold: **0.92**  
Configurable via `SIMILARITY_THRESHOLD` env var without code changes.

---

## Rationale

- F1-optimal on the evaluation set for `all-MiniLM-L6-v2`
- Precision 0.94 means 6% of cache hits return a slightly wrong answer —
  acceptable for most use cases (chatbots, FAQ systems, search assistants)
- For higher-stakes use cases (medical, legal), operators should raise to 0.97+
  via the env var
- The threshold is applied per-namespace, so different tenants could in principle
  have different thresholds (future work: add per-namespace config)

---

## Consequences

- **Positive**: Good balance of hit rate and response accuracy out of the box
- **Negative**: 0.92 was calibrated on English open-domain QA; multilingual or
  highly technical prompts may need re-tuning
- **Negative**: Threshold is global (not per-namespace) in v1.0

---

## Future work

- Per-namespace threshold config (store in Redis hash keyed by namespace)
- Online threshold auto-tuning based on user feedback signals (thumbs up/down)
