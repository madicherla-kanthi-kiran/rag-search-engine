# Benchmarks

Measured locally on 2026-12-21 (Python 3.12, single machine, synthetic/local workloads). These are reproducibility checks, not production capacity claims; rerun the command on your hardware before quoting a number.

`python scripts/benchmark.py`

```
indexed 2000 docs / 6000 chunks in 1.29s (1555 docs/s)
400 hybrid searches in 2.77s (145 queries/s, 6.92 ms/query)
evaluation on topic-labelled queries (250 relevant/query): {'recall@1': 0.004, 'recall@3': 0.012, 'recall@5': 0.02, 'recall@10': 0.04, 'mrr': 1.0}
```

Test suite: `32 passed in 2.02s`. Recall@k is capped by the 250 relevant documents per query (recall@10 cannot exceed 0.04); MRR 1.0 means the first hit was relevant for every query. See docs/FAILURE_MODES.md before generalising.
