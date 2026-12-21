# Roadmap

Hybrid TF-IDF + dense vector search with reciprocal rank fusion and
labelled-query evaluation (recall@k, MRR). 32 tests, CI on GitHub Actions.

## Now
- Keep the exact flat-scan path as the correctness reference.
- Sparse TF-IDF storage and an optional approximate dense index (issue #1).

## Next
- Pluggable embedding model behind the existing `embed()` seam, evaluated
  against hashed embeddings on the same labelled queries.
- Incremental indexing so new documents do not need a full rebuild.

## Later
- Query understanding (synonyms, spelling correction) measured by recall,
  not added on faith.
- A small hosted demo corpus with published evaluation results.

## Not planned
- Replacing the readable pure-Python core with a framework; clarity is
  the point of this project.
