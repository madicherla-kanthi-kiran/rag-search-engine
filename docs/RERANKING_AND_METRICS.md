# Reranking and extended metrics

## Reranking (`ragsearch/rerank.py`)

Hybrid retrieval returns the most relevant chunks, which are often
near-duplicates (overlapping windows of one document). Post-retrieval
helpers, composable with either fusion strategy:

- `mmr_rerank(hits, k, lambda_=0.7)` — Maximal Marginal Relevance:
  greedily maximise `lambda * relevance - (1 - lambda) * similarity`
  to already-selected hits (token-set Jaccard). `lambda_=1` is pure
  relevance order; lower values diversify the context window.
- `dedupe_by_document(hits, k)` — best chunk per document only.
- `filter_by_score(hits, min_score)` — relevance floor, so weak
  matches surface as "no good result" instead of noise.

## Metrics (`ragsearch/metrics.py`)

`core.evaluate` reports recall@k and MRR. `evaluate_extended` adds
mean precision@k, NDCG@k (binary gains; `ndcg_at_k` itself accepts
graded relevance) and MAP, deduping chunk hits to document level the
same way, so numbers stay comparable. Precision divides by k, and
average precision divides by the total relevant count — short or
incomplete result lists are penalised, not flattered.

## Measured locally

MMR reranking 20 candidate hits down to 5: ~0.52 ms/call on the
development machine. See `examples/rerank_demo.py`.
