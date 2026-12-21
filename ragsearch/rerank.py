"""Post-retrieval reranking: diversification, dedupe, thresholds.

Hybrid retrieval returns the *most relevant* chunks, which are often
near-duplicates of each other (overlapping windows of one document).
For a reader -- or a downstream answer generator with a fixed context
budget -- five copies of the same paragraph waste four slots. This
module provides the standard fixes, operating purely on ``Hit``
objects so they compose with any fusion strategy:

* ``mmr_rerank`` -- Maximal Marginal Relevance: greedily pick the hit
  maximising ``lambda * relevance - (1 - lambda) * similarity`` to
  what is already selected. Similarity is token-set Jaccard over the
  chunk text, which is exactly the redundancy overlapping chunks have.
* ``dedupe_by_document`` -- keep only the best chunk per document.
* ``filter_by_score`` -- drop hits below a relevance floor, so weak
  matches are reported as "no good result" instead of noise.
"""
from __future__ import annotations

from .core import Hit, tokenize

__all__ = ["dedupe_by_document", "filter_by_score", "mmr_rerank"]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def mmr_rerank(hits: list[Hit], k: int | None = None,
               lambda_: float = 0.7) -> list[Hit]:
    """Reorder hits balancing relevance against redundancy.

    ``lambda_=1`` keeps pure relevance order; ``lambda_=0`` maximises
    diversity. Relevance is min-max normalised within the candidate
    set so the trade-off is scale-free across fusion strategies.
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must be between 0 and 1")
    if k is not None and k < 1:
        raise ValueError("k must be at least 1")
    if not hits:
        return []
    limit = len(hits) if k is None else min(k, len(hits))
    scores = [h.score for h in hits]
    low, high = min(scores), max(scores)
    span = high - low
    relevance = [1.0 if span == 0 else (s - low) / span for s in scores]
    token_sets = [set(tokenize(h.text)) for h in hits]

    selected: list[int] = []
    remaining = set(range(len(hits)))
    while remaining and len(selected) < limit:
        best_idx, best_value = None, None
        for idx in remaining:
            redundancy = max(
                (_jaccard(token_sets[idx], token_sets[s]) for s in selected),
                default=0.0,
            )
            value = lambda_ * relevance[idx] - (1.0 - lambda_) * redundancy
            if best_value is None or value > best_value:
                best_idx, best_value = idx, value
        selected.append(best_idx)
        remaining.remove(best_idx)
    return [hits[i] for i in selected]


def dedupe_by_document(hits: list[Hit], k: int | None = None) -> list[Hit]:
    """Keep the highest-ranked chunk per document, preserving order."""
    seen: set[str] = set()
    result: list[Hit] = []
    for hit in hits:
        if hit.doc_id in seen:
            continue
        seen.add(hit.doc_id)
        result.append(hit)
        if k is not None and len(result) >= k:
            break
    return result


def filter_by_score(hits: list[Hit], min_score: float) -> list[Hit]:
    """Drop hits scoring below ``min_score`` (order preserved)."""
    return [h for h in hits if h.score >= min_score]
