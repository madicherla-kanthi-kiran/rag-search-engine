"""Ranking metrics beyond recall: precision@k, NDCG@k, MAP.

``core.evaluate`` reports recall@k and MRR. Those answer "did we find
the relevant documents, and how soon did the first one appear?" They
do not answer "how clean is the top of the ranking?" (precision) or
"are the *best* documents ranked highest?" (NDCG with graded
relevance). This module adds those, as pure functions over ranked
document-id lists so they can score any retriever, not just this one.
"""
from __future__ import annotations

import math

__all__ = [
    "average_precision",
    "evaluate_extended",
    "ndcg_at_k",
    "precision_at_k",
]


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the top-k that is relevant. Denominator is k, so a
    short result list is penalised rather than flattered."""
    if k < 1:
        raise ValueError("k must be at least 1")
    return len(set(retrieved[:k]) & relevant) / k


def ndcg_at_k(retrieved: list[str], gains: dict[str, float], k: int) -> float:
    """Normalised discounted cumulative gain with graded relevance.

    ``gains`` maps doc_id -> relevance grade (higher is better);
    documents absent from the map have grade 0. Returns 0.0 when no
    document has positive gain (nothing to rank well).
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    def dcg(ranked: list[str]) -> float:
        return sum(
            gains.get(doc_id, 0.0) / math.log2(rank + 2)
            for rank, doc_id in enumerate(ranked[:k])
        )

    ideal = sorted(gains, key=lambda d: -gains[d])
    ideal_dcg = dcg(ideal)
    return dcg(retrieved) / ideal_dcg if ideal_dcg > 0 else 0.0


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    """Mean of precision@r at each rank r holding a relevant document,
    divided by the total number of relevant documents (so missing a
    relevant document entirely still costs)."""
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant and doc_id not in seen:
            hits += 1
            total += hits / rank
        seen.add(doc_id)
    return total / len(relevant)


def evaluate_extended(engine, queries: list[tuple[str, set[str]]],
                      ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]:
    """Mean precision@k, NDCG@k (binary gains) and MAP over queries.

    Retrieval is chunk-level; ranking is deduped to document level in
    rank order, matching ``core.evaluate`` so numbers are comparable.
    """
    if not queries:
        return {}
    totals: dict[str, float] = {}
    for k in ks:
        totals[f"precision@{k}"] = 0.0
        totals[f"ndcg@{k}"] = 0.0
    totals["map"] = 0.0
    max_k = max(ks)
    for query, relevant in queries:
        hits = engine.search(query, k=max_k * 3)
        docs: list[str] = []
        for hit in hits:
            if hit.doc_id not in docs:
                docs.append(hit.doc_id)
        gains = {doc_id: 1.0 for doc_id in relevant}
        for k in ks:
            totals[f"precision@{k}"] += precision_at_k(docs, relevant, k)
            totals[f"ndcg@{k}"] += ndcg_at_k(docs, gains, k)
        totals["map"] += average_precision(docs, relevant)
    return {name: round(value / len(queries), 4)
            for name, value in totals.items()}
