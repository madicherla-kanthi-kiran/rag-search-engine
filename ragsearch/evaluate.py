"""Evaluation helpers: labelled queries in, recall@k and MRR out.

The scoring functions live in ``core`` next to the engine so the CLI
and library share one implementation. This module adds the file-level
plumbing used by scripts and the API: loading labelled queries from
JSON and producing a small report dictionary that is safe to log or
return over HTTP.
"""

from __future__ import annotations

import json
from pathlib import Path

from .core import SearchEngine, evaluate, recall_at_k

__all__ = ["evaluate", "evaluate_report", "load_queries", "recall_at_k"]


def load_queries(path: str | Path) -> list[tuple[str, set[str]]]:
    """Load [{"query": ..., "relevant": [doc_id, ...]}, ...] from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("queries file must contain a JSON list")
    queries: list[tuple[str, set[str]]] = []
    for item in raw:
        if not isinstance(item, dict) or "query" not in item or "relevant" not in item:
            raise ValueError("each query needs 'query' and 'relevant' fields")
        if not isinstance(item["relevant"], list):
            # A bare string would otherwise be read as one doc id per
            # character and silently corrupt the evaluation.
            raise ValueError("'relevant' must be a list of document ids")
        queries.append((str(item["query"]), {str(d) for d in item["relevant"]}))
    return queries


def evaluate_report(
    engine: SearchEngine,
    queries: list[tuple[str, set[str]]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict:
    """Scores plus the context needed to interpret them honestly.

    Recall numbers mean little without the query count and corpus size,
    so both travel with the scores.
    """
    return {
        "queries": len(queries),
        "chunks_indexed": len(engine.chunks),
        "scores": evaluate(engine, queries, ks=ks),
    }
