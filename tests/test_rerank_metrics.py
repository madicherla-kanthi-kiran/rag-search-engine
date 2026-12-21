import pytest

from ragsearch import SearchEngine
from ragsearch.core import Hit
from ragsearch.metrics import (
    average_precision,
    evaluate_extended,
    ndcg_at_k,
    precision_at_k,
)
from ragsearch.rerank import dedupe_by_document, filter_by_score, mmr_rerank


def hit(doc, chunk, text, score):
    return Hit(doc_id=doc, chunk_id=chunk, text=text, score=score)


# -- MMR ---------------------------------------------------------------

def test_mmr_lambda_one_keeps_relevance_order():
    hits = [hit("a", 0, "alpha beta", 3.0), hit("b", 0, "gamma", 2.0),
            hit("c", 0, "delta", 1.0)]
    assert [h.doc_id for h in mmr_rerank(hits, lambda_=1.0)] == ["a", "b", "c"]


def test_mmr_demotes_near_duplicate():
    hits = [
        hit("a", 0, "kubernetes pods restart policy", 10.0),
        hit("a", 1, "kubernetes pods restart policy details", 9.0),
        hit("b", 0, "database backup schedule retention", 8.0),
    ]
    ranked = mmr_rerank(hits, lambda_=0.5)
    # The diverse document should jump ahead of the near-duplicate.
    assert [h.doc_id for h in ranked] == ["a", "b", "a"]


def test_mmr_respects_k_and_validates():
    hits = [hit("a", 0, "x", 1.0), hit("b", 0, "y", 0.5)]
    assert len(mmr_rerank(hits, k=1)) == 1
    assert mmr_rerank([]) == []
    with pytest.raises(ValueError):
        mmr_rerank(hits, lambda_=1.5)


def test_dedupe_by_document_keeps_best_chunk():
    hits = [hit("a", 0, "x", 3.0), hit("a", 1, "y", 2.0),
            hit("b", 0, "z", 1.0)]
    assert [(h.doc_id, h.chunk_id) for h in dedupe_by_document(hits)] == [
        ("a", 0), ("b", 0)]


def test_filter_by_score():
    hits = [hit("a", 0, "x", 0.9), hit("b", 0, "y", 0.1)]
    assert [h.doc_id for h in filter_by_score(hits, 0.5)] == ["a"]


# -- metrics -----------------------------------------------------------

def test_precision_at_k_penalises_short_lists():
    assert precision_at_k(["a", "b"], {"a", "b"}, 2) == 1.0
    assert precision_at_k(["a"], {"a"}, 4) == 0.25
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)


def test_ndcg_perfect_and_reversed():
    gains = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert ndcg_at_k(["a", "b", "c"], gains, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "b", "a"], gains, 3) < 0.8
    assert ndcg_at_k(["x"], {}, 1) == 0.0


def test_average_precision():
    # Relevant at ranks 1 and 3: (1/1 + 2/3) / 2
    assert average_precision(["a", "x", "b"], {"a", "b"}) == pytest.approx(
        (1.0 + 2 / 3) / 2)
    # A relevant document never retrieved still costs.
    assert average_precision(["a"], {"a", "b"}) == pytest.approx(0.5)
    assert average_precision(["a"], set()) == 0.0


def test_evaluate_extended_on_engine():
    engine = SearchEngine()
    engine.index({
        "k8s": "kubernetes pods services deployments scaling clusters",
        "db": "postgres indexes queries transactions backups",
        "ml": "neural networks training gradient descent models",
    })
    scores = evaluate_extended(engine, [
        ("kubernetes scaling", {"k8s"}),
        ("postgres backups", {"db"}),
    ], ks=(1, 3))
    assert scores["precision@1"] == 1.0
    assert scores["ndcg@3"] == 1.0
    assert scores["map"] == 1.0
    assert evaluate_extended(engine, []) == {}
