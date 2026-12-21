"""Edge cases: argument validation and re-indexing behaviour."""

import json

import pytest

from ragsearch.core import SearchEngine, chunk_document, evaluate, recall_at_k
from ragsearch.evaluate import load_queries


def small_engine():
    engine = SearchEngine()
    engine.index({
        "fusion.txt": "reciprocal rank fusion combines ranked lists",
        "chunking.txt": "overlapping chunks keep boundary sentences findable",
    })
    return engine


def test_engine_rejects_bad_config_at_construction():
    with pytest.raises(ValueError):
        SearchEngine(chunk_size=0)
    with pytest.raises(ValueError):
        SearchEngine(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        SearchEngine(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError):
        SearchEngine(dense_dim=0)


def test_search_rejects_bad_arguments():
    engine = small_engine()
    with pytest.raises(ValueError):
        engine.search("rank fusion", k=0)
    with pytest.raises(ValueError):
        engine.search("rank fusion", k=-3)
    with pytest.raises(ValueError):
        engine.search("rank fusion", fusion="blend", alpha=1.5)
    with pytest.raises(ValueError):
        engine.search("rank fusion", fusion="blend", alpha=-0.1)


def test_bad_fusion_fails_even_for_empty_query():
    # Validation must not be hidden behind the "no results" shortcut.
    with pytest.raises(ValueError):
        small_engine().search("", fusion="nope")


def test_reindex_replaces_the_old_corpus():
    engine = small_engine()
    assert engine.search("rank fusion", k=1)[0].doc_id == "fusion.txt"
    engine.index({"other.txt": "gardening notes about tomato seedlings"})
    assert engine.search("rank fusion", k=5) == []
    assert engine.search("tomato seedlings", k=1)[0].doc_id == "other.txt"


def test_chunk_offsets_stay_inside_the_document():
    text = ("Sentence one is here. " * 40).strip()
    chunks = chunk_document("doc.txt", text, size=200, overlap=40)
    assert len(chunks) > 1
    for chunk in chunks:
        assert 0 <= chunk.start < chunk.end <= len(text)
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)


def test_recall_at_k_beyond_result_list():
    assert recall_at_k(["a"], {"a", "b"}, k=10) == 0.5
    assert recall_at_k([], {"a"}, k=5) == 0.0
    assert recall_at_k(["a"], set(), k=5) == 0.0


def test_evaluate_with_no_queries_is_empty():
    assert evaluate(small_engine(), []) == {}


def test_load_queries_rejects_string_relevant(tmp_path):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps([{"query": "q", "relevant": "fusion.txt"}]))
    with pytest.raises(ValueError):
        load_queries(path)


def test_benchmark_script_imports_cleanly():
    # Regression: the script imported `evaluate` from the package,
    # which resolves to the submodule, not the scoring function.
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.evaluate)
    assert len(module.build_corpus(n_docs=8)) == 8
