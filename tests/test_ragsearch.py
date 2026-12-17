import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragsearch import SearchEngine, chunk_document, recall_at_k, tokenize
from ragsearch.core import evaluate
from ragsearch.cli import main

DOCS = {
    "vectors.txt": (
        "Vector search finds nearest neighbours of a query embedding by "
        "cosine similarity over a flat index of normalised vectors."
    ),
    "tfidf.txt": (
        "TF-IDF weights rare terms highly and common terms low, using "
        "sublinear term frequency and inverse document frequency."
    ),
    "fusion.txt": (
        "Reciprocal rank fusion merges ranked lists from sparse and dense "
        "retrievers without calibrating their scores."
    ),
    "cooking.txt": (
        "Heat oil in a pan, add onions and tomatoes, simmer the curry "
        "for twenty minutes and serve with rice."
    ),
}


def make_engine() -> SearchEngine:
    engine = SearchEngine(chunk_size=200, chunk_overlap=40)
    engine.index(DOCS)
    return engine


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("The Quick, brown FOX!") == ["quick", "brown", "fox"]


def test_chunking_overlap_and_boundaries():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_document("d", text, size=200, overlap=50)
    assert len(chunks) > 3
    assert all(len(c.text) <= 200 for c in chunks)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    # Consecutive chunks overlap in the source text.
    assert chunks[1].start < chunks[0].end


def test_chunking_empty_and_invalid():
    assert chunk_document("d", "   ") == []
    try:
        chunk_document("d", "text", size=100, overlap=100)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_search_finds_relevant_document_first():
    engine = make_engine()
    hits = engine.search("cosine similarity nearest neighbours", k=3)
    assert hits and hits[0].doc_id == "vectors.txt"
    hits = engine.search("rank fusion merges ranked lists", k=3)
    assert hits and hits[0].doc_id == "fusion.txt"


def test_search_blend_fusion_and_bad_fusion():
    engine = make_engine()
    hits = engine.search("rare terms inverse document frequency", k=2, fusion="blend", alpha=0.7)
    assert hits and hits[0].doc_id == "tfidf.txt"
    try:
        engine.search("anything", fusion="nope")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_search_empty_query_and_no_match():
    engine = make_engine()
    assert engine.search("") == []
    assert engine.search("the and of") == []  # stopwords only


def test_hit_carries_both_scores():
    engine = make_engine()
    hit = engine.search("vector embedding index", k=1)[0]
    assert hit.sparse_score > 0
    assert hit.dense_score != 0
    assert hit.score > 0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, 1) == 0.0
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, 2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, 3) == 1.0
    assert recall_at_k(["a"], set(), 1) == 0.0


def test_evaluate_perfect_on_labelled_queries():
    engine = make_engine()
    scores = evaluate(
        engine,
        [
            ("nearest neighbours cosine", {"vectors.txt"}),
            ("rank fusion sparse dense", {"fusion.txt"}),
            ("simmer curry rice", {"cooking.txt"}),
        ],
    )
    assert scores["recall@1"] == 1.0
    assert scores["mrr"] == 1.0


def test_cli_index_search_eval(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in DOCS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    index_path = tmp_path / "index.json"
    assert main(["index", str(corpus), "--out", str(index_path)]) == 0
    assert "4 documents" in capsys.readouterr().out

    assert main(["search", str(index_path), "cosine similarity vectors", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "vectors.txt" in out.splitlines()[0]

    queries = tmp_path / "queries.json"
    queries.write_text(
        '[{"query": "rank fusion", "relevant": ["fusion.txt"]}]', encoding="utf-8"
    )
    assert main(["eval", str(index_path), str(queries)]) == 0
    assert "recall@1: 1.0" in capsys.readouterr().out
