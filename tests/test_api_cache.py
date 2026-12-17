import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragsearch import SearchEngine
from ragsearch.api import SearchService, serve
from ragsearch.cache import QueryCache, cache_key
from ragsearch.evaluate import evaluate_report, load_queries

DOCS = {
    "vectors.txt": "Vector search finds nearest neighbours by cosine similarity.",
    "fusion.txt": "Reciprocal rank fusion merges ranked lists from retrievers.",
    "cooking.txt": "Simmer onions and tomatoes, then serve the curry with rice.",
}


def make_service() -> SearchService:
    engine = SearchEngine(chunk_size=200, chunk_overlap=40)
    engine.index(DOCS)
    return SearchService(engine=engine, cache=QueryCache(maxsize=4))


# --- cache ---------------------------------------------------------------

def test_cache_put_get_and_stats():
    cache = QueryCache(maxsize=2)
    assert cache.get("missing") is None
    cache.put("a", [1])
    assert cache.get("a") == [1]
    stats = cache.stats()
    assert stats["hits"] == 1 and stats["misses"] == 1 and stats["size"] == 1


def test_cache_evicts_least_recently_used():
    cache = QueryCache(maxsize=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # a is now most recently used
    cache.put("c", 3)  # evicts b, not a
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert len(cache) == 2


def test_cache_ttl_expires_entries():
    cache = QueryCache(maxsize=4, ttl_seconds=0.05)
    cache.put("a", 1)
    assert cache.get("a") == 1
    time.sleep(0.07)
    assert cache.get("a") is None


def test_cache_rejects_bad_config_and_clear_keeps_stats():
    with pytest.raises(ValueError):
        QueryCache(maxsize=0)
    cache = QueryCache()
    cache.put("a", 1)
    cache.get("a")
    cache.clear()
    assert len(cache) == 0
    assert cache.stats()["hits"] == 1


def test_cache_key_normalises_case_and_whitespace():
    assert cache_key("  Rank   Fusion ", 5, "rrf", 0.5) == cache_key(
        "rank fusion", 5, "rrf", 0.5
    )
    assert cache_key("rank fusion", 5, "rrf", 0.5) != cache_key(
        "rank fusion", 3, "rrf", 0.5
    )


# --- service layer ---------------------------------------------------------

def test_service_search_caches_repeat_queries():
    service = make_service()
    first = service.search("rank fusion retrievers", k=2)
    second = service.search("Rank Fusion Retrievers", k=2)
    assert first["cached"] is False
    assert second["cached"] is True
    assert first["hits"] == second["hits"]
    assert first["hits"][0]["doc_id"] == "fusion.txt"


def test_service_index_clears_cache():
    service = make_service()
    service.search("rank fusion", k=2)
    result = service.index({"new.txt": "Rank fusion notes, updated corpus."})
    assert result["documents"] == 1
    assert service.cache.stats()["size"] == 0
    assert service.search("rank fusion", k=2)["cached"] is False


def test_service_validates_input():
    service = make_service()
    for kwargs in (
        {"query": "  "},
        {"query": "fusion", "k": 0},
        {"query": "fusion", "k": 10_000},
        {"query": "fusion", "fusion": "bogus"},
        {"query": "fusion", "alpha": 2.0},
    ):
        with pytest.raises(ValueError):
            service.search(**kwargs)
    with pytest.raises(ValueError):
        service.index({})


def test_service_health_reports_chunks():
    health = make_service().health()
    assert health["status"] == "ok"
    assert health["chunks"] == 3


# --- HTTP layer ------------------------------------------------------------

@pytest.fixture()
def http_base():
    server = serve(make_service(), host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _get(url: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _post(url: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_http_health_and_search(http_base):
    status, health = _get(f"{http_base}/health")
    assert status == 200 and health["status"] == "ok"

    status, result = _get(f"{http_base}/search?q=rank+fusion&k=2")
    assert status == 200
    assert result["hits"][0]["doc_id"] == "fusion.txt"

    status, result = _post(
        f"{http_base}/search", {"query": "cosine similarity vectors", "k": 1}
    )
    assert status == 200
    assert result["hits"][0]["doc_id"] == "vectors.txt"


def test_http_index_then_search(http_base):
    status, result = _post(
        f"{http_base}/index",
        {"documents": {"quantum.txt": "Qubits and superposition in quantum circuits."}},
    )
    assert status == 200 and result["documents"] == 1
    status, result = _get(f"{http_base}/search?q=qubits+superposition")
    assert status == 200
    assert result["hits"][0]["doc_id"] == "quantum.txt"


def test_http_errors(http_base):
    assert _get(f"{http_base}/nope")[0] == 404
    assert _get(f"{http_base}/search")[0] == 400  # missing q
    assert _get(f"{http_base}/search?q=x&k=abc")[0] == 400
    assert _post(f"{http_base}/index", {"documents": {}})[0] == 400


# --- evaluate module ---------------------------------------------------------

def test_evaluate_report_and_load_queries(tmp_path):
    service = make_service()
    report = evaluate_report(
        service.engine, [("rank fusion retrievers", {"fusion.txt"})]
    )
    assert report["queries"] == 1
    assert report["chunks_indexed"] == 3
    assert report["scores"]["recall@1"] == 1.0

    path = tmp_path / "queries.json"
    path.write_text(json.dumps([{"query": "fusion", "relevant": ["fusion.txt"]}]))
    assert load_queries(path) == [("fusion", {"fusion.txt"})]

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"query": "fusion"}]))
    with pytest.raises(ValueError):
        load_queries(bad)
