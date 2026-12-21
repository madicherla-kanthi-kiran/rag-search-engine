import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragsearch import SearchEngine
from ragsearch.core import Hit
from ragsearch.free_tier import DiskQueryCache, extractive_answer


def _engine():
    engine = SearchEngine()
    engine.index({
        "solar": "Solar panels convert sunlight into electricity for homes.",
        "wind": "Wind turbines generate electricity from moving air.",
    })
    return engine


def test_disk_cache_round_trip_and_stats(tmp_path):
    cache = DiskQueryCache(tmp_path / "cache.json")
    hits = _engine().search("solar electricity", k=2)
    assert cache.get("solar electricity", k=2) is None
    cache.put("solar electricity", hits, k=2)
    loaded = cache.get("  Solar   Electricity ", k=2)  # normalised key
    assert [h.doc_id for h in loaded] == [h.doc_id for h in hits]
    assert loaded[0].text == hits[0].text
    stats = cache.stats()
    assert stats["entries"] == 1 and stats["hits"] == 1
    # A fresh instance (process restart on a free host) sees the entry.
    assert DiskQueryCache(tmp_path / "cache.json").get(
        "solar electricity", k=2) is not None


def test_disk_cache_ttl_corruption_and_clear(tmp_path):
    now = [1000.0]
    path = tmp_path / "cache.json"
    cache = DiskQueryCache(path, ttl_seconds=10, clock=lambda: now[0])
    cache.put("q", [Hit("d", 0, "text", 1.0)])
    now[0] += 11
    assert cache.get("q") is None  # expired
    path.write_text("not json", encoding="utf-8")
    assert cache.get("q") is None  # corrupt file treated as empty
    cache.put("q", [Hit("d", 0, "text", 1.0)])
    cache.clear()
    assert cache.get("q") is None
    with pytest.raises(ValueError):
        DiskQueryCache(path, ttl_seconds=0)


def test_disk_cache_evicts_oldest(tmp_path):
    now = [0.0]
    cache = DiskQueryCache(tmp_path / "c.json", max_entries=2,
                           clock=lambda: now[0])
    for i in range(3):
        now[0] = float(i)
        cache.put(f"query {i}", [Hit("d", 0, "t", 1.0)])
    assert cache.stats()["entries"] == 2
    assert cache.get("query 0") is None


def test_extractive_answer_cites_chunks():
    hits = _engine().search("how do solar panels make electricity", k=2)
    result = extractive_answer("solar?", hits)
    assert result["mode"] == "offline-extractive"
    assert result["citations"]
    assert "[solar]" in result["answer"]
    assert "Solar panels" in result["answer"]


def test_extractive_answer_no_hits_is_honest():
    result = extractive_answer("anything", [])
    assert result["citations"] == []
    assert "No matching passages" in result["answer"]
    with pytest.raises(ValueError):
        extractive_answer("q", [], max_chunks=0)
