"""Zero-cost demo: disk cache + offline extractive answer. No API key.

Run: python examples/free_tier_demo.py
"""
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from ragsearch import DiskQueryCache, SearchEngine, extractive_answer


def main():
    engine = SearchEngine()
    engine.index({
        "solar": "Solar panels convert sunlight into electricity for homes.",
        "wind": "Wind turbines generate electricity from moving air.",
        "hydro": "Hydroelectric dams generate electricity from flowing water.",
    })
    with tempfile.TemporaryDirectory() as td:
        cache = DiskQueryCache(pathlib.Path(td) / "query-cache.json")
        query = "how is electricity generated from sunlight"
        hits = cache.get(query, k=2)
        if hits is None:
            hits = engine.search(query, k=2)
            cache.put(query, hits, k=2)
            print("first run: retrieved and cached")
        again = cache.get(query, k=2)
        print("second run from disk cache:", [h.doc_id for h in again])
        print(extractive_answer(query, again)["answer"])


if __name__ == "__main__":
    main()
