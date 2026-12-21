# Running at zero cost

Retrieval is already local (TF-IDF + hashed dense vectors — no
embedding API). `ragsearch.free_tier` removes the remaining reasons
to pay:

- **`DiskQueryCache`** — ranked hits cached as JSON on disk with a
  TTL and a size cap, so a free-tier host that sleeps and restarts
  does not re-run retrieval for common queries. Writes are atomic; a
  corrupt cache file is treated as empty, never fatal.
- **`extractive_answer`** — a cited answer composed verbatim from
  retrieved chunks, with document ids. No LLM call, no API key, no
  network; with no hits it says so instead of inventing an answer.

```python
from ragsearch import SearchEngine, DiskQueryCache, extractive_answer

engine = SearchEngine()
engine.index({"doc-1": "...", "doc-2": "..."})
cache = DiskQueryCache("query-cache.json")
hits = cache.get("my question", k=5)
if hits is None:
    hits = engine.search("my question", k=5)
    cache.put("my question", hits, k=5)
print(extractive_answer("my question", hits)["answer"])
```

Standard library only. The disk cache suits a single free instance;
it is not a shared/distributed cache.
