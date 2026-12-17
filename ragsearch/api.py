"""Small HTTP API over the search engine, standard library only.

Endpoints
---------
    GET  /health                  -> {"status": "ok", "chunks": n, ...}
    GET  /search?q=...&k=5        -> ranked hits as JSON
    POST /search {"query": ...}   -> same, for longer queries
    POST /index  {"documents": {"doc_id": "text", ...}}
                                  -> rebuild the index, clears the cache
    GET  /stats                   -> cache statistics

Why ``http.server`` and not a framework: the engine's only dependency
is numpy, and a demo-grade API should not change that. The handler is
a thin shell -- parsing, validation, JSON -- around ``SearchEngine``
and ``QueryCache``, so swapping in a framework later touches one file.

This is not a hardened public service. There is no auth, no rate
limiting and no TLS; run it behind a reverse proxy or on localhost.
See SECURITY.md.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .cache import QueryCache, cache_key
from .core import Hit, SearchEngine

MAX_K = 50
MAX_BODY_BYTES = 5 * 1024 * 1024


def _hit_payload(hit: Hit) -> dict:
    return {
        "doc_id": hit.doc_id,
        "chunk_id": hit.chunk_id,
        "text": hit.text,
        "score": round(hit.score, 6),
        "sparse_score": round(hit.sparse_score, 6),
        "dense_score": round(hit.dense_score, 6),
    }


class SearchService:
    """Engine + cache pair shared by the HTTP handler and tests."""

    def __init__(
        self, engine: SearchEngine | None = None, cache: QueryCache | None = None
    ) -> None:
        self.engine = engine or SearchEngine()
        self.cache = cache or QueryCache()

    def health(self) -> dict:
        return {
            "status": "ok",
            "chunks": len(self.engine.chunks),
            "cache": self.cache.stats(),
        }

    def index(self, documents: dict[str, str]) -> dict:
        if not isinstance(documents, dict) or not documents:
            raise ValueError("documents must be a non-empty object of id -> text")
        clean = {str(k): str(v) for k, v in documents.items()}
        chunks = self.engine.index(clean)
        # Old hits describe a corpus that no longer exists.
        self.cache.clear()
        return {"documents": len(clean), "chunks": chunks}

    def search(
        self, query: str, k: int = 5, fusion: str = "rrf", alpha: float = 0.5
    ) -> dict:
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K}")
        if fusion not in {"rrf", "blend"}:
            raise ValueError("fusion must be 'rrf' or 'blend'")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")

        key = cache_key(query, k, fusion, alpha)
        cached = self.cache.get(key)
        if cached is not None:
            return {"query": query, "cached": True, "hits": cached}
        hits = [
            _hit_payload(hit)
            for hit in self.engine.search(query, k=k, fusion=fusion, alpha=alpha)
        ]
        self.cache.put(key, hits)
        return {"query": query, "cached": False, "hits": hits}


def make_handler(service: SearchService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ragsearch/0.2"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass  # keep test and demo output readable

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("request body must be JSON")
            if length > MAX_BODY_BYTES:
                raise ValueError("request body too large")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            return payload

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            try:
                if parsed.path == "/health":
                    self._send_json(200, service.health())
                elif parsed.path == "/stats":
                    self._send_json(200, {"cache": service.cache.stats()})
                elif parsed.path == "/search":
                    query = (params.get("q") or [""])[0]
                    k = int((params.get("k") or ["5"])[0])
                    fusion = (params.get("fusion") or ["rrf"])[0]
                    alpha = float((params.get("alpha") or ["0.5"])[0])
                    self._send_json(200, service.search(query, k, fusion, alpha))
                else:
                    self._send_json(404, {"error": "not found"})
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                payload = self._read_json_body()
                if parsed.path == "/search":
                    result = service.search(
                        str(payload.get("query", "")),
                        k=int(payload.get("k", 5)),
                        fusion=str(payload.get("fusion", "rrf")),
                        alpha=float(payload.get("alpha", 0.5)),
                    )
                    self._send_json(200, result)
                elif parsed.path == "/index":
                    self._send_json(200, service.index(payload.get("documents", {})))
                else:
                    self._send_json(404, {"error": "not found"})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def serve(
    service: SearchService | None = None, host: str = "127.0.0.1", port: int = 8000
) -> ThreadingHTTPServer:
    """Create (but do not start) the HTTP server; caller runs serve_forever."""
    return ThreadingHTTPServer((host, port), make_handler(service or SearchService()))


if __name__ == "__main__":
    server = serve(port=8000)
    print("ragsearch API on http://127.0.0.1:8000 (POST /index, GET /search?q=...)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
