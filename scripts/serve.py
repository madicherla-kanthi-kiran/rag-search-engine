#!/usr/bin/env python3
"""Production entrypoint for the search API (used by the Dockerfile/Render).

The library module `ragsearch.api` stays importable and testable; this thin
wrapper only adds host/port from the environment and optional corpus preload:

    HOST=0.0.0.0 PORT=8000 CORPUS_DIR=examples/corpus python scripts/serve.py

CORPUS_DIR defaults to examples/corpus when present so a fresh demo deploy
answers searches immediately; set CORPUS_DIR="" to start with an empty index.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragsearch.api import SearchService, serve  # noqa: E402


def load_corpus(folder: Path) -> dict[str, str]:
    docs: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            docs[str(path.relative_to(folder))] = path.read_text(
                encoding="utf-8", errors="ignore")
    return docs


def main() -> int:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    service = SearchService()
    corpus_dir = os.environ.get("CORPUS_DIR", "examples/corpus")
    if corpus_dir and Path(corpus_dir).is_dir():
        result = service.index(load_corpus(Path(corpus_dir)))
        print(f"preloaded {result['documents']} documents "
              f"({result['chunks']} chunks) from {corpus_dir}", flush=True)
    server = serve(service, host=host, port=port)
    print(f"ragsearch API on http://{host}:{port} "
          f"(GET /health, GET /search?q=..., POST /index)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
