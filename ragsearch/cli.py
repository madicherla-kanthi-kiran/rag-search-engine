"""Command line: index a folder of text files, search it, evaluate it.

Examples
--------
    python -m ragsearch index examples/corpus --out index.json
    python -m ragsearch search index.json "how does rank fusion work" -k 3
    python -m ragsearch eval index.json examples/queries.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import SearchEngine, evaluate


def _load_corpus(folder: Path) -> dict[str, str]:
    docs: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            docs[str(path.relative_to(folder))] = path.read_text(
                encoding="utf-8", errors="ignore"
            )
    return docs


def _save(engine: SearchEngine, documents: dict[str, str], out: Path) -> None:
    payload = {
        "chunk_size": engine.chunk_size,
        "chunk_overlap": engine.chunk_overlap,
        "dense_dim": engine.dense_dim,
        "documents": documents,
    }
    out.write_text(json.dumps(payload), encoding="utf-8")


def _load(index_path: Path) -> SearchEngine:
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    engine = SearchEngine(
        chunk_size=payload["chunk_size"],
        chunk_overlap=payload["chunk_overlap"],
        dense_dim=payload["dense_dim"],
    )
    engine.index(payload["documents"])
    return engine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragsearch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="index a folder of .txt/.md files")
    p_index.add_argument("folder")
    p_index.add_argument("--out", default="index.json")
    p_index.add_argument("--chunk-size", type=int, default=600)
    p_index.add_argument("--overlap", type=int, default=120)

    p_search = sub.add_parser("search", help="search a saved index")
    p_search.add_argument("index")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--fusion", choices=["rrf", "blend"], default="rrf")
    p_search.add_argument("--alpha", type=float, default=0.5)

    p_eval = sub.add_parser("eval", help="recall@k on labelled queries")
    p_eval.add_argument("index")
    p_eval.add_argument("queries", help='JSON list of {"query": ..., "relevant": [...]}')

    args = parser.parse_args(argv)

    if args.command == "index":
        documents = _load_corpus(Path(args.folder))
        if not documents:
            print(f"no .txt/.md files under {args.folder}", file=sys.stderr)
            return 1
        engine = SearchEngine(
            chunk_size=args.chunk_size, chunk_overlap=args.overlap
        )
        chunks = engine.index(documents)
        _save(engine, documents, Path(args.out))
        print(f"indexed {len(documents)} documents, {chunks} chunks -> {args.out}")
        return 0

    if args.command == "search":
        engine = _load(Path(args.index))
        hits = engine.search(args.query, k=args.k, fusion=args.fusion, alpha=args.alpha)
        if not hits:
            print("no results")
            return 0
        for rank, hit in enumerate(hits, start=1):
            snippet = " ".join(hit.text.split())[:160]
            print(
                f"{rank}. {hit.doc_id}#{hit.chunk_id} "
                f"score={hit.score:.4f} sparse={hit.sparse_score:.3f} "
                f"dense={hit.dense_score:.3f}\n   {snippet}..."
            )
        return 0

    if args.command == "eval":
        engine = _load(Path(args.index))
        raw = json.loads(Path(args.queries).read_text(encoding="utf-8"))
        queries = [(item["query"], set(item["relevant"])) for item in raw]
        scores = evaluate(engine, queries)
        for name, value in scores.items():
            print(f"{name}: {value}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
