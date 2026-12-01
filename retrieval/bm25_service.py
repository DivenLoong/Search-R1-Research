#!/usr/bin/env python3
"""Minimal Search-R1-compatible BM25 HTTP service for isolated JVM environments."""

from __future__ import annotations

import argparse
import time

from fastapi import FastAPI
from pydantic import BaseModel

from retrieval.corpus_store import CorpusStore


class QueryRequest(BaseModel):
    queries: list[str]
    topk: int | None = None
    return_scores: bool = False


def build_bm25_app(
    index_path: str,
    corpus_path: str | None = None,
    offsets_path: str | None = None,
    final_topk: int = 100,
) -> FastAPI:
    from pyserini.search.lucene import LuceneSearcher

    if bool(corpus_path) != bool(offsets_path):
        raise ValueError("--corpus and --offsets must be supplied together")

    searcher = LuceneSearcher(index_path)
    store = CorpusStore(corpus_path, offsets_path) if corpus_path and offsets_path else None
    app = FastAPI(title="Search-R1 BM25 Service")

    @app.get("/health")
    def health():
        return {"ok": True, "backend": "bm25", "num_docs": int(searcher.num_docs)}

    @app.post("/retrieve")
    def retrieve(request: QueryRequest):
        topk = request.topk or final_topk
        started = time.perf_counter()
        result = []
        for query in request.queries:
            hits = searcher.search(query, k=topk)
            result.append(
                [
                    {
                        "document": (
                            store.get(int(hit.docid)).as_payload()
                            if store
                            else {"id": str(hit.docid)}
                        ),
                        "score": float(hit.score),
                        "rank": rank,
                    }
                    for rank, hit in enumerate(hits, 1)
                ]
            )
        return {
            "result": result,
            "timing": {"total_seconds": time.perf_counter() - started},
        }

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch standalone BM25 HTTP service.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--final-topk", type=int, default=100)
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--offsets", default=None)
    args = parser.parse_args()

    import uvicorn

    app = build_bm25_app(args.index, args.corpus, args.offsets, args.final_topk)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
