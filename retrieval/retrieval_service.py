#!/usr/bin/env python3
"""Search-R1-compatible FastAPI retrieval service (Dense / BM25 / Hybrid / Rerank).

Exposes POST /retrieve with the standard Search-R1 schema:
  {"queries": [...], "topk": 3, "return_scores": true}
and supports CPU offloading of encoders/rerankers between calls so an 8 GB GPU
can host both retrieval and multi-turn LLM generation without VRAM contention.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests
import torch
import yaml
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

from retrieval.corpus_store import CorpusStore
from retrieval.fusion import calibrated_fusion, rrf_fuse
from retrieval.memmap_search import MemmapFlatSearch
from retrieval.rerankers import load_reranker


class QueryRequest(BaseModel):
    queries: list[str]
    topk: int | None = None
    return_scores: bool = False


@dataclass
class Candidate:
    doc_id: str
    score: float
    source_rank: dict[str, int]
    source_scores: dict[str, float]


class DenseRetriever:
    """E5 dense encoder paired with out-of-core MemmapFlatSearch."""

    def __init__(
        self,
        index_path: str,
        model_path: str,
        num_docs: int,
        budget_gb: float = 1.8,
        offload_to_cpu: bool = True,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.searcher = MemmapFlatSearch(index_path, num_docs, device=self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.budget_gb = float(budget_gb)
        self.offload_to_cpu = bool(offload_to_cpu)

    @torch.no_grad()
    def encode(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        embeddings = []
        for start in range(0, len(queries), batch_size):
            encoded = self.tokenizer(
                [f"query: {q}" for q in queries[start : start + batch_size]],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            output = self.model(**encoded, return_dict=True)
            mask = encoded["attention_mask"][..., None].bool()
            pooled = (
                output.last_hidden_state.masked_fill(~mask, 0.0).sum(1)
                / encoded["attention_mask"].sum(1)[:, None]
            )
            embeddings.append(torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy())
        return np.concatenate(embeddings, axis=0).astype(np.float32)

    def search(self, queries: list[str], topk: int) -> tuple[list[list[Candidate]], float]:
        started = time.perf_counter()
        try:
            self.model.to(self.device)
            embeddings = self.encode(queries)
            scores, indices = self.searcher.search(
                embeddings,
                topk=topk,
                budget_gb=self.budget_gb,
                verbose=False,
            )
        finally:
            if self.offload_to_cpu and self.device == "cuda":
                self.model.to("cpu")
                torch.cuda.empty_cache()

        results = []
        for row in range(len(queries)):
            results.append(
                [
                    Candidate(
                        doc_id=str(int(indices[row, rank])),
                        score=float(scores[row, rank]),
                        source_rank={"dense": rank + 1},
                        source_scores={"dense": float(scores[row, rank])},
                    )
                    for rank in range(topk)
                ]
            )
        return results, time.perf_counter() - started


class BM25Retriever:
    """In-process Pyserini Lucene BM25 retriever."""

    def __init__(self, index_path: str):
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(index_path)

    def search(self, queries: list[str], topk: int) -> tuple[list[list[Candidate]], float]:
        started = time.perf_counter()
        results = []
        for query in queries:
            hits = self.searcher.search(query, k=topk)
            results.append(
                [
                    Candidate(
                        doc_id=str(hit.docid),
                        score=float(hit.score),
                        source_rank={"bm25": rank + 1},
                        source_scores={"bm25": float(hit.score)},
                    )
                    for rank, hit in enumerate(hits)
                ]
            )
        return results, time.perf_counter() - started


class RemoteBM25Retriever:
    """HTTP client delegating BM25 search to an isolated JVM service."""

    def __init__(self, url: str):
        self.url = url

    def search(self, queries: list[str], topk: int) -> tuple[list[list[Candidate]], float]:
        started = time.perf_counter()
        response = requests.post(
            self.url,
            json={"queries": queries, "topk": topk, "return_scores": True},
            timeout=3600,
        )
        response.raise_for_status()
        payload = response.json()
        results = []
        for rows in payload["result"]:
            results.append(
                [
                    Candidate(
                        doc_id=str(item["document"]["id"]),
                        score=float(item["score"]),
                        source_rank={"bm25": int(item["rank"])},
                        source_scores={"bm25": float(item["score"])},
                    )
                    for item in rows
                ]
            )
        return results, time.perf_counter() - started


class RetrievalService:
    """Unified retrieval, fusion, and pointwise reranking service."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.store = CorpusStore(args.corpus, args.offsets)
        self.dense: DenseRetriever | None = None
        self.bm25: BM25Retriever | RemoteBM25Retriever | None = None
        self.reranker = None

        if args.backend in {"dense", "hybrid", "rerank", "hybrid-rerank"}:
            self.dense = DenseRetriever(
                args.dense_index,
                args.dense_model,
                args.num_docs,
                args.budget_gb,
                offload_to_cpu=args.offload_to_cpu,
            )
        if args.backend in {"bm25", "hybrid", "hybrid-rerank"}:
            if args.bm25_url:
                self.bm25 = RemoteBM25Retriever(args.bm25_url)
            elif args.bm25_index:
                self.bm25 = BM25Retriever(args.bm25_index)
            else:
                raise ValueError("BM25/hybrid backend requires --bm25-url or --bm25-index")
        if args.backend in {"rerank", "hybrid-rerank"}:
            self.reranker = load_reranker(
                reranker_type=args.reranker_type,
                model_path=args.reranker_model,
                batch_size=args.rerank_batch_size,
                device="cpu",
                max_length=args.rerank_max_length,
                instruction=args.rerank_instruction,
            )

    def _dedupe(self, candidates: list[Candidate]) -> list[Candidate]:
        if self.args.dedup == "none":
            return candidates
        seen: set[str] = set()
        output: list[Candidate] = []
        for candidate in candidates:
            if candidate.doc_id in seen:
                continue
            seen.add(candidate.doc_id)
            output.append(candidate)
        return output

    def _fuse(self, dense: list[Candidate], bm25: list[Candidate]) -> list[Candidate]:
        sources = {"dense": dense, "bm25": bm25}
        if self.args.fusion_method == "score":
            fused = calibrated_fusion(
                {k: [(c.doc_id, c.score) for c in rows] for k, rows in sources.items()},
                self.args.dense_weight,
            )
        else:
            fused = rrf_fuse(
                {k: [c.doc_id for c in rows] for k, rows in sources.items()},
                rank_constant=self.args.rrf_k,
                weights={"dense": self.args.dense_weight, "bm25": self.args.bm25_weight},
            )
        scores: dict[str, dict[str, float]] = {}
        for name, rows in sources.items():
            for item in rows:
                scores.setdefault(item.doc_id, {}).setdefault(name, item.score)
        return [Candidate(doc_id, score, ranks, scores[doc_id]) for doc_id, score, ranks in fused]

    def _rerank_candidates(self, inputs: list[Candidate], scores: list[float]) -> list[Candidate]:
        order = sorted(range(len(scores)), key=lambda idx: (-float(scores[idx]), idx))
        return [
            Candidate(
                inputs[idx].doc_id,
                float(scores[idx]),
                inputs[idx].source_rank,
                {**inputs[idx].source_scores, "rerank": float(scores[idx])},
            )
            for idx in order
        ]

    def retrieve(self, queries: list[str], topk: int) -> dict[str, Any]:
        started = time.perf_counter()
        dense_results = bm25_results = None
        rerank_scores_by_query = None
        dense_seconds = bm25_seconds = rerank_seconds = 0.0
        hybrid = self.args.backend in {"hybrid", "hybrid-rerank"}

        if self.dense is not None:
            depth = (
                self.args.rerank_candidate_depth
                if self.args.backend == "rerank"
                else (self.args.dense_depth if hybrid else topk)
            )
            dense_results, dense_seconds = self.dense.search(queries, depth)

        if self.bm25 is not None:
            depth = self.args.bm25_depth if hybrid else topk
            bm25_results, bm25_seconds = self.bm25.search(queries, depth)

        fusion_started = time.perf_counter()
        if hybrid:
            assert dense_results is not None and bm25_results is not None
            candidate_rows = [self._fuse(d, b) for d, b in zip(dense_results, bm25_results)]
        else:
            candidate_rows = dense_results if dense_results is not None else bm25_results
        assert candidate_rows is not None
        union_sizes = [len(rows) for rows in candidate_rows]
        fusion_seconds = time.perf_counter() - fusion_started

        if self.args.backend in {"rerank", "hybrid-rerank"} and self.reranker is not None:
            candidate_rows = [
                self._dedupe(rows)[: self.args.rerank_candidate_depth] for rows in candidate_rows
            ]
            rerank_started = time.perf_counter()
            all_pairs: list[tuple[str, str]] = []
            query_sizes: list[int] = []
            for q_idx, query in enumerate(queries):
                docs = [self.store.get(int(c.doc_id)) for c in candidate_rows[q_idx]]
                query_sizes.append(len(docs))
                all_pairs.extend((query, f"(Title: {d.title}) {d.text[:8000]}") for d in docs)

            try:
                self.reranker.model.to(self.device)
                flat_scores = self.reranker._predict(all_pairs)
            finally:
                if self.args.offload_to_cpu and self.device == "cuda":
                    self.reranker.model.to("cpu")
                    torch.cuda.empty_cache()

            rerank_scores_by_query = []
            offset = 0
            for size in query_sizes:
                rerank_scores_by_query.append(flat_scores[offset : offset + size])
                offset += size
            rerank_seconds = time.perf_counter() - rerank_started

        response = []
        for q_idx in range(len(queries)):
            candidates = candidate_rows[q_idx]
            if rerank_scores_by_query is not None:
                candidates = self._rerank_candidates(candidates, rerank_scores_by_query[q_idx])
            candidates = self._dedupe(candidates)[:topk]
            rows = []
            for rank, candidate in enumerate(candidates, 1):
                document = self.store.get(int(candidate.doc_id))
                rows.append(
                    {
                        "document": document.as_payload(),
                        "score": candidate.score,
                        "rank": rank,
                        "source_rank": candidate.source_rank,
                        "source_scores": candidate.source_scores,
                    }
                )
            response.append(rows)

        return {
            "result": response,
            "timing": {
                "dense_seconds": dense_seconds,
                "bm25_seconds": bm25_seconds,
                "rerank_seconds": rerank_seconds,
                "fusion_seconds": fusion_seconds,
                "total_seconds": time.perf_counter() - started,
            },
            "backend": self.args.backend,
            "candidate_counts": [
                {
                    "dense": len(dense_results[i]) if dense_results is not None else 0,
                    "bm25": len(bm25_results[i]) if bm25_results is not None else 0,
                    "union": union_sizes[i],
                    "reranked": len(candidate_rows[i]) if rerank_scores_by_query is not None else 0,
                }
                for i in range(len(queries))
            ],
        }


def build_app(service: RetrievalService) -> FastAPI:
    app = FastAPI(title="Search-R1 Retrieval & Rerank Service")

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "backend": service.args.backend,
            "corpus_docs": len(service.store),
        }

    @app.post("/retrieve")
    def retrieve_endpoint(request: QueryRequest):
        topk = request.topk or service.args.final_topk
        return service.retrieve(request.queries, topk)

    return app


def load_config_defaults(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    with open(config_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    svc = cfg.get("service", {})
    corpus = cfg.get("corpus", {})
    dense = cfg.get("dense", {})
    bm25 = cfg.get("bm25", {})
    reranker = cfg.get("reranker", {})
    fusion = cfg.get("fusion", {})
    defaults = {
        "host": svc.get("host"),
        "port": svc.get("port"),
        "backend": svc.get("backend"),
        "final_topk": svc.get("final_topk"),
        "rerank_candidate_depth": svc.get("dense_depth"),
        "dense_depth": svc.get("dense_depth"),
        "bm25_depth": svc.get("bm25_depth"),
        "corpus": corpus.get("jsonl_path"),
        "offsets": corpus.get("offsets_path"),
        "num_docs": corpus.get("num_docs"),
        "dense_index": dense.get("index_path"),
        "dense_model": dense.get("model_path"),
        "budget_gb": dense.get("budget_gb"),
        "offload_to_cpu": dense.get("offload_to_cpu"),
        "bm25_url": bm25.get("url"),
        "bm25_index": bm25.get("index_path"),
        "reranker_type": reranker.get("type"),
        "reranker_model": reranker.get("model_path"),
        "rerank_max_length": reranker.get("max_length"),
        "rerank_batch_size": reranker.get("batch_size"),
        "rerank_instruction": reranker.get("instruction"),
        "fusion_method": fusion.get("method"),
        "rrf_k": fusion.get("rrf_k"),
        "dense_weight": fusion.get("dense_weight"),
        "bm25_weight": fusion.get("bm25_weight"),
    }
    return {k: v for k, v in defaults.items() if v is not None}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)

    parser = argparse.ArgumentParser(description="Launch Search-R1 retrieval/rerank HTTP server.")
    parser.add_argument("--config", default=None, help="Optional YAML config file.")
    parser.add_argument("--backend", choices=["dense", "bm25", "hybrid", "rerank", "hybrid-rerank"])
    parser.add_argument("--corpus")
    parser.add_argument("--offsets")
    parser.add_argument("--dense-index", default=None)
    parser.add_argument("--dense-model", default=None)
    parser.add_argument("--num-docs", type=int, default=21015324)
    parser.add_argument("--budget-gb", type=float, default=1.8)
    parser.add_argument("--offload-to-cpu", action="store_true", default=True)
    parser.add_argument("--no-offload-to-cpu", dest="offload_to_cpu", action="store_false")
    parser.add_argument("--bm25-index", default=None)
    parser.add_argument("--bm25-url", default=None)
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument(
        "--reranker-type",
        choices=["bge_sequence_classifier", "qwen3_causal", "sentence_transformer"],
        default="bge_sequence_classifier",
    )
    parser.add_argument("--rerank-candidate-depth", type=int, default=20)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--rerank-max-length", type=int, default=512)
    parser.add_argument(
        "--rerank-instruction",
        default="Given a web search query, retrieve relevant passages that answer the query",
    )
    parser.add_argument("--dense-depth", type=int, default=50)
    parser.add_argument("--bm25-depth", type=int, default=50)
    parser.add_argument("--fusion-method", choices=["rrf", "score"], default="rrf")
    parser.add_argument("--rrf-k", type=int, default=10)
    parser.add_argument("--dense-weight", type=float, default=5.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--dedup", choices=["none", "id"], default="id")
    parser.add_argument("--final-topk", type=int, default=3)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    defaults = load_config_defaults(known.config)
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if not args.backend or not args.corpus or not args.offsets:
        parser.error("--backend, --corpus, and --offsets (via CLI or --config) are required")
    return args


def main() -> int:
    args = parse_args()
    service = RetrievalService(args)
    app = build_app(service)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
