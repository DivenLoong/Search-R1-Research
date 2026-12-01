"""Deterministic multi-source rank and score fusion helpers."""

from __future__ import annotations

from math import isfinite
from typing import Mapping, Sequence


def rrf_fuse(
    rankings: Mapping[str, Sequence[str]],
    rank_constant: int = 60,
    limit: int | None = None,
    weights: Mapping[str, float] | None = None,
) -> list[tuple[str, float, dict[str, int]]]:
    """Fuse ranked document ID lists via weighted Reciprocal Rank Fusion.

    Each document receives sum(weight / (rank_constant + rank)) over lists.
    Ties are broken deterministically by best source rank, then document ID.
    """
    if rank_constant < 1:
        raise ValueError("rank_constant must be >= 1")
    scores: dict[str, float] = {}
    source_ranks: dict[str, dict[str, int]] = {}
    for source, documents in rankings.items():
        source_weight = (weights or {}).get(source, 1.0)
        if source_weight < 0:
            raise ValueError("RRF weights must be non-negative")
        seen: set[str] = set()
        for rank, doc_id in enumerate(documents, 1):
            doc_id = str(doc_id)
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + source_weight / (rank_constant + rank)
            source_ranks.setdefault(doc_id, {})[source] = rank

    ordered = sorted(
        scores,
        key=lambda doc_id: (-scores[doc_id], min(source_ranks[doc_id].values()), doc_id),
    )
    if limit is not None:
        ordered = ordered[:limit]
    return [(doc_id, scores[doc_id], source_ranks[doc_id]) for doc_id in ordered]


def calibrated_fusion(
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    dense_weight: float = 0.8,
) -> list[tuple[str, float, dict[str, int]]]:
    """Fuse Dense and BM25 scored lists using query-local min-max normalization."""
    if not 0.0 <= dense_weight <= 1.0:
        raise ValueError("dense_weight must be in [0, 1]")
    totals: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for source, weight in (("dense", dense_weight), ("bm25", 1.0 - dense_weight)):
        unique: dict[str, tuple[int, float]] = {}
        for rank, (doc_id, score) in enumerate(rankings.get(source, ()), 1):
            if not isfinite(score):
                raise ValueError("non-finite retrieval score")
            unique.setdefault(str(doc_id), (rank, float(score)))
        if not unique:
            continue
        low = min(score for _, score in unique.values())
        high = max(score for _, score in unique.values())
        for doc_id, (rank, score) in unique.items():
            scaled = (score - low) / (high - low) if high > low else 0.0
            totals[doc_id] = totals.get(doc_id, 0.0) + weight * scaled
            ranks.setdefault(doc_id, {})[source] = rank

    ordered = sorted(totals, key=lambda doc_id: (-totals[doc_id], min(ranks[doc_id].values()), doc_id))
    return [(doc_id, totals[doc_id], ranks[doc_id]) for doc_id in ordered]
