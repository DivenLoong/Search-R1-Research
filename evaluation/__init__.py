"""Official Search-R1 QA metrics, proxy diagnostics, and paired statistical tests."""

from evaluation.metrics import (
    RANK_BIN_ORDER,
    RANK_MISS,
    answer_in_text,
    em_check,
    f1_check,
    first_relevant_rank,
    ndcg_at_k,
    normalize_answer,
    official_extract,
    rank_bin,
    rank_distribution,
    recall_at_k,
    reciprocal_rank,
)
from evaluation.stats import exact_mcnemar, paired_bootstrap_delta, wilson_interval

__all__ = [
    "RANK_BIN_ORDER",
    "RANK_MISS",
    "answer_in_text",
    "em_check",
    "exact_mcnemar",
    "f1_check",
    "first_relevant_rank",
    "ndcg_at_k",
    "normalize_answer",
    "official_extract",
    "paired_bootstrap_delta",
    "rank_bin",
    "rank_distribution",
    "recall_at_k",
    "reciprocal_rank",
    "wilson_interval",
]
