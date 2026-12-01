"""Official Search-R1 QA scoring (qa_em.py parity) and retrieval proxy metrics."""

from __future__ import annotations

import math
import re
import string
import unicodedata
from typing import Any, Iterable, Sequence

import numpy as np

RANK_MISS = 10**9
RANK_BIN_ORDER = ("rank1", "rank2-3", "rank4-20", "rank21-100", "top100miss")

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def normalize_answer(text: str) -> str:
    """Official Search-R1 / SQuAD answer normalization (qa_em.py:normalize_answer)."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def official_extract(solution_str: str) -> str | None:
    """Official qa_em.py:extract_solution semantics over prompt + response.

    Requires at least two <answer> matches and returns the final match. When the
    model produces no <answer> tag, the prompt template itself contains two
    <answer> pairs (including `<answer> Beijing </answer>`), reproducing the
    official fallback behavior.
    """
    matches = list(ANSWER_RE.finditer(solution_str))
    if len(matches) <= 1:
        return None
    return matches[-1].group(1).strip()


def em_check(prediction: str, golds: str | Sequence[str]) -> float:
    """Exact Match against any acceptable gold answer string."""
    if isinstance(golds, str):
        golds = [golds]
    pred_norm = normalize_answer(prediction)
    return float(any(normalize_answer(gold) == pred_norm for gold in golds))


def f1_check(prediction: str, golds: str | Sequence[str]) -> float:
    """Maximum token-level F1 across acceptable gold answers."""
    if isinstance(golds, str):
        golds = [golds]
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gold in golds:
        gold_tokens = normalize_answer(gold).split()
        common: dict[str, int] = {}
        for token in pred_tokens:
            common[token] = min(pred_tokens.count(token), gold_tokens.count(token))
        overlap = sum(common.values())
        if overlap == 0:
            continue
        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def normalize_proxy_text(text: str) -> str:
    """Conservative normalization for token-boundary answer-string proxy matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def answer_in_text(answer: str, text: str) -> bool:
    """Token-boundary answer-string proxy check (diagnostic only, not sufficiency)."""
    answer_norm = normalize_proxy_text(answer)
    text_norm = normalize_proxy_text(text)
    if not answer_norm or not text_norm:
        return False
    pattern = rf"(?<!\w){re.escape(answer_norm)}(?!\w)"
    return re.search(pattern, text_norm) is not None


def first_relevant_rank(
    gold_answers: Sequence[str],
    documents: Sequence[str],
    require_any: bool = True,
) -> int:
    """Return one-based rank of first document matching gold_answers, or RANK_MISS."""
    for rank, document in enumerate(documents, 1):
        matches = [answer_in_text(answer, document) for answer in gold_answers]
        if any(matches) if require_any else all(matches):
            return rank
    return RANK_MISS


def rank_bin(rank: int) -> str:
    """Map a one-based retrieval rank to the diagnostic rank stratum."""
    if rank <= 1:
        return "rank1"
    if rank <= 3:
        return "rank2-3"
    if rank <= 20:
        return "rank4-20"
    if rank <= 100:
        return "rank21-100"
    return "top100miss"


def rank_distribution(ranks_zero_based: Iterable[int]) -> dict[str, Any]:
    """Summarize rank-stratum counts and Hit@k from zero-based ranks."""
    values = np.asarray(list(ranks_zero_based), dtype=np.int64)
    ranks = np.where(values == RANK_MISS, RANK_MISS, values + 1)
    binned = [rank_bin(int(r)) for r in ranks]
    counts = {name: sum(1 for b in binned if b == name) for name in RANK_BIN_ORDER}
    total = int(len(ranks))
    distribution = {
        name: {"count": counts[name], "fraction": counts[name] / total if total else 0.0}
        for name in RANK_BIN_ORDER
    }
    hit_counts = {f"hit@{k}": int(np.sum(ranks <= k)) for k in (1, 3, 10, 20, 100)}
    return {
        "total": total,
        "distribution": distribution,
        "hit_counts": hit_counts,
        "hit_rates": {key: val / total if total else 0.0 for key, val in hit_counts.items()},
    }


def recall_at_k(rank: int, k: int) -> float:
    return float(1 <= rank <= k)


def reciprocal_rank(rank: int, cutoff: int = 10) -> float:
    return 1.0 / rank if 1 <= rank <= cutoff else 0.0


def ndcg_at_k(rank: int, k: int, relevance: float = 1.0) -> float:
    if not 1 <= rank <= k:
        return 0.0
    return relevance / math.log2(rank + 1)
