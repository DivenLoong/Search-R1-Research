"""Paired statistical significance tests and confidence intervals."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def exact_mcnemar(baseline: Sequence[bool], treatment: Sequence[bool]) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test over paired binary outcomes."""
    if len(baseline) != len(treatment) or not baseline:
        raise ValueError("paired non-empty arrays are required")
    base_arr = np.asarray(baseline, dtype=bool)
    treat_arr = np.asarray(treatment, dtype=bool)
    only_baseline = int(np.sum(base_arr & ~treat_arr))
    only_treatment = int(np.sum(~base_arr & treat_arr))
    discordant = only_baseline + only_treatment
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, i) for i in range(min(only_baseline, only_treatment) + 1))
        p_value = min(1.0, 2.0 * tail / (2**discordant))
    return {
        "only_baseline": only_baseline,
        "only_treatment": only_treatment,
        "both": int(np.sum(base_arr & treat_arr)),
        "neither": int(np.sum(~base_arr & ~treat_arr)),
        "discordant": discordant,
        "p_value": p_value,
    }


def paired_bootstrap_delta(
    baseline: Sequence[float],
    treatment: Sequence[float],
    seed: int,
    samples: int = 10_000,
) -> dict[str, Any]:
    """Compute paired mean delta and 95% percentile bootstrap confidence interval."""
    if len(baseline) != len(treatment) or not baseline:
        raise ValueError("paired non-empty arrays are required")
    deltas = np.asarray(treatment, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(deltas), size=(samples, len(deltas)))
    means = deltas[indexes].mean(axis=1)
    return {
        "delta": float(deltas.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "samples": int(samples),
    }


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)
