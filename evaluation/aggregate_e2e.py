#!/usr/bin/env python3
"""Aggregate per-question E2E JSONL results and run paired significance tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.stats import exact_mcnemar, paired_bootstrap_delta, wilson_interval

# Full-NQ (n=3,610) E5 rank-stratum counts used to reweight stratified panels.
NQ_RANK_BIN_POPULATION = {
    "rank1": 1903,
    "rank2-3": 574,
    "rank4-20": 599,
    "rank21-100": 172,
    "top100miss": 362,
}


def load_results(results_path: str, panel_path: str) -> pd.DataFrame:
    with open(panel_path, encoding="utf-8") as handle:
        panel = pd.DataFrame([json.loads(line) for line in handle])
    with open(results_path, encoding="utf-8") as handle:
        results = pd.DataFrame([json.loads(line) for line in handle])
    if "row_index" not in results:
        if len(results) != len(panel):
            raise ValueError("result lacks row_index and row count differs from panel")
        results["row_index"] = panel["row_index"].to_numpy()
    merged = panel.merge(results, on="row_index", how="left", validate="one_to_one")
    if merged["em"].isna().any():
        raise ValueError("panel rows missing from results")
    if "source" not in merged.columns and "qid" in merged.columns:
        merged["source"] = merged["qid"].astype(str).str.split(":", n=1).str[0]
    return merged


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    full = "panel" in frame and frame["panel"].eq("full_nq").any()
    weights = np.ones(len(frame), dtype=np.float64) / len(frame)
    if "panel" in frame and not full and "e5_rank_bin" in frame:
        if frame["e5_rank_bin"].isin(NQ_RANK_BIN_POPULATION).all():
            total_target = sum(NQ_RANK_BIN_POPULATION.values())
            counts = frame["e5_rank_bin"].value_counts()
            weights = np.array(
                frame["e5_rank_bin"].map(
                    lambda name: (NQ_RANK_BIN_POPULATION[name] / total_target) / counts[name]
                ),
                dtype=np.float64,
                copy=True,
            )
            weights = weights / weights.sum()

    em_values = frame["em"].to_numpy(dtype=float)
    f1_values = frame["f1"].to_numpy(dtype=float)
    summary: dict[str, Any] = {
        "total": len(frame),
        "em": float(em_values.mean()),
        "em_weighted_nq": float(np.sum(em_values * weights)),
        "f1": float(f1_values.mean()),
        "f1_weighted_nq": float(np.sum(f1_values * weights)),
        "em_wilson_unweighted_ci95": list(wilson_interval(int(em_values.sum()), len(em_values))),
        "turns_used_counts": {str(k): int(v) for k, v in frame["turns_used"].value_counts().sort_index().items()},
        "search_calls_mean": float(frame["search_calls"].mean()),
        "search_calls_p50": float(frame["search_calls"].quantile(0.5)),
        "search_calls_p95": float(frame["search_calls"].quantile(0.95)),
        "retrieval_seconds_p50": float(frame["retrieval_seconds"].quantile(0.5)),
        "retrieval_seconds_p95": float(frame["retrieval_seconds"].quantile(0.95)),
        "unresolved_all_turns": int((frame["turns_used"] == 0).sum()),
    }
    if "e5_rank_bin" in frame:
        summary["by_rank_bin"] = {
            str(name): {
                "total": len(group),
                "em": float(group["em"].mean()),
                "f1": float(group["f1"].mean()),
                "mean_search_calls": float(group["search_calls"].mean()),
            }
            for name, group in frame.groupby("e5_rank_bin")
        }
    if "source" in frame:
        summary["by_source"] = {
            str(name): {
                "total": len(group),
                "em": float(group["em"].mean()),
                "f1": float(group["f1"].mean()),
                "mean_search_calls": float(group["search_calls"].mean()),
            }
            for name, group in frame.groupby("source")
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Search-R1 evaluation results.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args()

    frame = load_results(args.results, args.panel)
    summary = summarize(frame)
    if args.baseline:
        baseline = load_results(args.baseline, args.panel).set_index("row_index")
        indexed = frame.set_index("row_index")
        common = indexed.index.intersection(baseline.index)
        treatment_sorted = indexed.loc[common]
        baseline_sorted = baseline.loc[common]
        summary["paired_vs_baseline"] = {
            "rows": len(common),
            "mcnemar_em": exact_mcnemar(
                baseline_sorted["em"].astype(bool).tolist(),
                treatment_sorted["em"].astype(bool).tolist(),
            ),
            "bootstrap_em_delta": paired_bootstrap_delta(
                baseline_sorted["em"].tolist(),
                treatment_sorted["em"].tolist(),
                args.seed,
            ),
            "bootstrap_f1_delta": paired_bootstrap_delta(
                baseline_sorted["f1"].tolist(),
                treatment_sorted["f1"].tolist(),
                args.seed,
            ),
        }

    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "aggregated_results.csv", index=False)
    with open(output / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
