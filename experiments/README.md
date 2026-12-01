# Public Experimental Results Archive

This directory contains the reproducible baseline, alignment, retrieval, reranking, cross-domain generalization, and context-window scaling results for **Search-R1 (3B Base + GRPO)** on single-GPU consumer hardware (RTX 4070 Laptop 8 GB VRAM, 24 GB WSL2 RAM).

> **Scope Notice**: Only foundational reproduction, standard retrieval/reranking comparisons, and negative diagnostic findings are published here. Ongoing downstream test-time reasoning work is withheld pending publication.

## Files

- `results_summary.json`: Machine-readable summary of verified public experiments.
- `tables/reproduction_precision.csv`: Pre-alignment vs. aligned reproduction and 4-bit NF4 vs. 8-bit paired precision ablation (`n=4,000` NQ).
- `tables/retrieval_and_reranking.csv`: NQ 300-question rank-stratified pilot and NQ 1,000-question independent holdout results across Dense E5, BM25, Weighted RRF, Qwen3-Reranker-0.6B, and BGE-reranker-v2-m3.
- `tables/bge_paired_confirmation.csv`: Paired McNemar and bootstrap confirmation of `Dense E5 top-20 -> BGE top-3` across NQ 1,000, Seven-Source 725, and Full-NQ 3,610 reference.
- `tables/seven_source_breakdown.csv`: Per-dataset EM, F1, and mean search calls on the 725-question cross-domain benchmark.
- `tables/context_window_scaling.csv`: Top-K and observation token budget scaling (`K3/500` to `K10/2000`, `n=300` dev panel).
