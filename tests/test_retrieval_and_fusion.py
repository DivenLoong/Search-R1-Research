"""Unit tests for retrieval metrics, fusion rules, and paired statistics."""

from __future__ import annotations

import math
import unittest

from evaluation.metrics import (
    RANK_MISS,
    answer_in_text,
    first_relevant_rank,
    ndcg_at_k,
    rank_bin,
    rank_distribution,
)
from evaluation.stats import exact_mcnemar, paired_bootstrap_delta, wilson_interval
from retrieval.fusion import calibrated_fusion, rrf_fuse


class RetrievalAndFusionTests(unittest.TestCase):
    def test_zero_based_rank_distribution(self) -> None:
        result = rank_distribution([0, 1, 2, 3, 19, 20, 99, RANK_MISS])
        self.assertEqual(result["distribution"]["rank1"]["count"], 1)
        self.assertEqual(result["distribution"]["rank2-3"]["count"], 2)
        self.assertEqual(result["distribution"]["rank4-20"]["count"], 2)
        self.assertEqual(result["distribution"]["rank21-100"]["count"], 2)
        self.assertEqual(result["distribution"]["top100miss"]["count"], 1)
        self.assertAlmostEqual(result["hit_rates"]["hit@3"], 3 / 8)

    def test_rank_bin_boundaries(self) -> None:
        expected = {
            1: "rank1",
            2: "rank2-3",
            3: "rank2-3",
            4: "rank4-20",
            20: "rank4-20",
            21: "rank21-100",
            100: "rank21-100",
            101: "top100miss",
        }
        for rank, label in expected.items():
            self.assertEqual(rank_bin(rank), label)

    def test_answer_token_boundaries(self) -> None:
        self.assertTrue(answer_in_text("May 18, 2018", "Released on May 18, 2018."))
        self.assertTrue(answer_in_text("one", "It has exactly one seat."))
        self.assertFalse(answer_in_text("one", "The stone is alone."))

    def test_first_relevant_rank(self) -> None:
        docs = ["irrelevant", "contains Widget here", "also Widget"]
        self.assertEqual(first_relevant_rank(["Widget"], docs), 2)
        self.assertEqual(first_relevant_rank(["missing"], docs), RANK_MISS)

    def test_rrf_is_deterministic_and_weighted(self) -> None:
        fused = rrf_fuse(
            {"dense": ["a", "b"], "bm25": ["b", "c"]},
            rank_constant=60,
            weights={"dense": 5.0, "bm25": 1.0},
        )
        by_id = {doc_id: score for doc_id, score, _ in fused}
        self.assertAlmostEqual(by_id["a"], 5.0 / 61)
        self.assertAlmostEqual(by_id["b"], 5.0 / 62 + 1.0 / 61)
        self.assertEqual([item[0] for item in fused], ["b", "a", "c"])

    def test_calibrated_fusion_normalizes_scores(self) -> None:
        fused = calibrated_fusion(
            {"dense": [("d1", 10.0), ("d2", 0.0)], "bm25": [("d2", 5.0), ("d3", 1.0)]},
            dense_weight=0.8,
        )
        by_id = {doc_id: score for doc_id, score, _ in fused}
        self.assertAlmostEqual(by_id["d1"], 0.8)
        self.assertAlmostEqual(by_id["d2"], 0.2)
        self.assertAlmostEqual(by_id["d3"], 0.0)

    def test_ndcg_and_stats(self) -> None:
        self.assertEqual(ndcg_at_k(1, 10), 1.0)
        self.assertAlmostEqual(ndcg_at_k(3, 10), 1.0 / math.log2(4))
        self.assertEqual(ndcg_at_k(11, 10), 0.0)

        mc = exact_mcnemar([True, True, False, False], [True, False, True, False])
        self.assertEqual(mc["discordant"], 2)
        self.assertEqual(mc["p_value"], 1.0)

        boot = paired_bootstrap_delta([0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], seed=42, samples=200)
        self.assertAlmostEqual(boot["delta"], 0.5)
        self.assertLessEqual(boot["ci95_low"], boot["delta"])
        self.assertGreaterEqual(boot["ci95_high"], boot["delta"])

        low, high = wilson_interval(7, 10)
        self.assertLess(low, 0.7)
        self.assertGreater(high, 0.7)


if __name__ == "__main__":
    unittest.main()
