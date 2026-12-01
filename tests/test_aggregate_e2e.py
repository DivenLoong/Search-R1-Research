"""Unit tests for E2E result aggregation and stratified rank-bin reweighting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.aggregate_e2e import load_results, summarize


class AggregateE2ETests(unittest.TestCase):
    def test_source_derivation_and_reweighting(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            panel = root / "panel.jsonl"
            results = root / "results.jsonl"
            panel.write_text(
                json.dumps({"row_index": 7, "qid": "nq:test_7", "panel": "pilot300", "e5_rank_bin": "rank1"})
                + "\n",
                encoding="utf-8",
            )
            results.write_text(
                json.dumps({"row_index": 7, "em": 1.0, "f1": 1.0, "turns_used": 2, "search_calls": 1, "retrieval_seconds": 0.1})
                + "\n",
                encoding="utf-8",
            )
            frame = load_results(str(results), str(panel))
            self.assertEqual(frame.loc[0, "source"], "nq")
            summary = summarize(frame)
            self.assertEqual(summary["total"], 1)
            self.assertAlmostEqual(summary["em"], 1.0)
            self.assertAlmostEqual(summary["em_weighted_nq"], 1.0)


if __name__ == "__main__":
    unittest.main()
