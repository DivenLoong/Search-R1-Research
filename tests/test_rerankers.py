"""Unit tests for reranker adapters (tie-breaking, isolation, logit scoring)."""

from __future__ import annotations

import sys
import types
import unittest

import torch

from retrieval.rerankers import SentenceTransformerCrossEncoder, yes_no_probability


class _FakeCrossEncoder:
    def __init__(self, model_name_or_path, max_length=None):
        self.model_name_or_path = model_name_or_path
        self.max_length = max_length
        self.device = "cpu"

    def predict(self, pairs, batch_size=32):
        return [1.0 for _ in pairs]

    def to(self, device):
        self.device = device
        return self


class RerankersTests(unittest.TestCase):
    def make_reranker(self) -> SentenceTransformerCrossEncoder:
        return SentenceTransformerCrossEncoder(_FakeCrossEncoder("fake", max_length=1024), batch_size=2, device="cpu")

    def test_query_documents_do_not_cross_contaminate(self) -> None:
        reranker = self.make_reranker()
        docs = [
            [{"id": "a1", "contents": "A\ntext"}, {"id": "a2", "contents": "B\ntext"}],
            [{"id": "b1", "contents": "C\ntext"}],
        ]
        result = reranker.rerank(["q1", "q2"], docs)
        self.assertEqual([item["document"]["id"] for item in result[0]], ["a1", "a2"])
        self.assertEqual([item["document"]["id"] for item in result[1]], ["b1"])

    def test_duplicate_queries_remain_separate(self) -> None:
        reranker = self.make_reranker()
        docs = [[{"id": "a", "contents": "A\na"}], [{"id": "b", "contents": "B\nb"}]]
        result = reranker.rerank(["same", "same"], docs)
        self.assertEqual(result[0][0]["document"]["id"], "a")
        self.assertEqual(result[1][0]["document"]["id"], "b")

    def test_loader_passes_max_length_with_mocked_sentence_transformers(self) -> None:
        fake_mod = types.ModuleType("sentence_transformers")
        fake_mod.CrossEncoder = _FakeCrossEncoder
        old = sys.modules.get("sentence_transformers")
        sys.modules["sentence_transformers"] = fake_mod
        try:
            loaded = SentenceTransformerCrossEncoder.load("fake", batch_size=4, device="cpu", max_length=1024)
            self.assertEqual(loaded.model.max_length, 1024)
        finally:
            if old is not None:
                sys.modules["sentence_transformers"] = old
            else:
                sys.modules.pop("sentence_transformers", None)

    def test_yes_no_probability(self) -> None:
        logits = torch.full((2, 5), -100.0)
        logits[0, 3], logits[0, 4] = 2.0, 0.0
        logits[1, 3], logits[1, 4] = 0.0, 2.0
        prob = yes_no_probability(logits, yes_token_id=3, no_token_id=4)
        self.assertAlmostEqual(prob[0].item(), 0.880797, places=5)
        self.assertAlmostEqual(prob[1].item(), 0.119203, places=5)


if __name__ == "__main__":
    unittest.main()
