"""Unit tests for CorpusStore random access and MemmapFlatSearch exact inner product."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from retrieval.corpus_store import CorpusStore
from retrieval.memmap_search import MemmapFlatSearch, detect_faiss_flat_offset


class CorpusAndMemmapTests(unittest.TestCase):
    def test_corpus_store_random_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            records = [
                {"contents": "First\nbody"},
                {"contents": "Second\nanother body"},
                {"contents": "Third\nlast"},
            ]
            corpus = root / "corpus.jsonl"
            with corpus.open("w", encoding="utf-8") as handle:
                for rec in records:
                    handle.write(json.dumps(rec) + "\n")

            offsets = [0]
            with corpus.open("rb") as handle:
                for _ in records[:-1]:
                    handle.readline()
                    offsets.append(handle.tell())
            offset_path = root / "offsets.npy"
            np.save(offset_path, np.asarray(offsets, dtype=np.int64))

            with CorpusStore(corpus, offset_path) as store:
                self.assertEqual(len(store), 3)
                self.assertEqual(store.get(1).contents, "Second\nanother body")
                self.assertEqual(store.get(2).title, "Third")
                self.assertEqual(store.get(0).text, "body")

    def test_memmap_flat_search_exact_parity(self) -> None:
        rng = np.random.default_rng(7)
        num_docs, dim = 64, 16
        vectors = rng.normal(size=(num_docs, dim)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        queries = vectors[:4].copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            idx_path = Path(tmpdir) / "synthetic_Flat.index"
            header = b"IxFI" + np.int32(dim).tobytes() + np.int32(num_docs).tobytes() + (b"\x00" * 33)
            idx_path.write_bytes(header + vectors.tobytes())

            self.assertEqual(detect_faiss_flat_offset(str(idx_path), num_docs, dim), 45)
            with MemmapFlatSearch(str(idx_path), num_docs=num_docs, dim=dim, device="cpu") as searcher:
                scores, indices = searcher.search(queries, topk=5, chunk_docs=16)

            expected_scores = queries @ vectors.T
            expected_top5 = np.argsort(-expected_scores, axis=1)[:, :5]
            np.testing.assert_array_equal(indices, expected_top5)
            for row in range(4):
                self.assertEqual(int(indices[row, 0]), row)
                self.assertAlmostEqual(float(scores[row, 0]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
