"""Out-of-core disk-memmap exact inner-product search over FAISS IndexFlat files.

A FAISS IndexFlat binary consists of a small header followed by contiguous
float32 vectors of shape (num_docs, dim). By memory-mapping the vector payload
and scanning it in GPU-sized chunks, exact retrieval over a 60+ GB index runs
within 24 GB host RAM and 8 GB GPU VRAM without rebuilding the index.
"""

from __future__ import annotations

import os
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

DEFAULT_DIM = 768


def detect_faiss_flat_offset(index_path: str, num_docs: int, dim: int = DEFAULT_DIM) -> int:
    """Infer FAISS IndexFlat header byte length from total file size."""
    size = os.path.getsize(index_path)
    payload_bytes = num_docs * dim * 4
    offset = size - payload_bytes
    if not (0 < offset < 4096):
        raise ValueError(
            f"Unexpected FAISS header offset {offset} bytes "
            f"(file={size:,}, expected_payload={payload_bytes:,}); verify num_docs and dim."
        )
    return offset


class MemmapFlatSearch:
    """Exact inner-product top-k search via sequential chunked memmap streaming."""

    def __init__(
        self,
        index_path: str,
        num_docs: int,
        dim: int = DEFAULT_DIM,
        device: str | None = None,
    ):
        self.index_path = index_path
        self.num_docs = int(num_docs)
        self.dim = int(dim)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.offset = detect_faiss_flat_offset(index_path, self.num_docs, self.dim)
        self.mm = np.memmap(
            index_path,
            dtype=np.float32,
            mode="r",
            offset=self.offset,
            shape=(self.num_docs, self.dim),
        )

    def search(
        self,
        queries: np.ndarray,
        topk: int = 100,
        chunk_docs: int | None = None,
        budget_gb: float = 1.8,
        verbose: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact (scores, indices) of shape (num_queries, topk)."""
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"Expected queries shape (Q, {self.dim}), got {queries.shape}")
        n_q = queries.shape[0]
        if n_q == 0:
            return np.empty((0, topk), dtype=np.float32), np.empty((0, topk), dtype=np.int64)

        if chunk_docs is None:
            chunk_docs = int(budget_gb * (1024**3) / (4 * n_q))
            chunk_docs = max(1024, min(chunk_docs, 200_000))

        q_all = torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32)).to(self.device)
        best_s = torch.full((n_q, topk), -float("inf"), device=self.device, dtype=torch.float32)
        best_i = torch.zeros((n_q, topk), device=self.device, dtype=torch.long)

        started = time.perf_counter()
        for ci, start in enumerate(range(0, self.num_docs, chunk_docs)):
            stop = min(start + chunk_docs, self.num_docs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                block = torch.from_numpy(self.mm[start:stop]).to(self.device)
            scores = q_all @ block.T
            k_cur = min(topk, stop - start)
            tk_s, tk_i = torch.topk(scores, k_cur, dim=1)
            del scores, block

            merged_s = torch.cat([best_s, tk_s], dim=1)
            merged_i = torch.cat([best_i, tk_i + start], dim=1)
            best_s, selected = torch.topk(merged_s, topk, dim=1)
            best_i = torch.gather(merged_i, 1, selected)
            del merged_s, merged_i, tk_s, tk_i

            if verbose and ci % 10 == 0:
                elapsed = max(time.perf_counter() - started, 1e-9)
                rate = stop / elapsed
                print(f"[memmap_search] {stop:,}/{self.num_docs:,} docs ({rate:,.0f} docs/s)", flush=True)

        return best_s.cpu().numpy(), best_i.cpu().numpy()

    def close(self) -> None:
        mmap_obj = getattr(self.mm, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()

    def __enter__(self) -> MemmapFlatSearch:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
