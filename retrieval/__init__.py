"""Resource-constrained retrieval components compatible with Search-R1."""

from retrieval.corpus_store import CorpusStore, Document
from retrieval.fusion import calibrated_fusion, rrf_fuse
from retrieval.memmap_search import MemmapFlatSearch, detect_faiss_flat_offset

__all__ = [
    "CorpusStore",
    "Document",
    "MemmapFlatSearch",
    "calibrated_fusion",
    "detect_faiss_flat_offset",
    "rrf_fuse",
]
