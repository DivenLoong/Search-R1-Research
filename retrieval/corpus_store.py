"""Random-access JSONL corpus reader backed by a precomputed byte-offset table."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Document:
    """Normalized passage container matching Search-R1 retrieval payloads."""

    doc_id: str
    title: str
    text: str

    @property
    def contents(self) -> str:
        return f"{self.title}\n{self.text}" if self.text else self.title

    def as_payload(self, **extra: Any) -> dict[str, Any]:
        payload = {
            "id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "contents": self.contents,
        }
        payload.update(extra)
        return payload


class CorpusStore:
    """Thread-safe O(1) document lookup over multi-gigabyte JSONL corpora."""

    def __init__(self, corpus_path: str | Path, offsets_path: str | Path):
        self.corpus_path = str(corpus_path)
        self.offsets = np.load(str(offsets_path), mmap_mode="r")
        self._handle = open(self.corpus_path, "rb")
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return int(len(self.offsets))

    def get(self, doc_id: int) -> Document:
        """Fetch a single passage by zero-based corpus line index."""
        doc_id = int(doc_id)
        if doc_id < 0 or doc_id >= len(self):
            raise IndexError(f"doc_id {doc_id} outside [0, {len(self)})")
        with self._lock:
            self._handle.seek(int(self.offsets[doc_id]))
            line = self._handle.readline()
        payload = json.loads(line)
        contents = str(payload["contents"])
        pieces = contents.split("\n", 1)
        title = pieces[0]
        text = pieces[1] if len(pieces) > 1 else ""
        return Document(str(doc_id), title, text)

    def get_many(self, doc_ids: list[int]) -> list[Document]:
        """Fetch multiple passages sequentially while preserving order."""
        return [self.get(doc_id) for doc_id in doc_ids]

    def close(self) -> None:
        self._handle.close()
        mmap_obj = getattr(self.offsets, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()

    def __enter__(self) -> CorpusStore:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
