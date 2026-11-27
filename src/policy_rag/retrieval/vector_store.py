"""Minimal persisted vector store (exact cosine search on numpy).

Exact search is fine up to ~100k chunks. Beyond that, implement the same
three methods on top of FAISS/HNSW, Qdrant, pgvector or Azure AI Search -
the pre-filter ``mask`` maps to their metadata filters.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, matrix: np.ndarray | None = None):
        self.matrix = matrix if matrix is not None else np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.matrix.shape[0])

    def search(self, query_vec: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        if len(self) == 0:
            return []
        sims = self.matrix @ query_vec.astype(np.float32)
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        k = min(k, int(np.isfinite(sims).sum()))
        if k <= 0:
            return []
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]

    def save(self, path: Path) -> None:
        np.save(path, self.matrix)

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        return cls(np.load(path))
