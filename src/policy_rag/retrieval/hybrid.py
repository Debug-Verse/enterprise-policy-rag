"""Hybrid retrieval with Reciprocal Rank Fusion (RRF).

BM25 and dense retrieval fail differently: BM25 misses paraphrases ("WFH"
vs "remote work"), embeddings miss exact identifiers and numbers. RRF fuses
the two *rankings* (not the raw, incomparable scores):

    rrf(d) = sum_r 1 / (k + rank_r(d))
"""
from __future__ import annotations

import numpy as np

from policy_rag.ingestion.indexer import KnowledgeIndex
from policy_rag.models import RetrievedChunk


class HybridRetriever:
    def __init__(self, index: KnowledgeIndex, bm25_top_k: int = 20, dense_top_k: int = 20, rrf_k: int = 60):
        self.index = index
        self.bm25_top_k = bm25_top_k
        self.dense_top_k = dense_top_k
        self.rrf_k = rrf_k

    def sparse(self, query: str, mask: np.ndarray) -> list[tuple[int, float]]:
        scores = self.index.bm25.scores(query)
        scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[: self.bm25_top_k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    def dense(self, query: str, mask: np.ndarray) -> list[tuple[int, float]]:
        qv = self.index.embedder.embed_query(query)
        return self.index.vectors.search(qv, self.dense_top_k, mask)

    def retrieve(self, query: str, mask: np.ndarray, top_n: int = 12) -> list[RetrievedChunk]:
        if not mask.any():
            return []
        sparse_hits = self.sparse(query, mask)
        dense_hits = self.dense(query, mask)

        fused: dict[int, dict[str, float]] = {}
        for rank, (i, s) in enumerate(sparse_hits, start=1):
            fused.setdefault(i, {})["bm25"] = s
            fused[i]["rrf"] = fused[i].get("rrf", 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (i, s) in enumerate(dense_hits, start=1):
            fused.setdefault(i, {})["dense"] = s
            fused[i]["rrf"] = fused[i].get("rrf", 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda kv: -kv[1]["rrf"])[:top_n]
        return [
            RetrievedChunk(chunk=self.index.chunks[i], meta=self.index.chunk_meta[i], scores=dict(sc))
            for i, sc in ranked
        ]
