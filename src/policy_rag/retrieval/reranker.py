"""Second-stage reranking.

* ``CrossEncoderReranker`` - BAAI/bge-reranker-base reads (query, passage)
  jointly, which is far more precise than bi-encoder similarity. Scores are
  passed through a sigmoid so they live in [0, 1].
* ``LexicalReranker`` - dependency-free fallback: IDF-weighted query-term
  coverage + bigram phrase matches + section-title match, blended with the
  dense cosine so paraphrases ("minimum length" vs "at least 14 characters")
  still score.

The reranker score also drives *no-answer* behaviour: if nothing clears
``min_score`` the assistant says it doesn't know instead of guessing.
"""
from __future__ import annotations

import logging
import math
from typing import Protocol

from policy_rag.models import RetrievedChunk
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.text import tokenize

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str
    default_min_score: float

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    default_min_score = 0.15

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder  # lazy import

        self.name = f"ce:{model_name}"
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        logits = self.model.predict([(query, c.chunk.embed_text) for c in candidates])
        for c, z in zip(candidates, logits):
            c.scores["rerank"] = float(1 / (1 + math.exp(-float(z))))
        return sorted(candidates, key=lambda c: -c.scores["rerank"])


class LexicalReranker:
    name = "lexical+dense"
    default_min_score = 0.40

    def __init__(self, bm25: BM25Index, index=None, dense_weight: float = 0.45):
        self.bm25 = bm25
        self.index = index            # KnowledgeIndex, for dense cosine of every candidate
        self.dense_weight = dense_weight

    def score(self, query: str, text: str, section: str) -> float:
        q = tokenize(query)
        if not q:
            return 0.0
        q_terms = set(q)
        d_tokens = tokenize(text)
        d_terms = set(d_tokens)
        # idf^2 so the rare, informative term ("remote") dominates common ones ("day")
        weights = {t: self.bm25.term_idf(t) ** 2 for t in q_terms}
        total = sum(weights.values()) or 1.0
        coverage = sum(w for t, w in weights.items() if t in d_terms) / total

        q_bigrams = set(zip(q, q[1:]))
        d_bigrams = set(zip(d_tokens, d_tokens[1:]))
        phrase = len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0

        sec_terms = set(tokenize(section))
        section_hit = len(q_terms & sec_terms) / len(q_terms)

        return min(1.0, 0.70 * coverage + 0.20 * phrase + 0.10 * section_hit)

    def _dense(self, query: str, candidates: list[RetrievedChunk]) -> list[float]:
        if self.index is None:
            return [max(0.0, c.scores.get("dense", 0.0)) for c in candidates]
        qv = self.index.embedder.embed_query(query)
        pos = {ch.chunk_id: i for i, ch in enumerate(self.index.chunks)}
        return [max(0.0, float(self.index.vectors.matrix[pos[c.chunk.chunk_id]] @ qv)) for c in candidates]

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        dense = self._dense(query, candidates)
        w = self.dense_weight
        for c, d in zip(candidates, dense):
            lex = self.score(query, c.chunk.embed_text, c.chunk.section)
            c.scores["rerank"] = round((1 - w) * lex + w * d, 4)
        return sorted(candidates, key=lambda c: -c.scores["rerank"])


def build_reranker(backend: str, model: str, bm25: BM25Index, index=None) -> Reranker:
    backend = (backend or "auto").lower()
    if backend in ("auto", "cross-encoder", "ce"):
        try:
            return CrossEncoderReranker(model)
        except Exception as exc:
            if backend != "auto":
                raise
            log.info("cross-encoder unavailable (%s); using lexical reranker", exc)
    return LexicalReranker(bm25, index)
