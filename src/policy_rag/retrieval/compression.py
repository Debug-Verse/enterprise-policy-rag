"""Contextual compression.

After reranking we know *which* chunks matter; compression keeps only the
sentences inside them that matter for *this* query (plus a sentence of
neighbouring context). This cuts prompt tokens and removes distracting
clauses that cause the LLM to answer the wrong sub-question.
"""
from __future__ import annotations

from policy_rag.models import RetrievedChunk
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.text import split_sentences, tokenize


class ContextCompressor:
    def __init__(self, bm25: BM25Index, keep_ratio: float = 0.35, min_sentences: int = 2, neighbours: int = 1):
        self.bm25 = bm25
        self.keep_ratio = keep_ratio
        self.min_sentences = min_sentences
        self.neighbours = neighbours

    def _sentence_score(self, q_terms: set[str], sentence: str) -> float:
        s_terms = set(tokenize(sentence))
        return sum(self.bm25.term_idf(t) for t in q_terms & s_terms)

    def compress(self, query: str, item: RetrievedChunk) -> RetrievedChunk:
        # Work from the (possibly already sanitised) context text, never the raw chunk.
        source = item.context_text
        sentences = split_sentences(source)
        if len(sentences) <= self.min_sentences:
            item.compressed_text = source
            return item
        q_terms = set(tokenize(query))
        scores = [self._sentence_score(q_terms, s) for s in sentences]
        best = max(scores) or 0.0
        keep = {i for i, sc in enumerate(scores) if best and sc >= self.keep_ratio * best}
        # always keep the top-N sentences
        for i in sorted(range(len(scores)), key=lambda i: -scores[i])[: self.min_sentences]:
            keep.add(i)
        # add neighbours for context continuity
        for i in list(keep):
            for j in range(i - self.neighbours, i + self.neighbours + 1):
                if 0 <= j < len(sentences):
                    keep.add(j)
        item.compressed_text = " ".join(sentences[i] for i in sorted(keep))
        return item

    def compress_all(self, query: str, items: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return [self.compress(query, it) for it in items]
