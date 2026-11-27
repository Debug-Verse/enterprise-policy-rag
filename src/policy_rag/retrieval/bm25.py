"""BM25 (Okapi) sparse retrieval, implemented directly on numpy.

Sparse retrieval is what catches exact terms that embeddings blur: policy
IDs ("HR-POL-002"), acronyms ("MFA", "POSH") and numbers.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from policy_rag.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tfs: list[Counter[str]] = []
        self.doc_len = np.zeros(0)
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    def fit(self, texts: list[str]) -> "BM25Index":
        tokenized = [tokenize(t) for t in texts]
        self.doc_tfs = [Counter(toks) for toks in tokenized]
        self.doc_len = np.array([len(t) for t in tokenized], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(texts) else 0.0
        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            df.update(tf.keys())
        n = len(texts)
        # BM25+ style idf floor so very common terms never go negative.
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.doc_tfs))
        if not q or not self.doc_tfs:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avgdl or 1.0))
        for term in set(q):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.doc_tfs], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def term_idf(self, term: str) -> float:
        return self.idf.get(term, max(self.idf.values(), default=1.0))
