"""Dense embedding backends.

* ``SentenceTransformerEmbedder`` - production default (BAAI/bge-small-en-v1.5).
  BGE expects an instruction prefix on *queries* only.
* ``LSAEmbedder`` - TF-IDF (word + char n-grams) projected with truncated SVD.
  No downloads, runs anywhere; used in CI and when torch isn't installed.

Both return L2-normalised float32 vectors, so cosine == dot product.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class Embedder(Protocol):
    name: str
    stateless: bool  # True if vectors don't depend on the corpus (cacheable)

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def save(self, directory: Path) -> None: ...
    def load(self, directory: Path) -> None: ...


class SentenceTransformerEmbedder:
    stateless = True
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.name = f"st:{model_name}"
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:  # nothing to learn
        return None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = self.QUERY_PREFIX if "bge" in self.name.lower() else ""
        return self.embed_documents([prefix + text])[0]

    def save(self, directory: Path) -> None:
        return None

    def load(self, directory: Path) -> None:
        return None


class LSAEmbedder:
    """Latent Semantic Analysis: a dependency-light 'semantic' retriever.

    Character n-grams give robustness to typos and morphology ("reimburse" vs
    "reimbursement"); SVD captures co-occurrence (e.g. "wfh" ~ "remote").
    """

    stateless = False
    name = "lsa:tfidf-svd"

    def __init__(self, n_components: int = 192):
        self.n_components = n_components
        self.word_vec = None
        self.char_vec = None
        self.svd = None

    def fit(self, texts: list[str]) -> None:
        from scipy.sparse import hstack
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        x = hstack([self.word_vec.fit_transform(texts), self.char_vec.fit_transform(texts)]).tocsr()
        k = max(2, min(self.n_components, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=42)
        self.svd.fit(x)

    def _transform(self, texts: list[str]) -> np.ndarray:
        from scipy.sparse import hstack

        if self.svd is None:
            raise RuntimeError("LSAEmbedder must be fit() or load()ed before use")
        x = hstack([self.word_vec.transform(texts), self.char_vec.transform(texts)]).tocsr()
        return _normalize(self.svd.transform(x))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._transform(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._transform([text])[0]

    def save(self, directory: Path) -> None:
        with open(directory / "lsa.pkl", "wb") as fh:
            pickle.dump({"word": self.word_vec, "char": self.char_vec, "svd": self.svd}, fh)

    def load(self, directory: Path) -> None:
        # Only load pickles the indexer itself wrote into the private index dir.
        with open(directory / "lsa.pkl", "rb") as fh:
            obj = pickle.load(fh)  # noqa: S301
        self.word_vec, self.char_vec, self.svd = obj["word"], obj["char"], obj["svd"]


def build_embedder(backend: str = "auto", model: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    backend = (backend or "auto").lower()
    if backend in ("auto", "sentence-transformers", "st"):
        try:
            return SentenceTransformerEmbedder(model)
        except Exception as exc:  # ImportError, or model download failure
            if backend != "auto":
                raise
            log.info("sentence-transformers unavailable (%s); using LSA embedder", exc)
    return LSAEmbedder()
