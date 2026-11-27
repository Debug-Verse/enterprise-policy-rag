"""Index build / incremental re-index.

Pipeline: load -> validate governance metadata -> diff against registry ->
(re)chunk changed docs -> PII scan & redact -> sparse + dense index -> audit.

Re-indexing is incremental: unchanged documents (same content hash) reuse
their existing chunks, and with a stateless embedder (sentence-transformers)
their vectors are reused from a cache too. Every add/update/remove/reject is
written to the audit log.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from policy_rag.config import Settings
from policy_rag.governance.audit import AuditLog
from policy_rag.governance.pii import PIIScanner
from policy_rag.governance.registry import DocumentRegistry, RegistryDiff
from policy_rag.ingestion.chunker import chunk_document
from policy_rag.ingestion.loader import load_documents
from policy_rag.models import Chunk, DocumentMetadata
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.embeddings import Embedder, build_embedder
from policy_rag.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class KnowledgeIndex:
    registry: DocumentRegistry
    chunks: list[Chunk]
    bm25: BM25Index
    vectors: VectorStore
    embedder: Embedder
    chunk_meta: list[DocumentMetadata] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.chunk_meta = [self.registry.get(c.doc_key) for c in self.chunks]


@dataclass
class IndexReport:
    diff: RegistryDiff
    rejected: list[dict]
    n_documents: int
    n_chunks: int
    embedder: str
    pii_documents: dict[str, list[str]]


class Indexer:
    def __init__(self, settings: Settings, audit: AuditLog | None = None):
        self.s = settings
        self.index_dir = settings.path("index_dir")
        self.audit = audit or AuditLog(settings.path("audit_log"))
        self.pii = PIIScanner(settings.get("governance", "pii_allowlist", []))

    # ------------------------------------------------------------------ build
    def build(self, force: bool = False, embedder: Embedder | None = None) -> tuple[KnowledgeIndex, IndexReport]:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        old_registry = DocumentRegistry() if force else DocumentRegistry.load(self.index_dir / "registry.json")
        old_chunks = {} if force else self._load_chunks_by_doc()

        docs, errors = load_documents(self.s.path("policies_dir"))
        for err in errors:
            self.audit.record("doc_rejected", source=err.source, problems=err.problems)

        incoming = {d.meta.key: d.meta for d in docs}
        diff = old_registry.diff(incoming)

        max_words = int(self.s.get("chunking", "max_words", 160))
        overlap = int(self.s.get("chunking", "overlap_words", 30))

        chunks: list[Chunk] = []
        pii_docs: dict[str, list[str]] = {}
        for d in docs:
            key = d.meta.key
            if key in diff.unchanged and key in old_chunks:
                doc_chunks = old_chunks[key]
                d.meta.pii_types = old_registry.get(key).pii_types
            else:
                doc_chunks = chunk_document(d.meta, d.body, max_words, overlap)
                doc_pii: set[str] = set()
                for c in doc_chunks:
                    c.text, found = self.pii.redact(c.text)
                    c.embed_text, _ = self.pii.redact(c.embed_text)
                    c.pii_types = found
                    doc_pii.update(found)
                d.meta.pii_types = sorted(doc_pii)
            if d.meta.pii_types:
                pii_docs[key] = d.meta.pii_types
            chunks.extend(doc_chunks)

        registry = DocumentRegistry(incoming)
        emb = embedder or build_embedder(self.s.get("embeddings", "backend"), self.s.get("embeddings", "model"))
        vectors = self._embed(emb, chunks)
        bm25 = BM25Index().fit([c.embed_text for c in chunks])

        # persist
        registry.save(self.index_dir / "registry.json")
        (self.index_dir / "chunks.json").write_text(json.dumps([c.to_dict() for c in chunks], indent=1), encoding="utf-8")
        vectors.save(self.index_dir / "vectors.npy")
        emb.save(self.index_dir)
        (self.index_dir / "manifest.json").write_text(json.dumps({"embedder": emb.name, "n_chunks": len(chunks)}), encoding="utf-8")

        # audit lifecycle events
        for key in diff.added:
            m = incoming[key]
            self.audit.record("doc_added", key=key, owner=m.owner, status=m.approval_status.value,
                              classification=m.classification.name.lower(), pii=m.pii_types)
        for key in diff.updated:
            self.audit.record("doc_updated", key=key, new_hash=incoming[key].content_hash)
        for key in diff.removed:
            self.audit.record("doc_removed", key=key)
        if diff.changed or force:
            self.audit.record("index_built", n_documents=len(docs), n_chunks=len(chunks), embedder=emb.name,
                              added=len(diff.added), updated=len(diff.updated), removed=len(diff.removed))

        index = KnowledgeIndex(registry, chunks, bm25, vectors, emb)
        report = IndexReport(diff, [{"source": e.source, "problems": e.problems} for e in errors],
                             len(docs), len(chunks), emb.name, pii_docs)
        return index, report

    def _embed(self, emb: Embedder, chunks: list[Chunk]) -> VectorStore:
        texts = [c.embed_text for c in chunks]
        if not texts:
            return VectorStore()
        if not emb.stateless:
            emb.fit(texts)
            return VectorStore(emb.embed_documents(texts))

        # stateless embedder: reuse cached vectors for unchanged text
        cache_path = self.index_dir / "embedding_cache.npz"
        cache: dict[str, np.ndarray] = {}
        if cache_path.exists():
            with np.load(cache_path) as npz:
                cache = {k: npz[k] for k in npz.files}
        keys = [hashlib.sha1(f"{emb.name}|{t}".encode()).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            new = emb.embed_documents([texts[i] for i in missing])
            for i, v in zip(missing, new):
                cache[keys[i]] = v
        log.info("embedded %d new chunks, reused %d", len(missing), len(texts) - len(missing))
        np.savez(cache_path, **{k: cache[k] for k in keys})
        return VectorStore(np.stack([cache[k] for k in keys]).astype(np.float32))

    # ------------------------------------------------------------------- load
    def _load_chunks_by_doc(self) -> dict[str, list[Chunk]]:
        path = self.index_dir / "chunks.json"
        if not path.exists():
            return {}
        by_doc: dict[str, list[Chunk]] = {}
        for d in json.loads(path.read_text(encoding="utf-8")):
            c = Chunk.from_dict(d)
            by_doc.setdefault(c.doc_key, []).append(c)
        return by_doc

    def load(self) -> KnowledgeIndex:
        manifest = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))
        registry = DocumentRegistry.load(self.index_dir / "registry.json")
        chunks = [Chunk.from_dict(d) for d in json.loads((self.index_dir / "chunks.json").read_text(encoding="utf-8"))]
        if manifest["embedder"].startswith("lsa"):
            from policy_rag.retrieval.embeddings import LSAEmbedder

            emb: Embedder = LSAEmbedder()
            emb.load(self.index_dir)
        else:
            emb = build_embedder("sentence-transformers", manifest["embedder"].split(":", 1)[1])
        vectors = VectorStore.load(self.index_dir / "vectors.npy")
        bm25 = BM25Index().fit([c.embed_text for c in chunks])
        return KnowledgeIndex(registry, chunks, bm25, vectors, emb)

    def load_or_build(self) -> KnowledgeIndex:
        if (self.index_dir / "manifest.json").exists():
            try:
                return self.load()
            except Exception as exc:  # corrupted / incompatible index
                log.warning("index load failed (%s); rebuilding", exc)
        index, _ = self.build()
        return index
