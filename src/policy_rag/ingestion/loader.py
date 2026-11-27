"""Load governed Markdown documents from disk.

Each file is Markdown with YAML front-matter (see ``data/policies``). Add new
loaders (SharePoint, Confluence, PDF via unstructured/pypdf) by producing
the same ``LoadedDocument`` shape.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from policy_rag.governance.metadata import MetadataError, parse_metadata, split_frontmatter
from policy_rag.models import DocumentMetadata


@dataclass
class LoadedDocument:
    meta: DocumentMetadata
    body: str


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_documents(directory: Path) -> tuple[list[LoadedDocument], list[MetadataError]]:
    docs: list[LoadedDocument] = []
    errors: list[MetadataError] = []
    for path in sorted(directory.glob("**/*.md")):
        raw_text = path.read_text(encoding="utf-8")
        raw_meta, body = split_frontmatter(raw_text)
        rel = str(path.relative_to(directory))
        try:
            meta = parse_metadata(raw_meta, source=rel)
        except MetadataError as err:
            errors.append(err)
            continue
        meta.content_hash = content_hash(raw_text)
        docs.append(LoadedDocument(meta=meta, body=body))

    # Two files claiming the same doc_id@version is a governance error.
    seen: dict[str, str] = {}
    unique: list[LoadedDocument] = []
    for d in docs:
        if d.meta.key in seen:
            errors.append(MetadataError(d.meta.source_path, [f"duplicate version key {d.meta.key} (also in {seen[d.meta.key]})"]))
            continue
        seen[d.meta.key] = d.meta.source_path
        unique.append(d)
    return unique, errors
