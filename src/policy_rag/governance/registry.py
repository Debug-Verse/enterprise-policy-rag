"""Document registry: the system of record for versions and lifecycle.

The registry keeps *every* version of every document. Retrieval asks it
which versions are active on a given date, so:

* superseded versions never answer "current policy" questions, but
* "what was the carry-forward limit in 2024?" can still be answered from
  the version that was in force then (point-in-time retrieval).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from policy_rag.models import ApprovalStatus, DocumentMetadata, parse_version


@dataclass
class RegistryDiff:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


class DocumentRegistry:
    def __init__(self, docs: dict[str, DocumentMetadata] | None = None):
        self.docs: dict[str, DocumentMetadata] = docs or {}

    # ------------------------------------------------------------------ io
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v.to_dict() for k, v in sorted(self.docs.items())}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "DocumentRegistry":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls({k: DocumentMetadata.from_dict(v) for k, v in data.items()})

    # ------------------------------------------------------------- queries
    def get(self, key: str) -> DocumentMetadata:
        return self.docs[key]

    def versions(self, doc_id: str) -> list[DocumentMetadata]:
        vs = [m for m in self.docs.values() if m.doc_id == doc_id]
        return sorted(vs, key=lambda m: parse_version(m.version))

    def active_version(self, doc_id: str, as_of: date) -> DocumentMetadata | None:
        """Highest-version document that is active on ``as_of``."""
        active = [m for m in self.versions(doc_id) if m.is_active(as_of)]
        return active[-1] if active else None

    def active_keys(self, as_of: date) -> set[str]:
        """Exactly one version key per doc_id (the governing one) on ``as_of``."""
        keys = set()
        for doc_id in {m.doc_id for m in self.docs.values()}:
            v = self.active_version(doc_id, as_of)
            if v:
                keys.add(v.key)
        return keys

    # ------------------------------------------------------------ mutation
    def diff(self, incoming: dict[str, DocumentMetadata]) -> RegistryDiff:
        d = RegistryDiff()
        for key, meta in incoming.items():
            old = self.docs.get(key)
            if old is None:
                d.added.append(key)
            elif old.content_hash != meta.content_hash:
                d.updated.append(key)
            else:
                d.unchanged.append(key)
        d.removed = [k for k in self.docs if k not in incoming]
        return d

    # ---------------------------------------------------------- reporting
    def governance_report(self, as_of: date, warning_days: int = 45) -> dict[str, Any]:
        """Lifecycle health check that a knowledge owner would review weekly."""
        horizon = as_of + timedelta(days=warning_days)
        active = self.active_keys(as_of)
        report: dict[str, list[dict[str, Any]]] = {
            "active": [], "expiring_soon": [], "expired": [], "pending_approval": [],
            "superseded": [], "not_yet_effective": [],
        }
        for key, m in sorted(self.docs.items()):
            row = {
                "key": key, "title": m.title, "owner": m.owner, "status": m.approval_status.value,
                "effective_date": m.effective_date.isoformat(),
                "expiry_date": m.expiry_date.isoformat() if m.expiry_date else None,
                "classification": m.classification.name.lower(), "pii": m.pii_types,
            }
            if m.approval_status in (ApprovalStatus.DRAFT, ApprovalStatus.IN_REVIEW):
                report["pending_approval"].append(row)
            elif key in active:
                report["active"].append(row)
                if m.expiry_date and m.expiry_date <= horizon:
                    report["expiring_soon"].append(row)
            elif m.effective_date > as_of:
                report["not_yet_effective"].append(row)
            elif m.expiry_date and m.expiry_date < as_of and m.approval_status == ApprovalStatus.APPROVED:
                report["expired"].append(row)
            else:
                report["superseded"].append(row)
        report["as_of"] = as_of.isoformat()  # type: ignore[assignment]
        return report
