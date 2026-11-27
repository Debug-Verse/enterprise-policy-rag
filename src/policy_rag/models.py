"""Core domain models shared across the platform."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum, IntEnum
from typing import Any


class Classification(IntEnum):
    """Data classification levels, ordered so they can be compared."""

    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED = 3

    @classmethod
    def parse(cls, value: str | "Classification") -> "Classification":
        if isinstance(value, Classification):
            return value
        return cls[str(value).strip().upper()]


class ApprovalStatus(str, Enum):
    DRAFT = "draft"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    RETIRED = "retired"


class Intent(str, Enum):
    POLICY_QA = "policy_qa"
    DOCUMENT_DISCOVERY = "document_discovery"
    PORTAL_NAVIGATION = "portal_navigation"
    PERSONAL_DATA = "personal_data"


class ResponseStatus(str, Enum):
    ANSWERED = "answered"
    NO_ANSWER = "no_answer"
    BLOCKED = "blocked"            # prompt injection / policy violation
    REDIRECTED = "redirected"      # personal data -> secure portal
    DISCOVERY = "discovery"        # document list
    NAVIGATION = "navigation"      # portal link(s)


def parse_version(version: str) -> tuple[int, ...]:
    """'3.0' -> (3, 0); '2026.1' -> (2026, 1). Non-numeric parts sort as 0."""
    out = []
    for part in str(version).split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


@dataclass
class DocumentMetadata:
    """Governance metadata carried by every policy document (YAML front-matter)."""

    doc_id: str
    title: str
    version: str
    owner: str
    owner_team: str
    approved_by: str
    approval_status: ApprovalStatus
    effective_date: date
    expiry_date: date | None
    category: str
    topic: str
    region: str
    classification: Classification
    allowed_roles: list[str]
    allowed_departments: list[str]
    precedence: int = 50
    overrides: list[str] = field(default_factory=list)
    supersedes: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    url: str = ""
    source_path: str = ""
    content_hash: str = ""
    pii_types: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Unique version key, e.g. ``HR-POL-001@3.0``."""
        return f"{self.doc_id}@{self.version}"

    def is_active(self, as_of: date) -> bool:
        """Approved and inside its effective window on ``as_of``.

        Retired versions remain *valid for point-in-time queries* inside their
        historical window, so ``RETIRED`` is allowed when ``as_of`` is in range.
        """
        if self.approval_status not in (ApprovalStatus.APPROVED, ApprovalStatus.RETIRED):
            return False
        if as_of < self.effective_date:
            return False
        if self.expiry_date is not None and as_of > self.expiry_date:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["approval_status"] = self.approval_status.value
        d["classification"] = self.classification.name.lower()
        d["effective_date"] = self.effective_date.isoformat()
        d["expiry_date"] = self.expiry_date.isoformat() if self.expiry_date else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DocumentMetadata":
        d = dict(d)
        d["approval_status"] = ApprovalStatus(d["approval_status"])
        d["classification"] = Classification.parse(d["classification"])
        d["effective_date"] = date.fromisoformat(str(d["effective_date"]))
        d["expiry_date"] = date.fromisoformat(str(d["expiry_date"])) if d.get("expiry_date") else None
        return cls(**d)


@dataclass
class Chunk:
    chunk_id: str
    doc_key: str
    section: str
    position: int
    text: str                 # PII-redacted text shown to the LLM / user
    embed_text: str           # text with a contextual header used for indexing
    pii_types: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)


@dataclass
class User:
    user_id: str
    name: str
    roles: list[str]
    department: str
    region: str
    clearance: Classification

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "User":
        return cls(
            user_id=d["user_id"],
            name=d.get("name", d["user_id"]),
            roles=list(d.get("roles", [])),
            department=d.get("department", ""),
            region=d.get("region", "global"),
            clearance=Classification.parse(d.get("clearance", "internal")),
        )


@dataclass
class RetrievedChunk:
    chunk: Chunk
    meta: DocumentMetadata
    scores: dict[str, float] = field(default_factory=dict)
    compressed_text: str | None = None
    flags: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.scores.get("rerank", self.scores.get("rrf", 0.0))

    @property
    def context_text(self) -> str:
        # `is not None`: a chunk whose every sentence was stripped must stay empty,
        # never fall back to the original (possibly malicious) text.
        return self.compressed_text if self.compressed_text is not None else self.chunk.text


@dataclass
class Citation:
    index: int
    doc_id: str
    version: str
    title: str
    section: str
    effective_date: str
    owner: str
    url: str
    snippet: str


@dataclass
class ConflictNote:
    topic: str
    winner: str                 # doc key that applies
    overridden: list[str]       # doc keys that were set aside
    reason: str


@dataclass
class AssistantResponse:
    status: ResponseStatus
    intent: Intent
    answer: str
    citations: list[Citation] = field(default_factory=list)
    conflicts: list[ConflictNote] = field(default_factory=list)
    documents: list[dict[str, Any]] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)
    standalone_query: str = ""
    sub_queries: list[str] = field(default_factory=list)
    retrieved: list[dict[str, Any]] = field(default_factory=list)   # debug/eval
    warnings: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["intent"] = self.intent.value
        return d
