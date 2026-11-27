"""Front-matter parsing and governance metadata validation.

Every document must declare who owns it, who approved it, when it is
effective, when it expires and who may see it. Documents that fail
validation are rejected at ingestion (and the rejection is audited) rather
than silently indexed.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

import yaml

from policy_rag.models import ApprovalStatus, Classification, DocumentMetadata

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)

REQUIRED_FIELDS = [
    "doc_id", "title", "version", "owner", "owner_team", "approval_status",
    "effective_date", "category", "topic", "region", "classification",
    "allowed_roles", "allowed_departments",
]
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")


class MetadataError(ValueError):
    def __init__(self, source: str, problems: list[str]):
        self.source = source
        self.problems = problems
        super().__init__(f"{source}: " + "; ".join(problems))


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta = yaml.safe_load(m.group(1)) or {}
    return meta, m.group(2)


def _as_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def parse_metadata(raw: dict[str, Any], source: str = "<memory>") -> DocumentMetadata:
    """Validate raw front-matter and build :class:`DocumentMetadata`."""
    problems: list[str] = []

    for f in REQUIRED_FIELDS:
        if raw.get(f) in (None, "", []):
            problems.append(f"missing required field '{f}'")

    status = None
    try:
        status = ApprovalStatus(str(raw.get("approval_status", "")).lower())
    except ValueError:
        problems.append(f"invalid approval_status '{raw.get('approval_status')}'")

    classification = None
    try:
        classification = Classification.parse(raw.get("classification", ""))
    except KeyError:
        problems.append(f"invalid classification '{raw.get('classification')}'")

    try:
        effective = _as_date(raw.get("effective_date"))
        expiry = _as_date(raw.get("expiry_date"))
    except ValueError as exc:
        problems.append(f"invalid date: {exc}")
        effective = expiry = None

    if effective and expiry and expiry < effective:
        problems.append("expiry_date is before effective_date")

    owner = str(raw.get("owner", ""))
    if owner and not EMAIL_RE.match(owner):
        problems.append("owner must be an accountable mailbox (email address)")

    if status == ApprovalStatus.APPROVED and not raw.get("approved_by"):
        problems.append("approved documents must record 'approved_by'")

    if problems:
        raise MetadataError(source, problems)

    return DocumentMetadata(
        doc_id=str(raw["doc_id"]).strip(),
        title=str(raw["title"]).strip(),
        version=str(raw["version"]).strip(),
        owner=owner,
        owner_team=str(raw["owner_team"]),
        approved_by=str(raw.get("approved_by") or ""),
        approval_status=status,  # type: ignore[arg-type]
        effective_date=effective,  # type: ignore[arg-type]
        expiry_date=expiry,
        category=str(raw["category"]).lower(),
        topic=str(raw["topic"]).lower(),
        region=str(raw["region"]).upper() if str(raw["region"]).lower() != "global" else "global",
        classification=classification,  # type: ignore[arg-type]
        allowed_roles=_as_list(raw.get("allowed_roles")),
        allowed_departments=_as_list(raw.get("allowed_departments")),
        precedence=int(raw.get("precedence", 50)),
        overrides=_as_list(raw.get("overrides")),
        supersedes=_as_list(raw.get("supersedes")),
        tags=_as_list(raw.get("tags")),
        url=str(raw.get("url", "")),
        source_path=source,
    )
