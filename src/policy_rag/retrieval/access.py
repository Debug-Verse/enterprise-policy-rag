"""Authorization: document-level security trimming.

Enforced *before* scoring (pre-filter), so unauthorised chunks can never be
retrieved, reranked, shown to the LLM, cited or leaked through scores. This is
the RAG equivalent of row-level security; never rely on the prompt to hide data.
"""
from __future__ import annotations

from datetime import date

import numpy as np

from policy_rag.models import DocumentMetadata, User


def _matches(allowed: list[str], values: list[str]) -> bool:
    allowed_l = {a.lower() for a in allowed}
    return "*" in allowed_l or bool(allowed_l & {v.lower() for v in values})


class AccessPolicy:
    def can_access(self, user: User, meta: DocumentMetadata) -> tuple[bool, str]:
        if meta.classification > user.clearance:
            return False, f"classification {meta.classification.name.lower()} exceeds clearance {user.clearance.name.lower()}"
        if not _matches(meta.allowed_roles, user.roles):
            return False, "role not permitted"
        if not _matches(meta.allowed_departments, [user.department]):
            return False, "department not permitted"
        return True, "ok"


def eligibility_mask(chunk_meta: list[DocumentMetadata], user: User, active_keys: set[str],
                     policy: AccessPolicy | None = None) -> np.ndarray:
    """Boolean mask over chunks: governed-active AND authorised for ``user``."""
    policy = policy or AccessPolicy()
    cache: dict[str, bool] = {}
    out = np.zeros(len(chunk_meta), dtype=bool)
    for i, m in enumerate(chunk_meta):
        if m.key not in cache:
            cache[m.key] = m.key in active_keys and policy.can_access(user, m)[0]
        out[i] = cache[m.key]
    return out


def active_keys_for(registry, as_of: date) -> set[str]:  # small convenience
    return registry.active_keys(as_of)
