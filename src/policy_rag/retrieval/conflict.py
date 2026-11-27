"""Conflicting-policy resolution.

Two *different* documents can legitimately answer the same question
differently, e.g. the global Remote Work Policy (2 days/week) and the India
Addendum (3 days/week). Version conflicts (v2 vs v3 of one doc) are already
removed by the registry; this module handles cross-document conflicts.

Resolution order (first decisive rule wins):
  1. explicit ``overrides`` declared by the document owner
  2. jurisdiction: the user's region beats ``global``; other regions lose
  3. ``precedence`` (owner-assigned authority level)
  4. most recent ``effective_date``

Conflicts are resolved at *section* level: a losing chunk is only removed if
the winning document has a section on the same subject ("Remote Work
Allowance" vs "Remote Work Allowance"). Complementary sections of the losing
document (e.g. the global "Working From Another Country" rule, which the India
addendum doesn't restate) stay in context. Overridden chunks are reported as a
``ConflictNote`` so the answer can say *why* a rule applies.
"""
from __future__ import annotations

from collections import defaultdict

from policy_rag.models import ConflictNote, DocumentMetadata, RetrievedChunk, User
from policy_rag.text import tokenize


def _section_key(section: str) -> frozenset[str]:
    leaf = section.split(" > ")[-1]
    return frozenset(tokenize(leaf))


def _same_subject(a: frozenset[str], b: frozenset[str]) -> bool:
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= 0.5


def _region_rank(meta: DocumentMetadata, user: User) -> int:
    if meta.region == "global":
        return 1
    return 2 if meta.region.upper() == user.region.upper() else 0


class ConflictResolver:
    def __init__(self, sections_by_doc: dict[str, set[str]] | None = None):
        # doc key -> all section names in that document (from the index)
        self.sections_by_doc = sections_by_doc or {}

    def resolve(self, items: list[RetrievedChunk], user: User) -> tuple[list[RetrievedChunk], list[ConflictNote]]:
        by_topic: dict[str, list[RetrievedChunk]] = defaultdict(list)
        for it in items:
            by_topic[it.meta.topic].append(it)

        dropped: set[str] = set()   # chunk ids
        notes: list[ConflictNote] = []
        for topic, group in by_topic.items():
            metas = {it.meta.doc_id: it.meta for it in group}
            if len(metas) < 2:
                continue
            winner, reason = self._pick(list(metas.values()), user)
            winner_sections = {_section_key(s) for s in self.sections_by_doc.get(winner.key, set())}
            winner_sections |= {_section_key(it.chunk.section) for it in group if it.meta.key == winner.key}
            overridden: set[str] = set()
            for it in group:
                if it.meta.doc_id == winner.doc_id:
                    continue
                sk = _section_key(it.chunk.section)
                if any(_same_subject(sk, ws) for ws in winner_sections):
                    dropped.add(it.chunk.chunk_id)
                    overridden.add(it.meta.key)
            if overridden:
                notes.append(ConflictNote(topic=topic, winner=winner.key, overridden=sorted(overridden), reason=reason))

        kept = [it for it in items if it.chunk.chunk_id not in dropped]
        return kept, notes

    def _pick(self, metas: list[DocumentMetadata], user: User) -> tuple[DocumentMetadata, str]:
        ids = {m.doc_id for m in metas}
        # 1. explicit overrides (only if the overriding doc applies to this user)
        for m in metas:
            if set(m.overrides) & ids and _region_rank(m, user) > 0:
                others = [o for o in metas if o.doc_id != m.doc_id]
                if all(o.doc_id in m.overrides or _region_rank(o, user) < _region_rank(m, user) for o in others):
                    return m, f"{m.doc_id} explicitly overrides {', '.join(sorted(set(m.overrides) & ids))}" + (
                        f" for employees in {m.region}" if m.region != "global" else "")
        # 2-4. jurisdiction, precedence, recency
        ranked = sorted(metas, key=lambda m: (_region_rank(m, user), m.precedence, m.effective_date), reverse=True)
        top, second = ranked[0], ranked[1]
        if _region_rank(top, user) != _region_rank(second, user):
            reason = f"{top.doc_id} applies to your region ({user.region})" if top.region != "global" else \
                f"{top.doc_id} is the global policy; {second.doc_id} applies to {second.region} only"
        elif top.precedence != second.precedence:
            reason = f"{top.doc_id} has higher precedence ({top.precedence} vs {second.precedence})"
        else:
            reason = f"{top.doc_id} is the most recently effective ({top.effective_date.isoformat()})"
        return top, reason
