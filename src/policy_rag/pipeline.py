"""The orchestrator: one call per user turn.

    query
      -> injection screen ............ block + audit
      -> intent router ............... personal-data redirect / portal / discovery / QA
      -> query transform ............. standalone rewrite + decomposition + expansion
      -> per sub-query:
           governance + authz pre-filter (active version, clearance, role, dept)
           hybrid retrieval (BM25 + dense, RRF)
           cross-encoder rerank
      -> merge + relevance threshold ... no-answer if nothing relevant
      -> indirect-injection sanitisation
      -> conflict resolution
      -> contextual compression
      -> grounded generation + citation validation
      -> memory + audit
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import date
from pathlib import Path

import yaml

from policy_rag.config import Settings, load_settings
from policy_rag.conversation.memory import ConversationStore, Turn
from policy_rag.generation.generator import AnswerGenerator
from policy_rag.generation.llm import LLMClient, build_llm
from policy_rag.governance.audit import AuditLog
from policy_rag.guardrails.injection import InjectionGuard
from policy_rag.guardrails.intent import IntentRouter
from policy_rag.ingestion.indexer import Indexer, KnowledgeIndex
from policy_rag.models import (
    AssistantResponse, Citation, Intent, ResponseStatus, RetrievedChunk, User,
)
from policy_rag.retrieval.access import AccessPolicy, eligibility_mask
from policy_rag.retrieval.compression import ContextCompressor
from policy_rag.retrieval.conflict import ConflictResolver
from policy_rag.retrieval.hybrid import HybridRetriever
from policy_rag.retrieval.portal import PortalDirectory
from policy_rag.retrieval.query_transform import QueryTransformer
from policy_rag.retrieval.reranker import Reranker, build_reranker

log = logging.getLogger(__name__)

_LLM_UNSET = object()

REGION_NAMES = {"IN": ["india", "indian"], "US": ["united states", "usa", "u.s.", "america"],
                "UK": ["united kingdom", "uk", "britain"], "SG": ["singapore"]}


def mentions_region(query: str, region: str) -> bool:
    q = f" {query.lower()} "
    return any(f" {n} " in q or f" {n}?" in q for n in REGION_NAMES.get(region.upper(), [])) or f" {region.lower()} " in q


class UnknownUserError(KeyError):
    pass


def load_users(path: Path) -> dict[str, User]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {u["user_id"]: User.from_dict(u) for u in data.get("users", [])}


class PolicyAssistant:
    def __init__(self, settings: Settings | None = None, index: KnowledgeIndex | None = None,
                 llm: LLMClient | None | object = _LLM_UNSET, reranker: Reranker | None = None,
                 audit: AuditLog | None = None):
        self.s = settings or load_settings()
        self.audit = audit or AuditLog(self.s.path("audit_log"))
        self.indexer = Indexer(self.s, self.audit)
        self.index = index or self.indexer.load_or_build()
        self.users = load_users(self.s.path("users_file"))
        self.portal = PortalDirectory.load(self.s.path("portal_file"))

        llm_cfg = self.s.section("llm")
        self.llm = build_llm(llm_cfg.get("provider", "auto"), llm_cfg.get("model")) if llm is _LLM_UNSET else llm

        r = self.s.section("retrieval")
        self.final_top_k = int(r.get("final_top_k", 5))
        self.rerank_top_n = int(r.get("rerank_top_n", 12))
        self.router = IntentRouter()
        g = self.s.section("guardrails")
        self.guard = InjectionGuard(float(g.get("injection_block_threshold", 0.6)),
                                    float(g.get("injection_content_threshold", 0.5)))
        self.access = AccessPolicy()
        self.memory = ConversationStore(int(self.s.get("conversation", "max_turns", 6)))
        self._wire(reranker)
        self._r_cfg = r

    def _wire(self, reranker: Reranker | None = None) -> None:
        """(Re)build components that depend on the index."""
        r = self.s.section("retrieval")
        self.retriever = HybridRetriever(self.index, int(r.get("bm25_top_k", 20)), int(r.get("dense_top_k", 20)),
                                         int(r.get("rrf_k", 60)))
        self.reranker = reranker or build_reranker(self.s.get("reranker", "backend"), self.s.get("reranker", "model"),
                                                   self.index.bm25, self.index)
        min_score = r.get("min_rerank_score", "auto")
        self.min_score = self.reranker.default_min_score if min_score in (None, "auto") else float(min_score)
        self.compressor = ContextCompressor(self.index.bm25)
        sections: dict[str, set[str]] = {}
        for c in self.index.chunks:
            sections.setdefault(c.doc_key, set()).add(c.section)
        self.resolver = ConflictResolver(sections)
        self.transformer = QueryTransformer(self.llm, self.s.get("llm", "fast_model"))
        self.generator = AnswerGenerator(self.llm, self.index.bm25, int(self.s.get("llm", "max_tokens", 800)),
                                         float(self.s.get("llm", "temperature", 0.0)))

    # ------------------------------------------------------------ admin
    def reindex(self, force: bool = False, actor: str = "system") -> dict:
        index, report = self.indexer.build(force=force)
        self.index = index
        self._wire()
        self.audit.record("reindex_requested", actor=actor, force=force)
        return {
            "added": report.diff.added, "updated": report.diff.updated, "removed": report.diff.removed,
            "unchanged": len(report.diff.unchanged), "rejected": report.rejected,
            "n_documents": report.n_documents, "n_chunks": report.n_chunks, "embedder": report.embedder,
            "pii_documents": report.pii_documents,
        }

    def get_user(self, user_id: str) -> User:
        if user_id not in self.users:
            raise UnknownUserError(user_id)
        return self.users[user_id]

    # -------------------------------------------------------- retrieval
    def retrieve(self, query: str, user: User, as_of: date | None = None, sub_queries: list[str] | None = None,
                 top_k: int | None = None) -> list[RetrievedChunk]:
        as_of = as_of or date.today()
        mask = eligibility_mask(self.index.chunk_meta, user, self.index.registry.active_keys(as_of), self.access)
        merged: dict[str, RetrievedChunk] = {}
        queries = sub_queries or [query]
        per_query_k = max(2, (top_k or self.final_top_k) if len(queries) == 1 else (top_k or self.final_top_k) // len(queries) + 1)
        for sq in queries:
            candidates = self.retriever.retrieve(sq, mask, top_n=self.rerank_top_n)
            ranked = self.reranker.rerank(sq, candidates)
            # Applicability: a regional addendum for *another* region is down-weighted
            # unless the employee explicitly asks about that region.
            for it in ranked:
                reg = it.meta.region
                if reg != "global" and reg.upper() != user.region.upper() and not mentions_region(query, reg):
                    it.scores["rerank"] = it.score * 0.5
                    it.flags.append("other_region")
            ranked.sort(key=lambda it: -it.score)
            for it in ranked[:per_query_k]:
                if it.score < self.min_score:
                    continue
                prev = merged.get(it.chunk.chunk_id)
                if prev is None or it.score > prev.score:
                    it.scores["sub_query"] = queries.index(sq)  # type: ignore[assignment]
                    merged[it.chunk.chunk_id] = it
        out = sorted(merged.values(), key=lambda it: -it.score)
        return out[: (top_k or self.final_top_k) + (len(queries) - 1)]

    # ---------------------------------------------------------- main API
    def ask(self, query: str, user_id: str, session_id: str | None = None, as_of: date | None = None) -> AssistantResponse:
        t0 = time.perf_counter()
        user = self.get_user(user_id)
        session_id = session_id or str(uuid.uuid4())
        as_of = as_of or date.today()
        resp = self._ask(query, user, session_id, as_of)
        resp.latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        self.memory.add(session_id, user.user_id, Turn(query, resp.standalone_query or query, resp.answer,
                                                       [c.doc_id + "@" + c.version for c in resp.citations]))
        self.audit.record(
            "query", actor=user.user_id, session_id=session_id, intent=resp.intent.value, status=resp.status.value,
            query=query, standalone=resp.standalone_query, cited=[f"{c.doc_id}@{c.version}" for c in resp.citations],
            retrieved=[r["chunk_id"] for r in resp.retrieved], conflicts=len(resp.conflicts),
            warnings=resp.warnings, latency_ms=resp.latency_ms, as_of=as_of.isoformat(),
        )
        return resp

    def _ask(self, query: str, user: User, session_id: str, as_of: date) -> AssistantResponse:
        # 1. direct prompt injection
        verdict = self.guard.check_query(query)
        if self.guard.should_block(verdict):
            self.audit.record("injection_blocked", actor=user.user_id, rules=verdict.matched, score=verdict.score)
            return AssistantResponse(
                ResponseStatus.BLOCKED, Intent.POLICY_QA,
                "I can't help with that request. I can answer questions about Acme policies, help you find "
                "documents, or point you to the right portal.",
                warnings=[f"prompt_injection:{','.join(verdict.matched)}"],
            )

        # 2. intent routing
        route = self.router.route(query)
        if route.intent == Intent.PERSONAL_DATA:
            return self._personal_redirect(query, user)

        history = self.memory.history(session_id, user.user_id)
        tq = self.transformer.transform(query, [t.standalone for t in history])

        if route.intent == Intent.DOCUMENT_DISCOVERY:
            return self._discover(tq.standalone, user, as_of, tq.sub_queries)

        links = []
        if route.intent == Intent.PORTAL_NAVIGATION:
            links = [l.to_dict() for l, _ in self.portal.match(query, top_k=2)]

        # 3. retrieval
        items = self.retrieve(tq.standalone, user, as_of, tq.sub_queries)
        if not items:
            return self._no_answer(route.intent, tq, links)

        # 4. indirect injection sanitisation
        items, findings = self.guard.sanitize_chunks(items)
        warnings = [f"indirect_injection_stripped:{f['chunk_id']}" for f in findings]
        if findings:
            self.audit.record("indirect_injection_stripped", actor=user.user_id, findings=findings)

        # 5. conflicts, 6. compression
        items, conflicts = self.resolver.resolve(items, user)
        items = self.compressor.compress_all(tq.standalone, items)
        items, _ = self.guard.sanitize_chunks(items)  # defence in depth: re-scan the final context

        # 7. generation
        convo = []
        for t in history[-2:]:
            convo += [{"role": "user", "content": t.question}, {"role": "assistant", "content": t.answer or "(no answer)"}]
        gen = self.generator.generate(tq.standalone, items, conflicts, user, convo, tq.sub_queries)
        warnings += gen.warnings
        retrieved = self._debug(items)

        if gen.no_answer:
            resp = self._no_answer(route.intent, tq, links)
            resp.retrieved, resp.warnings = retrieved, warnings
            return resp

        citations = [self._citation(i, items[i - 1]) for i in gen.cited]
        status = ResponseStatus.NAVIGATION if links else ResponseStatus.ANSWERED
        answer = gen.answer
        if links:
            answer = f"You can do this in **{links[0]['name']}**: {links[0]['url']}\n\n" + answer
        return AssistantResponse(status, route.intent, answer, citations, conflicts, links=links,
                                 standalone_query=tq.standalone, sub_queries=tq.sub_queries,
                                 retrieved=retrieved, warnings=warnings)

    # ---------------------------------------------------------- handlers
    def _personal_redirect(self, query: str, user: User) -> AssistantResponse:
        matches = self.portal.match(query, personal_only=True, top_k=1)
        link = matches[0][0] if matches else next(l for l in self.portal.links if l.id == "personal-profile")
        self.audit.record("personal_data_redirect", actor=user.user_id, portal=link.id)
        return AssistantResponse(
            ResponseStatus.REDIRECTED, Intent.PERSONAL_DATA,
            f"For your security, I don't access personal records. You can see this in **{link.name}** "
            f"({link.url}) after signing in. {link.description}",
            links=[link.to_dict()],
        )

    def _discover(self, query: str, user: User, as_of: date, sub_queries: list[str]) -> AssistantResponse:
        items = self.retrieve(query, user, as_of, sub_queries, top_k=10)
        seen: dict[str, dict] = {}
        for it in items:
            m = it.meta
            if m.key not in seen:
                seen[m.key] = {
                    "doc_id": m.doc_id, "title": m.title, "version": m.version, "owner": m.owner,
                    "owner_team": m.owner_team, "effective_date": m.effective_date.isoformat(),
                    "expiry_date": m.expiry_date.isoformat() if m.expiry_date else None,
                    "region": m.region, "url": m.url, "matched_section": it.chunk.section,
                    "score": round(it.score, 3),
                }
        docs = list(seen.values())
        if not docs:
            return AssistantResponse(ResponseStatus.NO_ANSWER, Intent.DOCUMENT_DISCOVERY,
                                     "I couldn't find any documents you have access to on that topic.",
                                     standalone_query=query)
        lines = [f"- **{d['title']}** ({d['doc_id']} v{d['version']}, effective {d['effective_date']}) - owner {d['owner']}"
                 for d in docs]
        return AssistantResponse(ResponseStatus.DISCOVERY, Intent.DOCUMENT_DISCOVERY,
                                 "Here are the relevant documents:\n" + "\n".join(lines),
                                 documents=docs, standalone_query=query, sub_queries=sub_queries,
                                 retrieved=self._debug(items))

    def _no_answer(self, intent: Intent, tq, links: list[dict]) -> AssistantResponse:
        if links:
            return AssistantResponse(ResponseStatus.NAVIGATION, intent,
                                     f"You can do this in **{links[0]['name']}**: {links[0]['url']}",
                                     links=links, standalone_query=tq.standalone, sub_queries=tq.sub_queries)
        return AssistantResponse(
            ResponseStatus.NO_ANSWER, intent,
            "I couldn't find this in the policies available to you. Please contact People Operations "
            "(people-ops@acme.com) or raise a ticket on the IT Helpdesk, and the policy owner can help.",
            standalone_query=tq.standalone, sub_queries=tq.sub_queries,
        )

    @staticmethod
    def _citation(n: int, it: RetrievedChunk) -> Citation:
        m = it.meta
        snippet = it.context_text
        return Citation(n, m.doc_id, m.version, m.title, it.chunk.section, m.effective_date.isoformat(),
                        m.owner, m.url, snippet[:280] + ("..." if len(snippet) > 280 else ""))

    @staticmethod
    def _debug(items: list[RetrievedChunk]) -> list[dict]:
        return [{"chunk_id": it.chunk.chunk_id, "doc_id": it.meta.doc_id, "doc_key": it.meta.key,
                 "section": it.chunk.section, "scores": {k: round(float(v), 4) for k, v in it.scores.items()},
                 "flags": it.flags, "text": it.context_text} for it in items]
