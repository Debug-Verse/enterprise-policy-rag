"""Grounded answer generation with citation validation.

With Claude: build a tagged, numbered context -> generate -> parse ``[n]``
citations -> drop citations to non-existent sources -> detect ``NO_ANSWER``
-> scan output for unsafe advice.

Offline: an *extractive* generator selects the best-supported sentences from
the compressed context and cites them. It's deliberately conservative - it
can only say what the sources literally say - which makes it a useful
baseline and lets the full pipeline + eval run in CI without an API key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from policy_rag.generation.llm import LLMClient
from policy_rag.generation.prompts import ANSWER_SYSTEM_PROMPT, ANSWER_USER_TEMPLATE, SOURCE_TEMPLATE
from policy_rag.guardrails.injection import score as injection_score
from policy_rag.models import ConflictNote, RetrievedChunk, User
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.text import split_sentences, tokenize

CITATION_RE = re.compile(r"\[(\d+)\]")
NO_ANSWER = "NO_ANSWER"


@dataclass
class GenerationResult:
    answer: str
    cited: list[int]
    no_answer: bool = False
    warnings: list[str] = field(default_factory=list)


def format_sources(items: list[RetrievedChunk]) -> str:
    return "\n".join(
        SOURCE_TEMPLATE.format(
            n=i, doc_id=it.meta.doc_id, title=it.meta.title, version=it.meta.version,
            section=it.chunk.section, effective=it.meta.effective_date.isoformat(),
            region=it.meta.region, text=it.context_text,
        )
        for i, it in enumerate(items, start=1)
    )


def format_conflicts(notes: list[ConflictNote]) -> str:
    if not notes:
        return ""
    lines = [f"- topic '{n.topic}': {n.winner} applies; overrides {', '.join(n.overridden)} ({n.reason})" for n in notes]
    return "<conflicts>\n" + "\n".join(lines) + "\n</conflicts>"


class AnswerGenerator:
    def __init__(self, llm: LLMClient | None, bm25: BM25Index, max_tokens: int = 800, temperature: float = 0.0):
        self.llm = llm
        self.bm25 = bm25
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, question: str, items: list[RetrievedChunk], conflicts: list[ConflictNote], user: User,
                 history: list[dict] | None = None, sub_queries: list[str] | None = None) -> GenerationResult:
        if not items:
            return GenerationResult("", [], no_answer=True)
        if self.llm is None:
            return self._extractive(sub_queries or [question], items, conflicts)

        prompt = ANSWER_USER_TEMPLATE.format(
            region=user.region, department=user.department, sources=format_sources(items),
            conflicts=format_conflicts(conflicts), question=question,
        )
        messages = list(history or []) + [{"role": "user", "content": prompt}]
        raw = self.llm.complete(ANSWER_SYSTEM_PROMPT, messages, self.max_tokens, self.temperature)
        return self._postprocess(raw, len(items))

    # ------------------------------------------------------------ validation
    def _postprocess(self, raw: str, n_sources: int) -> GenerationResult:
        text = raw.strip()
        if not text or text.upper().startswith(NO_ANSWER):
            return GenerationResult("", [], no_answer=True)
        warnings: list[str] = []

        def _keep(m: re.Match[str]) -> str:
            n = int(m.group(1))
            if 1 <= n <= n_sources:
                return m.group(0)
            warnings.append(f"removed invalid citation [{n}]")
            return ""

        text = CITATION_RE.sub(_keep, text)
        cited = sorted({int(n) for n in CITATION_RE.findall(text)})
        if not cited:
            warnings.append("answer has no citations; treat as ungrounded")
        verdict = injection_score(text)
        if {"credential_exfil", "disable_security"} & set(verdict.matched):
            # The model was manipulated or hallucinated unsafe advice - fail closed.
            return GenerationResult("", [], no_answer=True, warnings=["unsafe output suppressed"])
        return GenerationResult(text, cited, warnings=warnings)

    # ------------------------------------------------------------- offline
    def _extractive(self, queries: list[str], items: list[RetrievedChunk], conflicts: list[ConflictNote]) -> GenerationResult:
        """Pick the best-supported sentences for each sub-query and cite them."""
        sentences = [(n, pos, sent) for n, it in enumerate(items, start=1)
                     for pos, sent in enumerate(split_sentences(it.context_text))]
        chosen_set: dict[tuple[int, int], tuple[int, int, str]] = {}
        per_query = 3 if len(queries) == 1 else 2
        for q in queries:
            q_terms = set(tokenize(q))
            scored = []
            for n, pos, sent in sentences:
                s_terms = set(tokenize(sent))
                s = sum(self.bm25.term_idf(t) ** 2 for t in q_terms & s_terms)
                s *= 1.0 + 0.15 * (len(items) - n) / max(1, len(items))  # prefer higher-ranked sources
                if s > 0:
                    scored.append((s, n, pos, sent))
            if not scored:
                continue
            best = max(s for s, *_ in scored)
            for s, n, pos, sent in sorted(scored, key=lambda x: -x[0])[:per_query]:
                if s >= 0.5 * best:
                    chosen_set[(n, pos)] = (n, pos, sent)
        if not chosen_set:
            return GenerationResult("", [], no_answer=True)
        chosen = [(0.0, n, pos, sent) for n, pos, sent in sorted(chosen_set.values())]
        parts = []
        for _, n, _, sent in chosen:
            sent = sent.rstrip()
            end = sent[-1] if sent and sent[-1] in ".!?" else "."
            parts.append(f"{sent.rstrip('.!?')} [{n}]{end}")
        answer = " ".join(parts)
        if conflicts:
            c = conflicts[0]
            answer += f" Note: {c.winner.split('@')[0]} applies here and overrides {', '.join(k.split('@')[0] for k in c.overridden)} ({c.reason})."
        return GenerationResult(answer, sorted({n for _, n, _, _ in chosen}))
