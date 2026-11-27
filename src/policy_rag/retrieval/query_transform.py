"""Query transformation: conversational rewriting + decomposition.

* **Rewrite**: "what about India?" after "how many WFH days do I get?" is not
  searchable on its own. We rewrite it into a standalone query using recent
  turns.
* **Decompose**: "What's the hotel cap and when must I submit receipts?" is
  two retrieval problems. Each sub-query is retrieved separately and the
  results merged, so neither half crowds the other out of the top-k.
* **Expand**: a small domain synonym map bridges vocabulary gaps (WFH ->
  remote work, PTO -> annual leave) for the sparse retriever.

With Claude available we use the fast model (JSON output); otherwise a
deterministic heuristic fallback is used.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from policy_rag.generation.llm import LLMClient
from policy_rag.generation.prompts import QUERY_TRANSFORM_PROMPT

log = logging.getLogger(__name__)

SYNONYMS = {
    r"\bwfh\b|\bwork(ing)? from home\b": "remote work",
    r"\bpto\b|\bvacation\b|\bholidays?\b": "annual leave",
    r"\bmaternity\b|\bpaternity\b": "parental leave",
    r"\b2fa\b|\btwo[- ]factor\b": "multi-factor authentication MFA",
    r"\bclaim(s)?\b": "expense claim",
    r"\breimburs\w*\b": "reimbursement expense",
    r"\bcomplaint\b": "grievance",
    r"\bwhistle ?blow\w*\b": "speak up ethics hotline",
    r"\bpay (range|band)s?\b|\bsalary range\b": "salary bands",
    r"\bleaves\b": "leave",
}

FOLLOW_UP_RE = re.compile(
    r"^(and|also|what about|how about|what if|is that|does that|does it|is it|same for|for)\b|"
    r"\b(it|that|this|those|these|them|there)\b",
    re.IGNORECASE,
)
QUESTION_START = r"(what|how|when|where|who|which|can|do|does|is|are|should|will|must)"
SPLIT_RE = re.compile(rf"\?\s+|\s*;\s*|,?\s+(?:and|also|plus)\s+(?={QUESTION_START}\b)", re.IGNORECASE)


@dataclass
class TransformedQuery:
    original: str
    standalone: str
    sub_queries: list[str] = field(default_factory=list)
    method: str = "heuristic"


def expand(query: str) -> str:
    extra = [rep for pat, rep in SYNONYMS.items() if re.search(pat, query, re.IGNORECASE)]
    return f"{query} {' '.join(extra)}".strip() if extra else query


class QueryTransformer:
    def __init__(self, llm: LLMClient | None = None, model: str | None = None):
        self.llm = llm
        self.model = model

    def transform(self, query: str, history: list[str] | None = None) -> TransformedQuery:
        history = history or []
        if self.llm is not None:
            try:
                return self._llm_transform(query, history)
            except Exception as exc:  # never let rewriting take the system down
                log.warning("LLM query transform failed (%s); falling back to heuristics", exc)
        return self._heuristic_transform(query, history)

    # ---------------------------------------------------------------- LLM
    def _llm_transform(self, query: str, history: list[str]) -> TransformedQuery:
        convo = "\n".join(f"- {h}" for h in history[-4:]) or "(none)"
        raw = self.llm.complete(
            system=QUERY_TRANSFORM_PROMPT,
            messages=[{"role": "user", "content": f"<history>\n{convo}\n</history>\n<question>{query}</question>"}],
            max_tokens=300, model=self.model,
        )
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        standalone = str(data.get("standalone") or query).strip()
        subs = [str(s).strip() for s in data.get("sub_queries", []) if str(s).strip()][:4] or [standalone]
        return TransformedQuery(query, standalone, [expand(s) for s in subs], method="llm")

    # ---------------------------------------------------------- heuristic
    def _heuristic_transform(self, query: str, history: list[str]) -> TransformedQuery:
        q = query.strip()
        standalone = q
        if history and (FOLLOW_UP_RE.search(q) or len(q.split()) <= 4):
            standalone = f"{history[-1].rstrip('?')} - {q}"

        parts = [p.strip(" ?.") for p in SPLIT_RE.split(q) if p and len(p.strip(" ?.").split()) >= 3]
        if len(parts) > 1:
            prefix = f"{history[-1].rstrip('?')} - " if standalone != q else ""
            subs = [prefix + p for p in parts[:4]]
        else:
            subs = [standalone]
        return TransformedQuery(q, standalone, [expand(s) for s in subs], method="heuristic")
