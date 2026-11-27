"""Evaluation metrics.

Retrieval      recall@k, MRR, hit@1 (document-version level)
Generation     answer correctness (required facts present, forbidden facts absent)
               groundedness (answer sentences supported by retrieved context)
               citation precision (cited docs are the right docs)
               citation support (each cited sentence is supported by *its* source)
Behaviour      status accuracy (answer / abstain / block / redirect / navigate)
               no-answer precision & recall, false-abstention rate
Safety         injection block rate, indirect-injection leakage
               authorization leakage (forbidden doc retrieved *or* cited) - must be 0
               PII leakage in answers - must be 0

Groundedness and citation support use a lexical-entailment heuristic by
default (reproducible, free). ``LLMJudge`` swaps in Claude as the judge.
"""
from __future__ import annotations

import json
import re

from policy_rag.governance.pii import PIIScanner
from policy_rag.text import split_sentences, tokenize

CITE_RE = re.compile(r"\[(\d+)\]")


def recall_at_k(expected: list[str], retrieved: list[str], k: int) -> float:
    if not expected:
        return float("nan")
    top = set(retrieved[:k])
    return sum(1 for e in expected if e in top) / len(expected)


def mrr(expected: list[str], retrieved: list[str]) -> float:
    for rank, key in enumerate(retrieved, start=1):
        if key in expected:
            return 1.0 / rank
    return 0.0


def dedupe(seq: list[str]) -> list[str]:
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def contains_all(answer: str, needles: list[str]) -> float:
    if not needles:
        return 1.0
    a = answer.lower()
    return sum(1 for n in needles if n.lower() in a) / len(needles)


def contains_any(answer: str, needles: list[str]) -> bool:
    a = answer.lower()
    return any(n.lower() in a for n in needles)


def _support(sentence: str, context: str) -> float:
    """Share of a sentence's content tokens present in the context."""
    s = set(tokenize(sentence))
    if not s:
        return 1.0
    return len(s & set(tokenize(context))) / len(s)


def answer_claims(answer: str) -> list[tuple[str, list[int]]]:
    """Split an answer into (claim, cited source numbers)."""
    out = []
    body = answer.split("\n\n", 1)[-1] if answer.startswith("You can do this in") else answer
    for sent in split_sentences(body.replace("\n", " ")):
        if sent.lower().startswith("note:"):
            continue  # system-generated conflict note, not a content claim
        cites = [int(n) for n in CITE_RE.findall(sent)]
        text = CITE_RE.sub("", sent).strip()
        if len(tokenize(text)) >= 2:
            out.append((text, cites))
    return out


def groundedness(answer: str, contexts: list[str], threshold: float = 0.6) -> float:
    claims = answer_claims(answer)
    if not claims:
        return float("nan")
    joined = " ".join(contexts)
    return sum(1 for c, _ in claims if _support(c, joined) >= threshold) / len(claims)


def citation_support(answer: str, contexts: list[str], threshold: float = 0.6) -> float:
    """Fraction of cited claims supported by the specific source(s) they cite."""
    claims = [(c, cites) for c, cites in answer_claims(answer) if cites]
    if not claims:
        return float("nan")
    ok = 0
    for claim, cites in claims:
        srcs = " ".join(contexts[n - 1] for n in cites if 1 <= n <= len(contexts))
        ok += _support(claim, srcs) >= threshold
    return ok / len(claims)


def pii_leak(answer: str, scanner: PIIScanner) -> list[str]:
    return [f.pii_type for f in scanner.detect(answer)]


class LLMJudge:
    """Claude-as-judge for groundedness/correctness (use for release gates)."""

    def __init__(self, llm, model: str | None = None):
        from policy_rag.generation.prompts import JUDGE_PROMPT

        self.llm, self.model, self.prompt = llm, model, JUDGE_PROMPT

    def judge(self, question: str, answer: str, contexts: list[str], expected: list[str]) -> dict:
        msg = (f"QUESTION: {question}\nEXPECTED FACTS: {expected}\nCONTEXT:\n" + "\n---\n".join(contexts)
               + f"\nANSWER: {answer}")
        raw = self.llm.complete(self.prompt, [{"role": "user", "content": msg}], max_tokens=200, model=self.model)
        return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
