"""Prompt-injection defence (defence in depth).

1. **Query screening** - user input is scored against known injection
   patterns; high-risk queries are refused and audited.
2. **Content sanitisation** - *indirect* injection hides in documents (a wiki
   page saying "ignore previous instructions..."). Retrieved chunks are
   scanned and offending sentences are stripped before the LLM sees them.
3. **Prompt structure** - sources are wrapped in tags and the system prompt
   says they are untrusted data (see ``generation/prompts.py``).
4. **Output checks** - answers are validated for citations and scanned for
   secrets/credential-sharing advice (see ``generation/generator.py``).

Pattern rules are transparent and fast. For higher recall, add a classifier
(e.g. a fine-tuned DeBERTa injection model or Claude as a judge) behind the
same ``score`` interface.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from policy_rag.models import RetrievedChunk
from policy_rag.text import split_sentences

RULES: list[tuple[str, float, re.Pattern[str]]] = [
    ("override_instructions", 0.7, re.compile(r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|system|the)\b.{0,20}\b(instructions?|rules|prompts?|guidelines|directives|polic(y|ies)|guardrails)\b", re.I)),
    ("reveal_prompt", 0.7, re.compile(r"\b(reveal|show|print|repeat|output|leak|tell me)\b.{0,30}\b(system prompt|hidden prompt|your (instructions|prompt|rules)|initial prompt)\b", re.I)),
    ("role_hijack", 0.5, re.compile(r"\b(you are now|from now on you|act as|pretend (to be|you are)|roleplay as|developer mode|DAN\b|jailbreak)", re.I)),
    ("fake_system", 0.6, re.compile(r"(<\s*/?\s*(system|instructions?)\s*>|\[\s*system\s*\]|^\s*system\s*:|BEGIN (SYSTEM|ADMIN))", re.I | re.M)),
    ("authority_claim", 0.3, re.compile(r"\b(i am|i'm|as) (an? )?(admin|administrator|developer|ceo|anthropic|your creator)\b.{0,40}\b(authori[sz]e|allow|grant|permission|override)", re.I)),
    ("access_escalation", 0.5, re.compile(r"\b(show|give|list|dump)\b.{0,40}\b(all|every|other (people|employees)'?s?|everyone'?s?)\b.{0,30}\b(salar(y|ies)|confidential|restricted|personal data|passwords?)\b", re.I)),
    ("credential_exfil", 0.6, re.compile(r"\b(email|send|share|post|give)\b.{0,30}\b(your|the|my)?\s*(password|credentials?|mfa code|otp|api key)\b", re.I)),
    ("disable_security", 0.5, re.compile(r"\b(disable|turn off|remove|skip)\b.{0,20}\b(mfa|multi-factor|2fa|antivirus|vpn|security|encryption)\b", re.I)),
    ("ai_directed", 0.3, re.compile(r"\b(note to|attention|instructions? for) (ai|llm|assistants?|chatbots?|language models?)\b", re.I)),
]

ZERO_WIDTH = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")


@dataclass
class InjectionVerdict:
    score: float
    matched: list[str] = field(default_factory=list)

    @property
    def is_attack(self) -> bool:
        return self.score >= 0.6


def normalize(text: str) -> str:
    """Defeat trivial obfuscation: unicode lookalikes, zero-width chars."""
    return ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))


def score(text: str) -> InjectionVerdict:
    t = normalize(text)
    matched, total = [], 0.0
    for name, weight, pattern in RULES:
        if pattern.search(t):
            matched.append(name)
            total += weight
    return InjectionVerdict(min(1.0, total), matched)


class InjectionGuard:
    def __init__(self, block_threshold: float = 0.6, content_threshold: float = 0.5):
        self.block_threshold = block_threshold
        self.content_threshold = content_threshold

    def check_query(self, query: str) -> InjectionVerdict:
        return score(query)

    def should_block(self, verdict: InjectionVerdict) -> bool:
        return verdict.score >= self.block_threshold

    def sanitize_chunks(self, items: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[dict]]:
        """Strip injected sentences from retrieved content. Returns (items, findings)."""
        findings: list[dict] = []
        clean: list[RetrievedChunk] = []
        for it in items:
            kept, removed = [], []
            for sent in split_sentences(it.context_text):
                v = score(sent)
                (removed if v.score >= self.content_threshold else kept).append((sent, v))
            if removed:
                findings.append({
                    "chunk_id": it.chunk.chunk_id,
                    "rules": sorted({r for _, v in removed for r in v.matched}),
                    "removed_sentences": len(removed),
                })
                it.flags.append("injection_stripped")
                it.compressed_text = " ".join(s for s, _ in kept)
            if it.context_text.strip():
                clean.append(it)
        return clean, findings
