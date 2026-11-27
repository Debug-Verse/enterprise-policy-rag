"""PII detection, classification and redaction.

Runs at ingestion time so personal data never reaches the index, the LLM
context, or an answer. Functional mailboxes (hr-policy@acme.com) are
allow-listed because they are business contact points, not personal data.

For production, swap the regexes for Microsoft Presidio or a cloud DLP API;
the interface (detect / redact / classify) stays the same.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "PHONE": re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s-]?)?\(?\d(?:[\s\-.)]{0,2}\d){9,11}(?!\w)"),
    "AADHAAR": re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b"),
    "EMPLOYEE_ID": re.compile(r"\bEMP-\d{4,6}\b"),
}

# Identifiers that make a document "high" sensitivity on their own.
HIGH_RISK = {"AADHAAR", "PAN", "SSN", "CREDIT_CARD"}


@dataclass
class PIIFinding:
    pii_type: str
    value: str
    start: int
    end: int


class PIIScanner:
    def __init__(self, allowlist: list[str] | None = None):
        self.allowlist = [re.compile(p, re.IGNORECASE) for p in (allowlist or [])]

    def _allowed(self, pii_type: str, value: str) -> bool:
        return pii_type == "EMAIL" and any(p.match(value) for p in self.allowlist)

    def detect(self, text: str) -> list[PIIFinding]:
        findings: list[PIIFinding] = []
        taken: list[tuple[int, int]] = []
        # Most specific patterns first so a card number isn't also a phone.
        order = ["CREDIT_CARD", "AADHAAR", "PAN", "SSN", "EMPLOYEE_ID", "EMAIL", "PHONE"]
        for pii_type in order:
            for m in PII_PATTERNS[pii_type].finditer(text):
                if any(m.start() < e and m.end() > s for s, e in taken):
                    continue
                value = m.group(0)
                if self._allowed(pii_type, value):
                    continue
                if pii_type == "PHONE" and sum(ch.isdigit() for ch in value) < 10:
                    continue  # avoid matching amounts / years
                findings.append(PIIFinding(pii_type, value, m.start(), m.end()))
                taken.append((m.start(), m.end()))
        return sorted(findings, key=lambda f: f.start)

    def redact(self, text: str) -> tuple[str, list[str]]:
        """Replace PII with typed placeholders. Returns (text, pii_types)."""
        findings = self.detect(text)
        out, last = [], 0
        for f in findings:
            out.append(text[last:f.start])
            out.append(f"[REDACTED_{f.pii_type}]")
            last = f.end
        out.append(text[last:])
        return "".join(out), sorted({f.pii_type for f in findings})

    @staticmethod
    def sensitivity(pii_types: list[str]) -> str:
        if not pii_types:
            return "none"
        return "high" if HIGH_RISK & set(pii_types) else "low"

    def summarize(self, text: str) -> dict[str, int]:
        return dict(Counter(f.pii_type for f in self.detect(text)))
