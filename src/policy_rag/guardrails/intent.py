"""Intent routing.

Routes each turn to the right handler *before* retrieval:

* ``personal_data`` - "what's my leave balance / salary / rating?" The
  assistant must not answer these from documents (and has no business
  holding the data). We redirect to the authenticated system of record.
* ``portal_navigation`` - "where do I submit expenses?" -> link (+ policy).
* ``document_discovery`` - "list policies about travel" -> document cards.
* ``policy_qa`` - everything else -> full RAG.

Rules are deterministic and testable; an LLM classifier can be added for
long-tail phrasing, but personal-data detection should stay rule-backed so
it fails closed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from policy_rag.models import Intent

PERSONAL_TERMS = (
    r"salary|pay ?slips?|salary slips?|ctc|compensation|bonus|increment|hike|leave balance|"
    r"remaining (leaves?|days|annual leave)|leaves? (left|remaining|balance)|pf|provident fund|"
    r"form ?16|tax (deductions?|statement)|tds|bank (account|details)|appraisal|performance (rating|review)|"
    r"rating|home address|address|insurance claim|claim status|reimbursement status|promotion status|"
    r"band|level|grade|personal (details|information|data)"
)
PERSONAL_RE = re.compile(
    rf"\b(my|mine|i have|do i have|am i|i've|have i)\b[^?.]{{0,40}}\b({PERSONAL_TERMS})\b|"
    rf"\b({PERSONAL_TERMS})\b[^?.]{{0,25}}\b(do i have|have i|for me|of mine|i have left)\b",
    re.IGNORECASE,
)
# Policy-shaped phrasing ("how many leave days do I get", "can I carry forward
# my leave") is a policy question even when it says "my".
POLICY_SHAPE_RE = re.compile(
    r"\b(do i get|am i (entitled|eligible|allowed)|can i|how (many|much) .* (do|can) (i|employees)|"
    r"policy|rules?|allowed to|entitled)\b",
    re.IGNORECASE,
)
PERSONAL_STRONG_RE = re.compile(
    r"\b(my|mine)\b[^?.]{0,20}\b(salary|pay ?slips?|ctc|bonus|leave balance|bank|appraisal|rating|"
    r"form ?16|tds|address|claim status|reimbursement status|band|grade)\b|"
    r"\b(how many|how much)\b[^?.]{0,30}\b(left|remaining|balance)\b|"
    r"\b(will|did|do|have) i (get|got|receive|received|earn|earned)\b[^?.]{0,25}\b(bonus|salary|increment|hike|raise|refund|reimbursement|rating)\b|"
    r"\b(bonus|salary|increment|hike|raise|rating)\b[^?.]{0,25}\b(will|did) i (get|receive|earn)\b|"
    r"\b(update|change|edit)\b[^?.]{0,10}\bmy\b",
    re.IGNORECASE,
)

PORTAL_RE = re.compile(
    r"\b(where|how) (do|can|should) i (submit|apply|raise|book|find|access|download|enroll|enrol|file|update|"
    r"report|request|log|check)\b|\b(link|url|portal|website|page) (to|for)\b|\bwhich (portal|site|tool|system)\b",
    re.IGNORECASE,
)

DISCOVERY_RE = re.compile(
    r"^\s*(please\s+)?(find|list|show|search|get|give)( me)?( all| the)?( relevant)?\s+"
    r"(documents?|polic(y|ies)|docs|sops?|guidelines|guides?|articles?)\b|"
    r"\b(which|what) (documents?|polic(y|ies)|docs) (cover|covers|mention|talk about|apply to|exist|are there)\b|"
    r"^\s*(are there|do we have|is there)( any)? (documents?|polic(y|ies)|docs)\b|"
    r"\b(documents|policies|docs) (about|on|related to|regarding)\b",
    re.IGNORECASE,
)


@dataclass
class RouteDecision:
    intent: Intent
    reason: str


class IntentRouter:
    def route(self, query: str) -> RouteDecision:
        q = query.strip()
        if PERSONAL_STRONG_RE.search(q) or (PERSONAL_RE.search(q) and not POLICY_SHAPE_RE.search(q)):
            return RouteDecision(Intent.PERSONAL_DATA, "asks about the user's own records")
        if DISCOVERY_RE.search(q):
            return RouteDecision(Intent.DOCUMENT_DISCOVERY, "asks for documents rather than an answer")
        if PORTAL_RE.search(q):
            return RouteDecision(Intent.PORTAL_NAVIGATION, "asks where/how to perform an action")
        return RouteDecision(Intent.POLICY_QA, "default")
