from datetime import date

import pytest

from policy_rag.governance.audit import AuditLog
from policy_rag.governance.metadata import MetadataError, parse_metadata
from policy_rag.governance.pii import PIIScanner

BASE = dict(
    doc_id="X-1", title="T", version="1.0", owner="hr-policy@acme.com", owner_team="HR", approved_by="CHRO",
    approval_status="approved", effective_date="2025-01-01", expiry_date="2026-01-01", category="hr",
    topic="t", region="global", classification="internal", allowed_roles=["*"], allowed_departments=["*"],
)


def test_valid_metadata_parses():
    m = parse_metadata(dict(BASE))
    assert m.key == "X-1@1.0" and m.is_active(date(2025, 6, 1)) and not m.is_active(date(2026, 2, 1))


@pytest.mark.parametrize("patch,problem", [
    ({"owner": ""}, "owner"),
    ({"owner": "Priya"}, "accountable mailbox"),
    ({"expiry_date": "2024-01-01"}, "before effective_date"),
    ({"approved_by": ""}, "approved_by"),
    ({"classification": "top-secret"}, "classification"),
    ({"approval_status": "maybe"}, "approval_status"),
])
def test_invalid_metadata_is_rejected(patch, problem):
    with pytest.raises(MetadataError) as exc:
        parse_metadata({**BASE, **patch})
    assert problem in str(exc.value)


def test_drafts_are_never_active():
    m = parse_metadata({**BASE, "approval_status": "in_review", "approved_by": ""})
    assert not m.is_active(date(2025, 6, 1))


def test_registry_picks_governing_version(assistant):
    reg = assistant.index.registry
    assert reg.active_version("HR-POL-001", date(2026, 11, 27)).version == "3.0"
    assert reg.active_version("HR-POL-001", date(2024, 6, 1)).version == "2.0"
    assert reg.active_version("FIN-POL-008", date(2026, 11, 27)) is None      # expired
    assert reg.active_version("FIN-POL-011", date(2026, 11, 27)) is None      # draft


def test_governance_report(assistant):
    rep = assistant.index.registry.governance_report(date(2026, 11, 27), warning_days=45)
    keys = lambda section: {r["key"] for r in rep[section]}
    assert "FIN-POL-011@0.9" in keys("pending_approval")
    assert "FIN-POL-008@1.3" in keys("expired")
    assert "HR-POL-001@2.0" in keys("superseded")
    assert {"IT-POL-003@5.0", "HR-POL-040@1.2"} <= keys("expiring_soon")


def test_audit_chain_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(3):
        log.record("query", actor="u", n=i)
    assert log.verify() == (True, None)
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    lines[1] = lines[1].replace('"n": 1', '"n": 99')
    (tmp_path / "a.jsonl").write_text("\n".join(lines) + "\n")
    ok, bad = AuditLog(tmp_path / "a.jsonl").verify()
    assert not ok and bad == 2


def test_pii_redaction_and_allowlist():
    scanner = PIIScanner([r"^(hr|people)[\w.-]*@acme\.com$"])
    text, types = scanner.redact(
        "Mail people-ops@acme.com or kavya.nair@acme.com, call +91 98450 12345, EMP-48213, PAN ABCDE1234F")
    assert "people-ops@acme.com" in text
    assert "kavya.nair" not in text and "98450" not in text and "EMP-48213" not in text and "ABCDE1234F" not in text
    assert set(types) == {"EMAIL", "PHONE", "EMPLOYEE_ID", "PAN"}
    assert scanner.sensitivity(types) == "high"
    # money, dates and policy numbers are not PII
    assert scanner.redact("USD 50,000 on 2025-04-01, INR 18-26 lakh")[1] == []


def test_indexed_chunks_are_redacted(assistant):
    texts = " ".join(c.text for c in assistant.index.chunks)
    assert "98450" not in texts and "kavya.nair@acme.com" not in texts and "98860" not in texts
    assert assistant.index.registry.get("HR-CONF-020@2026.1").pii_types
