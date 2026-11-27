from policy_rag.governance.audit import AuditLog
from policy_rag.governance.metadata import parse_metadata
from policy_rag.ingestion.chunker import chunk_document, split_sections, window_sentences
from policy_rag.ingestion.indexer import Indexer

META = parse_metadata(dict(
    doc_id="T-1", title="Test Policy", version="1.0", owner="hr@acme.com", owner_team="HR", approved_by="X",
    approval_status="approved", effective_date="2025-01-01", category="hr", topic="t", region="IN",
    classification="internal", allowed_roles=["*"], allowed_departments=["*"], tags=["alpha"],
))


def test_sections_keep_heading_path():
    body = "# Test Policy\n## A\ntext a\n### A1\ntext a1\n## B\ntext b\n"
    paths = [s.path for s in split_sections(body)]
    assert paths == ["A", "A > A1", "B"]


def test_long_sections_are_windowed_with_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    windows = window_sentences(text, max_words=50, overlap_words=10)
    assert len(windows) > 1
    assert windows[0].split(".")[-2] in windows[1]  # overlap carried forward


def test_chunks_have_contextual_header():
    chunks = chunk_document(META, "## Rules\nYou may carry forward 10 days.")
    assert chunks[0].embed_text.startswith("Test Policy (T-1 v1.0, Region IN) | Rules | Tags: alpha")
    assert chunks[0].text == "You may carry forward 10 days."


def test_incremental_reindex_and_audit(fresh_settings, policies_copy):
    audit = AuditLog(fresh_settings.path("audit_log"))
    indexer = Indexer(fresh_settings, audit)
    _, first = indexer.build()
    assert len(first.diff.added) == first.n_documents == 13

    _, second = indexer.build()
    assert not second.diff.changed and len(second.diff.unchanged) == 13

    # owner edits a document -> only that one is updated
    p = policies_copy / "hr-code-of-conduct.md"
    p.write_text(p.read_text().replace("USD 100", "USD 75"))
    # a new document with broken governance metadata -> rejected, audited
    (policies_copy / "broken.md").write_text("---\ndoc_id: BAD-1\ntitle: Bad\n---\n# Bad\ntext")
    idx, third = indexer.build()
    assert third.diff.updated == ["HR-POL-030@3.1"]
    assert third.rejected and third.rejected[0]["source"] == "broken.md"
    assert any("USD 75" in c.text for c in idx.chunks)

    events = [r["event"] for r in audit.read()]
    assert events.count("doc_added") == 13 and "doc_updated" in events and "doc_rejected" in events
    assert audit.verify()[0]

    # removing a document is detected
    (policies_copy / "hr-code-of-conduct.md").unlink()
    _, fourth = indexer.build()
    assert fourth.diff.removed == ["HR-POL-030@3.1"]


def test_index_reloads_from_disk(fresh_settings):
    built, _ = Indexer(fresh_settings).build()
    loaded = Indexer(fresh_settings).load()
    assert len(loaded.chunks) == len(built.chunks)
    q = "carry forward annual leave"
    assert (loaded.embedder.embed_query(q) == built.embedder.embed_query(q)).all()
