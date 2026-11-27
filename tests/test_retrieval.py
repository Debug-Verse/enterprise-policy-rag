from datetime import date

from policy_rag.models import RetrievedChunk
from policy_rag.retrieval.access import AccessPolicy, eligibility_mask
from policy_rag.retrieval.query_transform import QueryTransformer, expand
from conftest import AS_OF


def keys(items):
    return [it.meta.key for it in items]


def test_hybrid_retrieval_finds_the_right_policy(assistant):
    user = assistant.get_user("emp_us")
    for q, expected in [
        ("What is the minimum password length?", "IT-POL-003@5.0"),
        ("hotel cap per night in high-cost cities", "FIN-POL-010@4.2"),
        ("HR-POL-040 escalation", "HR-POL-040@1.2"),          # exact ID -> sparse wins
        ("how long to resolve a complaint", "HR-POL-040@1.2"),  # synonym expansion
    ]:
        tq = assistant.transformer.transform(q)
        items = assistant.retrieve(tq.standalone, user, AS_OF, tq.sub_queries)
        assert items and items[0].meta.key == expected, (q, keys(items))


def test_rrf_scores_are_present(assistant):
    items = assistant.retrieve("annual leave days", assistant.get_user("emp_in"), AS_OF)
    assert all("rrf" in it.scores and "rerank" in it.scores for it in items)


def test_authorization_is_a_prefilter(assistant):
    idx = assistant.index
    active = idx.registry.active_keys(AS_OF)
    emp = eligibility_mask(idx.chunk_meta, assistant.get_user("emp_in"), active)
    mgr = eligibility_mask(idx.chunk_meta, assistant.get_user("mgr_in"), active)
    contractor = eligibility_mask(idx.chunk_meta, assistant.get_user("contractor"), active)
    conf = [i for i, m in enumerate(idx.chunk_meta) if m.doc_id == "HR-CONF-020"]
    assert conf and not emp[conf].any() and mgr[conf].all()
    # contractors (public clearance) only see public docs
    assert {idx.chunk_meta[i].doc_id for i in range(len(contractor)) if contractor[i]} == {"HR-POL-030"}


def test_access_policy_reasons(assistant):
    m = assistant.index.registry.get("HR-CONF-020@2026.1")
    ok, reason = AccessPolicy().can_access(assistant.get_user("emp_in"), m)
    assert not ok and "clearance" in reason


def test_expired_draft_and_superseded_are_never_retrieved(assistant):
    user = assistant.get_user("hr_admin")  # highest clearance - still must not see them
    for q in ["COVID international travel suspended", "purchase approval thresholds quotes", "carry forward 5 days"]:
        got = keys(assistant.retrieve(q, user, AS_OF))
        assert not {"FIN-POL-008@1.3", "FIN-POL-011@0.9", "HR-POL-001@2.0"} & set(got), (q, got)


def test_point_in_time_retrieval(assistant):
    user = assistant.get_user("emp_us")
    old = keys(assistant.retrieve("annual leave days per year", user, date(2024, 6, 1)))
    assert old and old[0] == "HR-POL-001@2.0" and "HR-POL-001@3.0" not in old


def test_regional_addendum_down_weighted_for_other_regions(assistant):
    items = assistant.retrieve("remote work days per week", assistant.get_user("emp_us"), AS_OF)
    assert items[0].meta.doc_id == "HR-POL-002"


def test_query_decomposition_and_followups():
    t = QueryTransformer(llm=None)
    tq = t.transform("What is the hotel cap and when must I submit receipts?")
    assert len(tq.sub_queries) == 2
    tq = t.transform("What about international travel?", history=["What is the meal per diem for domestic travel?"])
    assert "per diem" in tq.standalone and "international" in tq.standalone
    assert "remote work" in expand("how many wfh days")


def test_compression_keeps_relevant_sentences(assistant):
    user = assistant.get_user("emp_us")
    item: RetrievedChunk = assistant.retrieve("receipts required above", user, AS_OF)[0]
    out = assistant.compressor.compress("receipts required above", item)
    assert "USD 25" in out.compressed_text and len(out.compressed_text) <= len(item.chunk.text)
