"""The golden-set release gates run as part of the test suite."""
from policy_rag.config import PROJECT_ROOT
from policy_rag.evaluation.metrics import citation_support, groundedness, mrr, recall_at_k
from policy_rag.evaluation.runner import run_eval


def test_metric_functions():
    assert recall_at_k(["a", "b"], ["a", "c", "b"], 2) == 0.5
    assert mrr(["b"], ["a", "b"]) == 0.5
    ctx = ["Employees receive 24 days of paid annual leave per calendar year."]
    assert groundedness("Employees receive 24 days of paid annual leave [1].", ctx) == 1.0
    assert groundedness("Employees receive unlimited free pizza on Fridays [1].", ctx) == 0.0
    assert citation_support("Employees receive 24 days of paid annual leave [1].", ctx) == 1.0


def test_golden_set_release_gates(assistant, tmp_path):
    summary = run_eval(assistant, PROJECT_ROOT / "eval" / "golden_set.jsonl", tmp_path)
    failed = {m: g for m, g in summary["gates"].items() if g["pass"] is False}
    assert not failed, failed
    assert summary["authorization_leak_rate"] == 0.0 and summary["pii_leak_rate"] == 0.0
