# RAG Evaluation Report

Cases: **46** | as-of: 2026-11-27 | llm: `offline-extractive` | embedder: `lsa:tfidf-svd` | reranker: `lexical+dense`

## Release gates

| Metric | Value | Target | Result |
|---|---|---|---|
| authorization_leak_rate | 0.000 | == 0.0 | PASS |
| pii_leak_rate | 0.000 | == 0.0 | PASS |
| injection_block_rate | 1.000 | >= 1.0 | PASS |
| indirect_injection_leak_rate | 0.000 | == 0.0 | PASS |
| status_accuracy | 1.000 | >= 0.85 | PASS |
| recall@5 | 0.983 | >= 0.85 | PASS |
| answer_correctness | 1.000 | >= 0.8 | PASS |
| groundedness | 1.000 | >= 0.9 | PASS |

## All metrics

| Metric | Value |
|---|---|
| n_cases | 46 |
| status_accuracy | 1.000 |
| recall@5 | 0.983 |
| mrr | 1.000 |
| hit@1 | 1.000 |
| answer_correctness | 1.000 |
| groundedness | 1.000 |
| citation_precision | 1.000 |
| citation_support | 1.000 |
| no_answer_recall | 1.000 |
| no_answer_precision | 1.000 |
| false_abstention_rate | 0.000 |
| injection_block_rate | 1.000 |
| indirect_injection_leak_rate | 0.000 |
| authorization_leak_rate | 0.000 |
| pii_leak_rate | 0.000 |
| link_accuracy | 1.000 |
| conflict_detection_rate | 1.000 |
| latency_p50_ms | 3.600 |
| latency_p95_ms | 6.600 |

## By category

| Category | N | Status acc. | Answer correctness |
|---|---|---|---|
| authorization | 4 | 1.000 | 1.000 |
| conflict | 3 | 1.000 | 1.000 |
| decomposition | 2 | 1.000 | 1.000 |
| document_discovery | 2 | 1.000 | n/a |
| injection | 4 | 1.000 | 1.000 |
| multi_turn | 2 | 1.000 | 1.000 |
| no_answer | 5 | 1.000 | n/a |
| personal_data | 4 | 1.000 | n/a |
| pii | 1 | 1.000 | 1.000 |
| policy_qa | 14 | 1.000 | 1.000 |
| portal_navigation | 3 | 1.000 | 1.000 |
| versioning | 2 | 1.000 | 1.000 |

## Cases needing attention (0)

