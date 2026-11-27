# Learning Guide: every technique, where it lives, and how to talk about it

Read the code in this order; each step builds on the previous one.

| # | Concept | File | What to look at |
|---|---|---|---|
| 1 | Governance metadata & validation | `governance/metadata.py` | Required fields, fail-closed rejection |
| 2 | Versioning & lifecycle | `governance/registry.py`, `models.py::is_active` | One governing version per `doc_id` per date |
| 3 | PII classification & redaction | `governance/pii.py` | Pattern order, allow-listed functional mailboxes |
| 4 | Audit trail | `governance/audit.py` | Hash chaining and `verify()` |
| 5 | Structure-aware chunking | `ingestion/chunker.py` | Heading paths, sentence windows, contextual header |
| 6 | Incremental re-indexing | `ingestion/indexer.py` | Content-hash diff, vector cache |
| 7 | Sparse retrieval | `retrieval/bm25.py` | BM25 formula on numpy |
| 8 | Dense retrieval | `retrieval/embeddings.py` | BGE query prefix; LSA fallback |
| 9 | Fusion | `retrieval/hybrid.py` | Reciprocal Rank Fusion |
| 10 | Reranking + abstention | `retrieval/reranker.py`, `pipeline.py::retrieve` | Threshold → no-answer |
| 11 | Query transformation | `retrieval/query_transform.py` | Rewrite, decompose, expand |
| 12 | Authorization | `retrieval/access.py` | Pre-filter mask |
| 13 | Conflict resolution | `retrieval/conflict.py` | Rule order, section-level overrides |
| 14 | Contextual compression | `retrieval/compression.py` | Sentence selection + neighbours |
| 15 | Prompt-injection defence | `guardrails/injection.py` | Direct + indirect + output checks |
| 16 | Intent routing | `guardrails/intent.py` | Personal-data redirect fails closed |
| 17 | Grounded generation | `generation/prompts.py`, `generation/generator.py` | Tagged sources, `NO_ANSWER`, citation validation |
| 18 | Evaluation | `evaluation/metrics.py`, `evaluation/runner.py` | Metrics, release gates, held-out set |

## Exercises (good for deepening and for interview stories)

1. **Install the neural stack** (`pip install -e ".[neural]"`), re-run `make eval-holdout` and compare against the offline baseline. Write down which holdout failures the cross-encoder fixes.
2. **Turn on Claude** (`ANTHROPIC_API_KEY`), run `python -m policy_rag.cli eval --judge claude`, and compare the heuristic groundedness score with the Claude judge's score.
3. **Add a UK addendum** to the remote-work policy and write a test that a UK employee gets it, an India employee gets the India addendum, and a US employee gets the global policy.
4. **Swap the vector store** for FAISS or pgvector behind the same `search(query_vec, k, mask)` interface.
5. **Expand the golden set** to 100+ cases. Keep the holdout set separate and never tune thresholds on it.

## Interview questions this project prepares you for

**Why hybrid retrieval instead of only embeddings?**
Embeddings blur exact tokens: policy IDs, numbers, acronyms like MFA. BM25 catches those. RRF merges the two rankings without having to calibrate their scores (`retrieval/hybrid.py`).

**How do you stop the bot from leaking confidential documents?**
Authorization is a pre-filter on the candidate set, so unauthorized chunks are never scored, put in the prompt or cited. The eval suite has an `authorization_leak_rate` gate that must equal 0, and it counts *retrieved* chunks as leaks, not only cited ones.

**How do you handle two policies that disagree?**
Within one document, the registry keeps only the version in force on the date asked. Across documents, the conflict resolver applies explicit overrides, then jurisdiction, then precedence, then recency, all at section level. The LLM is told the outcome and asked to explain it, not to decide it.

**How do you know the system works?**
Two sets: a 46-case golden set used during development, and a 22-case held-out set never used for tuning. The metrics cover retrieval (recall@5, MRR), generation (correctness, groundedness, citation support), behaviour (no-answer precision/recall, false-abstention rate) and safety (injection block rate, authz and PII leak rates). CI fails if a safety gate fails.

**What about indirect prompt injection?**
`data/policies/it-kb-vpn-troubleshooting.md` contains a planted "ignore previous instructions" line. The sentence is stripped before generation. Sources are wrapped in tags and marked untrusted in the system prompt. The output is scanned for credential-sharing advice. A test caught a real bug: a fully stripped chunk was falling back to its original text (`models.py::context_text`).

**Why does the assistant refuse "what's my leave balance?"**
It isn't the system of record and shouldn't hold personal data. A rule-based router redirects those questions to the authenticated portal and audits the redirect.

**What would you change for 10 million documents?**
Use an ANN index with metadata filtering, store chunks in a document store, queue-driven incremental ingestion, a Redis session store, response caching keyed on (query, user entitlements, as_of), and asynchronous LLM calls with streaming.
