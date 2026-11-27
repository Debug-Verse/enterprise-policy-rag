# Architecture

## 1. Request flow

```mermaid
flowchart TD
    U[Employee] -->|query + identity| API[FastAPI /chat]
    API --> G1{Injection screen}
    G1 -- attack --> B[Refuse + audit]
    G1 -- ok --> R{Intent router}
    R -- personal data --> PD[Redirect to secure portal]
    R -- discovery --> DS[Document cards]
    R -- navigation / QA --> QT[Query transform<br/>rewrite + decompose + expand]
    QT --> F[Pre-filter<br/>active version + clearance + role + dept]
    F --> S[BM25] & D[Dense]
    S & D --> RRF[Reciprocal Rank Fusion]
    RRF --> RR[Cross-encoder rerank]
    RR --> TH{score >= threshold?}
    TH -- no --> NA[No-answer + owner contact]
    TH -- yes --> SAN[Strip indirect injection]
    SAN --> CR[Conflict resolution]
    CR --> CC[Contextual compression]
    CC --> LLM[Claude: grounded answer with citations]
    LLM --> V{Validate<br/>citations, NO_ANSWER, unsafe advice}
    V --> OUT[Answer + citations + conflict notes]
    OUT --> M[(Session memory)] & AU[(Hash-chained audit log)]
```

## 2. Ingestion & governance

```mermaid
flowchart LR
    SRC[Markdown + YAML front-matter] --> VAL{Metadata validation}
    VAL -- invalid --> REJ[Reject + audit]
    VAL -- valid --> DIFF{Content hash diff<br/>vs registry}
    DIFF -- unchanged --> REUSE[Reuse chunks + vectors]
    DIFF -- added/updated --> CH[Heading-aware chunking<br/>+ contextual header]
    CH --> PII[PII detect + redact]
    PII --> IDX[BM25 + vector index]
    REUSE --> IDX
    IDX --> REG[(Registry: all versions)]
    DIFF -- removed --> AUD[(Audit)]
```

Every document carries: `doc_id`, `version`, `owner` (accountable mailbox), `owner_team`,
`approved_by`, `approval_status` (draft / in_review / approved / retired), `effective_date`,
`expiry_date`, `classification` (public < internal < confidential < restricted),
`allowed_roles`, `allowed_departments`, `region`, `topic`, `precedence`, `overrides`, `supersedes`.

## 3. Key design decisions

| Decision | Why | Alternative considered |
|---|---|---|
| **Authorization as a retrieval pre-filter** | Unauthorized text never enters scoring, reranking, the prompt, citations or logs. Prompt-level "don't reveal X" is not a security control. | Post-filter results (leaks through ranking side-channels, empty answers) |
| **Keep every version; filter by `as_of`** | Current questions only see the governing version; auditors can ask "what applied on 2024-06-01?" | Delete old versions (loses history, breaks audit) |
| **Hybrid BM25 + dense with RRF** | Sparse catches IDs/numbers/acronyms, dense catches paraphrase; RRF fuses ranks without score calibration | Weighted score sum (needs per-corpus tuning) |
| **Cross-encoder rerank + threshold** | Most precise relevance signal; the threshold drives abstention | LLM-only relevance (slow, costly) |
| **Deterministic conflict resolution** | Precedence is a *business rule* (overrides → jurisdiction → precedence → recency); the LLM is told the outcome, not asked to decide | Let the LLM reconcile (non-deterministic, unauditable) |
| **Section-level conflicts** | The India addendum overrides the global *allowance* section but the global "work from another country" rule still applies | Drop whole losing document |
| **PII redaction at ingestion** | PII never reaches index, prompt, answer or logs | Redact at answer time (already in prompt / logs) |
| **Personal-data questions are redirected, not answered** | The assistant isn't a system of record; rule-based routing fails closed | Let RAG try (hallucinated balances, privacy risk) |
| **Pluggable backends + offline mode** | CI and demos run without GPUs or API keys; production swaps in BGE + cross-encoder + Claude by config | Hard dependency on cloud services |
| **Hash-chained audit log** | Tamper evidence for regulated environments | Plain logs |

## 4. Production mapping

| Component here | Production equivalent |
|---|---|
| `VectorStore` (numpy) | Azure AI Search / OpenSearch / pgvector / Qdrant with metadata filters |
| `LSAEmbedder` | `BAAI/bge-small-en-v1.5` (built in), or a hosted embedding API |
| `LexicalReranker` | `BAAI/bge-reranker-base` (built in), or a hosted rerank API |
| `ConversationStore` | Redis with TTL |
| `X-User-Id` header | OIDC / JWT (Entra ID, Okta) claims → `User` |
| Regex `PIIScanner` | Microsoft Presidio / cloud DLP |
| `AuditLog` JSONL | WORM storage (S3 Object Lock) + SIEM |
| Markdown loader | SharePoint / Confluence / PDF connectors producing the same metadata |
| `cli reindex` | Event-driven re-index on document approval webhook + nightly expiry sweep |
