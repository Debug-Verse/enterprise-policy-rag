"""FastAPI service.

Run:  uvicorn policy_rag.api.main:app --reload

Auth: for the demo, the caller identity comes from the ``X-User-Id`` header
and is looked up in ``data/users.yaml``. In production replace
``current_user`` with OIDC/JWT validation (Entra ID, Okta) and map token
claims (roles, department, country, clearance) to ``User``. Nothing else
changes: authorization is enforced inside retrieval, not in the API layer.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from policy_rag import __version__
from policy_rag.models import User
from policy_rag.pipeline import PolicyAssistant, UnknownUserError
from policy_rag.retrieval.access import AccessPolicy

app = FastAPI(title="Enterprise Policy Intelligence API", version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def get_assistant() -> PolicyAssistant:
    return PolicyAssistant()


def current_user(x_user_id: str = Header(..., description="demo identity; replace with JWT auth"),
                 assistant: PolicyAssistant = Depends(get_assistant)) -> User:
    try:
        return assistant.get_user(x_user_id)
    except UnknownUserError:
        raise HTTPException(status_code=401, detail="unknown user")


def require_role(user: User, role: str) -> None:
    if role not in user.roles:
        raise HTTPException(status_code=403, detail=f"requires role '{role}'")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    as_of: date | None = Field(None, description="point-in-time policy lookup")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=20)
    as_of: date | None = None


@app.get("/health")
def health(assistant: PolicyAssistant = Depends(get_assistant)) -> dict[str, Any]:
    return {"status": "ok", "version": __version__, "chunks": len(assistant.index.chunks),
            "embedder": assistant.index.embedder.name, "reranker": assistant.reranker.name,
            "llm": getattr(assistant.llm, "name", "offline-extractive")}


@app.post("/chat")
def chat(req: ChatRequest, user: User = Depends(current_user),
         assistant: PolicyAssistant = Depends(get_assistant)) -> dict[str, Any]:
    resp = assistant.ask(req.message, user.user_id, session_id=req.session_id, as_of=req.as_of)
    out = resp.to_dict()
    out.pop("retrieved", None)  # debug detail stays server-side
    return out


@app.post("/search")
def search(req: SearchRequest, user: User = Depends(current_user),
           assistant: PolicyAssistant = Depends(get_assistant)) -> list[dict[str, Any]]:
    items = assistant.retrieve(req.query, user, req.as_of, top_k=req.top_k)
    return [{"doc_id": it.meta.doc_id, "version": it.meta.version, "title": it.meta.title,
             "section": it.chunk.section, "score": round(it.score, 4), "text": it.chunk.text,
             "url": it.meta.url} for it in items]


@app.get("/documents")
def list_documents(as_of: date | None = None, user: User = Depends(current_user),
                   assistant: PolicyAssistant = Depends(get_assistant)) -> list[dict[str, Any]]:
    """Documents the caller may see that are in force on ``as_of``."""
    as_of = as_of or date.today()
    reg, policy = assistant.index.registry, AccessPolicy()
    active = reg.active_keys(as_of)
    out = []
    for key in sorted(active):
        m = reg.get(key)
        if policy.can_access(user, m)[0]:
            out.append({k: v for k, v in m.to_dict().items() if k not in ("source_path", "content_hash")})
    return out


@app.get("/documents/{doc_id}/history")
def document_history(doc_id: str, user: User = Depends(current_user),
                     assistant: PolicyAssistant = Depends(get_assistant)) -> list[dict[str, Any]]:
    versions = assistant.index.registry.versions(doc_id)
    visible = [m for m in versions if AccessPolicy().can_access(user, m)[0]]
    if not visible:
        raise HTTPException(status_code=404, detail="not found")  # don't reveal existence
    return [{"version": m.version, "status": m.approval_status.value, "effective_date": m.effective_date.isoformat(),
             "expiry_date": m.expiry_date.isoformat() if m.expiry_date else None, "approved_by": m.approved_by,
             "content_hash": m.content_hash} for m in visible]


@app.get("/admin/governance-report")
def governance_report(as_of: date | None = None, user: User = Depends(current_user),
                      assistant: PolicyAssistant = Depends(get_assistant)) -> dict[str, Any]:
    require_role(user, "hr_admin")
    return assistant.index.registry.governance_report(as_of or date.today(),
                                                      int(assistant.s.get("governance", "expiry_warning_days", 45)))


@app.post("/admin/reindex")
def reindex(force: bool = False, user: User = Depends(current_user),
            assistant: PolicyAssistant = Depends(get_assistant)) -> dict[str, Any]:
    require_role(user, "hr_admin")
    return assistant.reindex(force=force, actor=user.user_id)


@app.get("/admin/audit")
def audit(event: str | None = None, limit: int = Query(50, le=500), user: User = Depends(current_user),
          assistant: PolicyAssistant = Depends(get_assistant)) -> dict[str, Any]:
    require_role(user, "hr_admin")
    ok, bad_line = assistant.audit.verify()
    return {"chain_valid": ok, "first_bad_line": bad_line, "records": assistant.audit.read(event, limit)}
