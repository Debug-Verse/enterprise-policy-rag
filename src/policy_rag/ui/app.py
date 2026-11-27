"""Streamlit chat UI.

Run:  streamlit run src/policy_rag/ui/app.py

Uses the pipeline in-process for simplicity. To point it at the API
instead, replace ``assistant.ask(...)`` with a POST to ``/chat``.
"""
from __future__ import annotations

import sys
import uuid
from datetime import date
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # allow `streamlit run` from repo root

from policy_rag.pipeline import PolicyAssistant  # noqa: E402

st.set_page_config(page_title="Acme Policy Assistant", page_icon="📘", layout="wide")


@st.cache_resource
def get_assistant() -> PolicyAssistant:
    return PolicyAssistant()


assistant = get_assistant()

with st.sidebar:
    st.header("Session")
    user_id = st.selectbox("Signed in as (demo)", list(assistant.users),
                           format_func=lambda u: f"{assistant.users[u].name} - {', '.join(assistant.users[u].roles)} "
                                                 f"({assistant.users[u].region}, {assistant.users[u].clearance.name.lower()})")
    use_as_of = st.checkbox("Point-in-time lookup")
    as_of = st.date_input("Policies in force on", value=date.today()) if use_as_of else None
    show_debug = st.checkbox("Show retrieval debug")
    if st.button("New conversation") or st.session_state.get("user_id") != user_id:
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.user_id = user_id
    st.caption(f"LLM: {getattr(assistant.llm, 'name', 'offline-extractive')}  \n"
               f"Embedder: {assistant.index.embedder.name}  \nReranker: {assistant.reranker.name}")

st.title("📘 Acme Policy Assistant")
st.caption("Ask about policies, find documents, or get pointed to the right portal. Answers cite their sources.")

STATUS_BADGE = {"answered": "✅", "no_answer": "🤷", "blocked": "🛡️", "redirected": "🔒", "discovery": "📚", "navigation": "🧭"}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("e.g. How many days can I work from home?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    resp = assistant.ask(prompt, user_id, session_id=st.session_state.session_id, as_of=as_of)
    with st.chat_message("assistant"):
        st.markdown(f"{STATUS_BADGE.get(resp.status.value, '')} {resp.answer}")
        for n in resp.conflicts:
            st.info(f"**Policy conflict resolved:** {n.winner} applies over {', '.join(n.overridden)} - {n.reason}")
        if resp.citations:
            with st.expander(f"Sources ({len(resp.citations)})"):
                for c in resp.citations:
                    st.markdown(f"**[{c.index}] {c.title}** - {c.doc_id} v{c.version} › {c.section}  \n"
                                f"Effective {c.effective_date} · Owner {c.owner} · [open]({c.url})")
                    st.caption(c.snippet)
        if resp.documents:
            st.dataframe(resp.documents, use_container_width=True)
        for w in resp.warnings:
            st.warning(w)
        if show_debug:
            with st.expander("Retrieval debug"):
                st.write({"standalone": resp.standalone_query, "sub_queries": resp.sub_queries,
                          "latency_ms": resp.latency_ms})
                st.dataframe([{"chunk": r["chunk_id"], **r["scores"], "flags": ",".join(r["flags"])}
                              for r in resp.retrieved], use_container_width=True)
    st.session_state.messages.append({"role": "assistant", "content": resp.answer})
