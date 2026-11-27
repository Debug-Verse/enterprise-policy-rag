from __future__ import annotations

import os
import shutil
from datetime import date
from pathlib import Path

import pytest

# Tests are deterministic and offline regardless of the developer's env.
os.environ["POLICY_RAG__LLM__PROVIDER"] = "offline"
os.environ["POLICY_RAG__EMBEDDINGS__BACKEND"] = "lsa"
os.environ["POLICY_RAG__RERANKER__BACKEND"] = "lexical"

from policy_rag.config import PROJECT_ROOT, load_settings  # noqa: E402
from policy_rag.pipeline import PolicyAssistant  # noqa: E402

AS_OF = date(2026, 11, 27)


def make_settings(tmp: Path, policies_dir: Path | None = None):
    s = load_settings()
    s = s.override("paths", "index_dir", str(tmp / "index"))
    s = s.override("paths", "audit_log", str(tmp / "index" / "audit.jsonl"))
    if policies_dir is not None:
        s = s.override("paths", "policies_dir", str(policies_dir))
    return s


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    return make_settings(tmp_path_factory.mktemp("rag"))


@pytest.fixture(scope="session")
def assistant(settings) -> PolicyAssistant:
    return PolicyAssistant(settings)


@pytest.fixture()
def policies_copy(tmp_path) -> Path:
    dst = tmp_path / "policies"
    shutil.copytree(PROJECT_ROOT / "data" / "policies", dst)
    return dst


@pytest.fixture()
def fresh_settings(tmp_path, policies_copy):
    return make_settings(tmp_path, policies_copy)
