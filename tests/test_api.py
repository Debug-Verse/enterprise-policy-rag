import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from policy_rag.api import main  # noqa: E402


@pytest.fixture()
def client(assistant):
    main.app.dependency_overrides[main.get_assistant] = lambda: assistant
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_chat_requires_known_user(client):
    assert client.post("/chat", json={"message": "hi"}, headers={"X-User-Id": "nobody"}).status_code == 401


def test_chat(client):
    r = client.post("/chat", json={"message": "What is the minimum password length?", "as_of": "2026-11-27"},
                    headers={"X-User-Id": "emp_in"}).json()
    assert r["status"] == "answered" and r["citations"][0]["doc_id"] == "IT-POL-003" and "retrieved" not in r


def test_documents_are_security_trimmed(client):
    emp = {d["doc_id"] for d in client.get("/documents?as_of=2026-11-27", headers={"X-User-Id": "emp_in"}).json()}
    mgr = {d["doc_id"] for d in client.get("/documents?as_of=2026-11-27", headers={"X-User-Id": "mgr_in"}).json()}
    assert "HR-CONF-020" not in emp and "HR-CONF-020" in mgr
    assert client.get("/documents/HR-CONF-020/history", headers={"X-User-Id": "emp_in"}).status_code == 404


def test_admin_endpoints_require_role(client):
    assert client.get("/admin/audit", headers={"X-User-Id": "emp_in"}).status_code == 403
    body = client.get("/admin/audit", headers={"X-User-Id": "hr_admin"}).json()
    assert body["chain_valid"] is True
