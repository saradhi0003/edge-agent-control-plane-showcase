import base64
import importlib
import sys

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # api.py builds a module-level Orchestrator() at import time, using
    # env vars for its data dir and Ollama URL — point both at a hermetic,
    # per-test location before (re)importing the module.
    monkeypatch.setenv("EDGE_RUNTIME_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")

    sys.modules.pop("edge_runtime.api", None)
    sys.modules.pop("edge_runtime.orchestrator", None)
    api_module = importlib.import_module("edge_runtime.api")
    return TestClient(api_module.app)


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}


def test_status_endpoint(client):
    resp = client.get("/v1/status")
    assert resp.status_code == 200
    body = resp.json()
    assert "resource" in body
    assert body["backends"]["mock"] is True


def test_chat_endpoint_uses_mock_fallback(client):
    resp = client.post("/v1/chat", json={"prompt": "ping", "tier": "small"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "mock"
    assert "ping" in body["text"]


def test_adapter_lifecycle_over_http(client):
    content_b64 = base64.b64encode(b"fake-weights").decode()
    reg = client.post(
        "/v1/adapters",
        json={
            "adapter_id": "http-adapter",
            "base_model": "llama3.2-3b",
            "version": "v1",
            "rank": 16,
            "content_b64": content_b64,
            "metadata": {},
        },
    )
    assert reg.status_code == 201
    assert reg.json()["status"] == "registered"

    eval_resp = client.post(
        "/v1/adapters/http-adapter/versions/v1/shadow-eval", json={"score": 0.9, "threshold": 0.6}
    )
    assert eval_resp.status_code == 200
    assert eval_resp.json()["status"] == "shadow_eval"

    promote_resp = client.post("/v1/adapters/http-adapter/versions/v1/promote")
    assert promote_resp.status_code == 200
    assert promote_resp.json()["status"] == "promoted"

    listing = client.get("/v1/adapters")
    assert any(a["adapter_id"] == "http-adapter" for a in listing.json())

    rollback_resp = client.post(
        "/v1/adapters/http-adapter/versions/v1/rollback", json={"reason": "unit test rollback"}
    )
    assert rollback_resp.status_code == 200
    assert rollback_resp.json()["status"] == "rolled_back"


def test_promote_without_shadow_eval_returns_422(client):
    content_b64 = base64.b64encode(b"weights").decode()
    client.post(
        "/v1/adapters",
        json={
            "adapter_id": "no-eval",
            "base_model": "m",
            "version": "v1",
            "rank": 8,
            "content_b64": content_b64,
            "metadata": {},
        },
    )
    resp = client.post("/v1/adapters/no-eval/versions/v1/promote")
    assert resp.status_code == 422


def test_audit_verify_endpoint(client):
    client.post("/v1/chat", json={"prompt": "audit me"})
    resp = client.get("/v1/audit/verify")
    assert resp.status_code == 200
    assert resp.json()["ok"] is True


def test_evidence_rejects_unknown_format(client):
    resp = client.get("/v1/evidence", params={"format": "yaml"})
    assert resp.status_code == 422


def test_chat_response_flags_unpromoted_adapter(client):
    resp = client.post("/v1/chat", json={"prompt": "hi", "adapter_id": "ghost"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["adapter_id"] is None
    assert "not in promoted state" in body["adapter_warning"]
