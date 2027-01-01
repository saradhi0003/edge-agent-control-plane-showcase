from edge_runtime.orchestrator import Orchestrator
from edge_runtime.runtimes.base import ModelTier


def make_orchestrator(tmp_path) -> Orchestrator:
    # Point at an unreachable Ollama URL so tests are hermetic and always
    # fall back to the MockRuntime backend, regardless of the host.
    return Orchestrator(
        data_dir=str(tmp_path / "data"),
        ollama_base_url="http://127.0.0.1:1",
        actor="pytest",
    )


def test_status_reports_resource_and_backends(tmp_path):
    orch = make_orchestrator(tmp_path)
    status = orch.status()
    assert "resource" in status
    assert status["backends"]["mock"] is True
    assert status["backends"]["ollama"] is False


def test_chat_falls_back_to_mock_backend(tmp_path):
    orch = make_orchestrator(tmp_path)
    result = orch.chat("hello there", requested_tier=ModelTier.SMALL)
    assert result["backend"] == "mock"
    assert "hello there" in result["text"]


def test_chat_with_unpromoted_adapter_still_serves_without_it(tmp_path):
    orch = make_orchestrator(tmp_path)
    result = orch.chat("hi", adapter_id="does-not-exist")
    assert result["adapter_id"] is None
    assert "not in promoted state" in result["adapter_warning"]


def test_inference_failure_is_audited(tmp_path, monkeypatch):
    orch = make_orchestrator(tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(orch.scheduler, "execute", boom)

    import pytest

    with pytest.raises(RuntimeError, match="backend exploded"):
        orch.chat("hi")

    event_types = [e.event_type for e in orch.audit.all_entries()]
    assert "inference_failed" in event_types
    failed = next(e for e in orch.audit.all_entries() if e.event_type == "inference_failed")
    assert "backend exploded" in failed.payload["error"]
    assert orch.verify_audit_chain()["ok"] is True


def test_full_adapter_lifecycle_via_orchestrator(tmp_path):
    orch = make_orchestrator(tmp_path)
    orch.register_adapter("supportbot", "llama3.2-3b", "v1", 16, b"weights", {})
    orch.shadow_eval_adapter("supportbot", "v1", score=0.85, threshold=0.6)
    promoted = orch.promote_adapter("supportbot", "v1")
    assert promoted.status.value == "promoted"

    result = orch.chat("help me", adapter_id="supportbot")
    assert result["adapter_id"] == "supportbot@v1"
    assert result["adapter_warning"] is None

    orch.rollback_adapter("supportbot", "v1", reason="test rollback")
    result2 = orch.chat("help me again", adapter_id="supportbot")
    assert result2["adapter_id"] is None


def test_audit_chain_stays_valid_across_operations(tmp_path):
    orch = make_orchestrator(tmp_path)
    orch.register_adapter("a1", "m", "v1", 8, b"x", {})
    orch.shadow_eval_adapter("a1", "v1", score=0.9, threshold=0.5)
    orch.promote_adapter("a1", "v1")
    orch.chat("test prompt")

    report = orch.verify_audit_chain()
    assert report["ok"] is True
    assert report["entry_count"] >= 5  # startup + register + eval + promote + decision + inference
