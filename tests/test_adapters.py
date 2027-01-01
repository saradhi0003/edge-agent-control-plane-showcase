import pytest

from edge_runtime.adapters.registry import (
    AdapterRegistry,
    AdapterStatus,
    PromotionGateError,
    SignatureVerificationError,
)


def make_registry(tmp_path):
    return AdapterRegistry(storage_dir=tmp_path / "adapters")


def test_register_signs_and_verifies(tmp_path):
    reg = make_registry(tmp_path)
    adapter = reg.register(
        "support-triage",
        base_model="llama3.2-3b",
        version="v1",
        rank=16,
        content=b"fake-lora-weights-v1",
        metadata={"owner": "demo-owner"},
    )
    assert adapter.status == AdapterStatus.REGISTERED
    assert reg.verify("support-triage", "v1") is True


def test_tampered_artifact_fails_verification(tmp_path):
    reg = make_registry(tmp_path)
    adapter = reg.register(
        "support-triage", base_model="llama3.2-3b", version="v1", rank=16, content=b"original", metadata={}
    )
    # Simulate tampering with the artifact on disk after signing.
    from pathlib import Path

    Path(adapter.artifact_path).write_bytes(b"tampered-content")
    assert reg.verify("support-triage", "v1") is False


def test_promotion_requires_shadow_eval_first(tmp_path):
    reg = make_registry(tmp_path)
    reg.register("a1", base_model="m", version="v1", rank=8, content=b"x", metadata={})
    with pytest.raises(PromotionGateError):
        reg.promote("a1", "v1")


def test_promotion_gate_blocks_low_score(tmp_path):
    reg = make_registry(tmp_path)
    reg.register("a1", base_model="m", version="v1", rank=8, content=b"x", metadata={})
    reg.record_shadow_eval("a1", "v1", score=0.55, threshold=0.7)
    with pytest.raises(PromotionGateError):
        reg.promote("a1", "v1")


def test_promotion_succeeds_above_threshold_and_supersedes_prior(tmp_path):
    reg = make_registry(tmp_path)
    reg.register("a1", base_model="m", version="v1", rank=8, content=b"x1", metadata={})
    reg.record_shadow_eval("a1", "v1", score=0.8, threshold=0.7)
    v1 = reg.promote("a1", "v1")
    assert v1.status == AdapterStatus.PROMOTED
    assert reg.get_promoted("a1").version == "v1"

    reg.register("a1", base_model="m", version="v2", rank=8, content=b"x2", metadata={})
    reg.record_shadow_eval("a1", "v2", score=0.9, threshold=0.7)
    v2 = reg.promote("a1", "v2")
    assert v2.status == AdapterStatus.PROMOTED

    v1_after = reg.get("a1", "v1")
    assert v1_after.status == AdapterStatus.ROLLED_BACK
    assert reg.get_promoted("a1").version == "v2"


def test_rollback(tmp_path):
    reg = make_registry(tmp_path)
    reg.register("a1", base_model="m", version="v1", rank=8, content=b"x", metadata={})
    reg.record_shadow_eval("a1", "v1", score=0.9, threshold=0.5)
    reg.promote("a1", "v1")
    rolled_back = reg.rollback("a1", "v1", reason="drift detected")
    assert rolled_back.status == AdapterStatus.ROLLED_BACK
    assert reg.get_promoted("a1") is None


def test_signature_failure_at_promotion_revokes(tmp_path):
    from pathlib import Path

    reg = make_registry(tmp_path)
    reg.register("a1", base_model="m", version="v1", rank=8, content=b"x", metadata={})
    reg.record_shadow_eval("a1", "v1", score=0.9, threshold=0.5)
    Path(reg.get("a1", "v1").artifact_path).write_bytes(b"tampered")
    with pytest.raises(SignatureVerificationError):
        reg.promote("a1", "v1")
    assert reg.get("a1", "v1").status == AdapterStatus.REVOKED
