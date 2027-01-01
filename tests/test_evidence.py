from edge_runtime.audit import AuditEntry
from edge_runtime.evidence import build_report, render_markdown


def _entry(seq, event_type, actor="cli", payload=None, ts=None):
    return AuditEntry(
        seq=seq,
        timestamp=ts or f"2026-09-{10 + seq:02d}T12:00:00+00:00",
        event_type=event_type,
        actor=actor,
        payload=payload or {},
        prev_hash="0" * 64,
        entry_hash=f"{seq:064d}",
    )


def _decision(seq, actor="cli", requested="small", reasons=None, mem=70.0, ts=None):
    return _entry(seq, "scheduling_decision", actor, {
        "requested_tier": requested,
        "resolved_tier": requested,
        "backend": "mock",
        "model": "mock-small-3b-int4",
        "reasons": reasons or ["resources nominal"],
        "snapshot": {"memory_percent": mem, "cpu_percent": 12.0},
    }, ts=ts)


def _inference(seq, actor="cli", adapter=None, tier="small", ts=None):
    return _entry(seq, "inference_completed", actor, {
        "backend": "mock", "model": "mock-small-3b-int4", "tier": tier,
        "adapter_id": adapter, "latency_ms": 18.2,
        "prompt_tokens_est": 5, "completion_tokens_est": 9,
    }, ts=ts)


def test_attestation_reports_chain_failure():
    r = build_report([_entry(1, "orchestrator_started")],
                     chain_ok=False, chain_error="hash mismatch at seq=2")
    assert r["attestation"]["record_integrity_verified"] is False
    assert "seq=2" in r["attestation"]["verification_error"]
    assert "FAILED" in render_markdown(r)


def test_decision_records_pair_routing_with_outcome():
    r = build_report(
        [_decision(1, reasons=["memory pressure 0.84: downgrade x1"]), _inference(2, adapter="triage@v1")],
        chain_ok=True, chain_error=None,
    )
    recs = r["decision_records"]["records"]
    assert len(recs) == 1
    rec = recs[0]
    # The outcome carries the adapter; the rationale comes from the paired decision.
    assert rec["adapter_version_applied"] == "triage@v1"
    assert rec["routing_rationale"] == ["memory pressure 0.84: downgrade x1"]
    assert rec["device_state"]["memory_percent"] == 70.0
    assert rec["decision_entry_hash"] and rec["outcome_entry_hash"]


def test_decision_pairing_survives_interleaved_actors():
    """Two callers in flight must not have their decisions cross-attributed."""
    r = build_report(
        [
            _decision(1, actor="cli", reasons=["cli reason"]),
            _decision(2, actor="api", reasons=["api reason"]),
            _inference(3, actor="api", adapter="a@v1"),
            _inference(4, actor="cli", adapter="b@v1"),
        ],
        chain_ok=True, chain_error=None,
    )
    by_adapter = {r_["adapter_version_applied"]: r_ for r_ in r["decision_records"]["records"]}
    assert by_adapter["a@v1"]["routing_rationale"] == ["api reason"]
    assert by_adapter["b@v1"]["routing_rationale"] == ["cli reason"]


def test_control_events_classify_gate_outcomes():
    entries = [
        _entry(1, "adapter_shadow_eval", payload={"adapter_id": "t", "version": "v1",
                                                  "score": 0.9, "threshold": 0.7}),
        _entry(2, "adapter_shadow_eval", payload={"adapter_id": "t", "version": "v2",
                                                  "score": 0.4, "threshold": 0.7}),
        _entry(3, "chat_adapter_not_promoted", payload={"adapter_id": "fraud"}),
        _entry(4, "adapter_rolled_back", payload={"adapter_id": "t", "version": "v1",
                                                  "reason": "drift detected"}),
    ]
    events = build_report(entries, chain_ok=True, chain_error=None)["control_events"]["events"]
    assert [e["result"] for e in events] == ["passed", "failed", "denied", "reverted"]
    assert "drift detected" in events[3]["detail"]


def test_inventory_counts_models_and_adapters():
    entries = [
        _inference(1, adapter="t@v1"), _inference(2, adapter="t@v1"), _inference(3),
    ]
    inv = build_report(entries, chain_ok=True, chain_error=None)["ai_system_inventory"]
    assert inv["total_inferences"] == 3
    assert inv["models"][0]["invocations"] == 3
    assert inv["adapters_applied"] == [{"adapter_version": "t@v1", "invocations": 2}]


def test_period_filter_excludes_entries_outside_window():
    entries = [
        _inference(1, ts="2026-08-01T00:00:00+00:00"),
        _inference(2, ts="2026-09-15T00:00:00+00:00"),
        _inference(3, ts="2026-10-01T00:00:00+00:00"),
    ]
    r = build_report(entries, chain_ok=True, chain_error=None,
                     since="2026-09-01", until="2026-09-30")
    assert r["period"]["entries_in_period"] == 1
    assert r["period"]["entries_in_log"] == 3
    assert r["ai_system_inventory"]["total_inferences"] == 1


def test_report_never_asserts_compliance():
    """Guard the integrity rule: the export states behaviour, not conformity.

    A future contributor adding a cheerful "COMPLIANT" banner would turn an
    evidence document into a claim the organisation has to defend in an exam.
    """
    r = build_report([_inference(1)], chain_ok=True, chain_error=None)
    text = render_markdown(r).lower()
    assert "not a compliance determination" in text
    assert "compliant" not in text.replace("not a compliance determination", "")
    assert any("conformity with any named regulation" in s.lower()
               for s in r["coverage"]["not_substantiated"])


def test_provenance_flags_unsigned_and_ineligible_adapters():
    r = build_report([], chain_ok=True, chain_error=None, adapters=[
        {"adapter_id": "t", "version": "v1", "signature_hex": "ab", "status": "promoted"},
        {"adapter_id": "t", "version": "v2", "signature_hex": None, "status": "registered"},
    ])
    rows = r["adapter_provenance"]["adapters"]
    assert rows[0]["signature_recorded"] and rows[0]["eligible_to_serve"]
    assert not rows[1]["signature_recorded"] and not rows[1]["eligible_to_serve"]
    assert "NO" in render_markdown(r)


def test_markdown_renders_with_empty_log():
    text = render_markdown(build_report([], chain_ok=True, chain_error=None))
    assert "AI System Evidence Report" in text
    assert "No inferences recorded" in text
