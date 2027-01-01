import json

from edge_runtime.audit import AuditLog


def test_record_and_verify_chain(tmp_path):
    log = AuditLog(path=tmp_path / "audit.jsonl")
    log.record("adapter_registered", "tester", {"adapter_id": "a1"})
    log.record("adapter_promoted", "tester", {"adapter_id": "a1"})
    log.record("inference_completed", "tester", {"latency_ms": 12.3})

    entries = log.all_entries()
    assert len(entries) == 3
    assert [e.seq for e in entries] == [0, 1, 2]

    ok, err = log.verify_chain()
    assert ok is True
    assert err is None


def test_tampering_with_a_past_entry_is_detected(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path=path)
    log.record("event_a", "tester", {"x": 1})
    log.record("event_b", "tester", {"x": 2})
    log.record("event_c", "tester", {"x": 3})

    lines = path.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["payload"]["x"] = 999  # mutate without recomputing entry_hash
    lines[1] = json.dumps(tampered)
    path.write_text("\n".join(lines) + "\n")

    ok, err = log.verify_chain()
    assert ok is False
    assert "seq=1" in err


def test_deleting_an_entry_breaks_the_chain(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path=path)
    log.record("event_a", "tester", {})
    log.record("event_b", "tester", {})
    log.record("event_c", "tester", {})

    lines = path.read_text().splitlines()
    del lines[1]
    path.write_text("\n".join(lines) + "\n")

    ok, err = log.verify_chain()
    assert ok is False


def test_concurrent_records_keep_chain_valid(tmp_path):
    # The API serves sync endpoints from a threadpool; concurrent appends
    # must not fork the hash chain.
    import threading

    log = AuditLog(path=tmp_path / "audit.jsonl")

    def worker(n: int):
        for i in range(15):
            log.record("inference_completed", f"worker-{n}", {"i": i})

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    entries = log.all_entries()
    assert len(entries) == 60
    ok, err = log.verify_chain()
    assert ok is True, err


def test_reopened_log_continues_chain(tmp_path):
    path = tmp_path / "audit.jsonl"
    AuditLog(path=path).record("event_a", "tester", {})
    log2 = AuditLog(path=path)
    entry = log2.record("event_b", "tester", {})
    assert entry.seq == 1
    ok, err = log2.verify_chain()
    assert ok is True, err
