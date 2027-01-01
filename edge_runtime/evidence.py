"""Examiner-shaped evidence export.

A supervisor does not want a dashboard; they want a document that answers
"which AI systems ran, under whose authority, on what version of what
weights, and how do we know the record wasn't edited afterwards."

Two design rules make this evidence rather than reporting:

1. **The audit log is the only source of historical fact.** Live
   registry/monitor state is convenience, not evidence — it reflects now,
   not the period under examination, and it can be mutated. Sections that
   mix in live state say so explicitly.
2. **The report never asserts compliance.** It states what the runtime
   can substantiate and, in `coverage`, what it cannot. A tool that emits
   "COMPLIANT" is worse than useless in an exam: it invites a finding the
   moment an examiner tests the claim.

Framework references below are *pointers to why a field is collected*, not
legal mappings. Verified anchors as of September 2026:

- SR 26-2 (Fed/OCC/FDIC, 17 April 2026) footnote 3 places generative and
  agentic AI outside the scope of model risk management guidance, while
  still requiring the institution's own governance practices to determine
  appropriate controls. That gap is what an agent inventory addresses.
- The NAIC AI Systems Evaluation Tool pilot (12 states, from 2 March 2026)
  is structured as four exhibits: A quantifies AI usage, B covers the
  governance framework, C covers high-risk AI system detail, D covers data.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Iterable, Optional

from .audit import AuditEntry

SCHEMA_VERSION = "evidence/v1"

# Why each section exists. Deliberately worded as provenance for the field,
# never as a claim that producing it satisfies the regulation.
_SECTION_BASIS = {
    "ai_system_inventory": (
        "Inventory of AI systems actually invoked in the period. Addresses the "
        "governance gap SR 26-2 fn.3 leaves for agentic systems; comparable to "
        "NAIC Evaluation Tool Exhibit A (quantifying AI usage)."
    ),
    "adapter_provenance": (
        "Cryptographic provenance and validation record for each adapter that "
        "could serve traffic. Supports third-party/model-supply-chain oversight."
    ),
    "decision_records": (
        "Per-request trail linking the agent, the adapter version that acted, "
        "the resolved model, and the device conditions behind the routing "
        "decision. This is the decision-level lineage an adverse-decision "
        "explanation requires."
    ),
    "control_events": (
        "Occasions where a control actually fired — a gate refused a promotion, "
        "an unpromoted adapter was denied, a version was rolled back. Evidence "
        "that controls are operative rather than documented."
    ),
}


def _iso(entries: list[AuditEntry], first: bool) -> Optional[str]:
    return entries[0 if first else -1].timestamp if entries else None


def _in_window(ts: str, since: Optional[str], until: Optional[str]) -> bool:
    # ISO-8601 UTC timestamps sort lexicographically, so string comparison is
    # correct here and avoids taking a parsing dependency on partial inputs
    # (a caller passing "2026-09" should still filter sensibly).
    if since and ts < since:
        return False
    if until and ts > until:
        return False
    return True


def build_report(
    entries: Iterable[AuditEntry],
    *,
    chain_ok: bool,
    chain_error: Optional[str],
    adapters: Optional[list[dict]] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    organization: Optional[str] = None,
    demo_mode: bool = False,
) -> dict:
    """Assemble the evidence report from audit entries.

    `adapters` is current registry state, included only to surface signature
    material that the audit log does not carry; it is labelled as live state
    in the output so a reader never mistakes it for historical record.
    """
    all_entries = list(entries)
    window = [e for e in all_entries if _in_window(e.timestamp, since, until)]

    by_type: dict[str, list[AuditEntry]] = {}
    for e in window:
        by_type.setdefault(e.event_type, []).append(e)

    inferences = by_type.get("inference_completed", [])
    decisions = by_type.get("scheduling_decision", [])

    # ---- inventory -------------------------------------------------------
    models: "OrderedDict[str, dict]" = OrderedDict()
    for e in inferences:
        p = e.payload
        key = f"{p.get('backend')}:{p.get('model')}"
        rec = models.setdefault(key, {
            "backend": p.get("backend"),
            "model": p.get("model"),
            "tiers_served": set(),
            "invocations": 0,
            "first_seen": e.timestamp,
            "last_seen": e.timestamp,
        })
        rec["invocations"] += 1
        rec["tiers_served"].add(p.get("tier"))
        rec["last_seen"] = e.timestamp
    for rec in models.values():
        rec["tiers_served"] = sorted(t for t in rec["tiers_served"] if t)

    adapters_applied = Counter(
        p["adapter_id"] for p in (e.payload for e in inferences) if p.get("adapter_id")
    )
    actors = Counter(e.actor for e in window)

    # ---- decision records ------------------------------------------------
    # Pair each completed inference with the routing decision that preceded it
    # from the same actor. chat() writes them adjacently, but pairing by
    # (actor, nearest-preceding) survives interleaved callers.
    pending: dict[str, AuditEntry] = {}
    records: list[dict] = []
    for e in sorted(window, key=lambda x: x.seq):
        if e.event_type == "scheduling_decision":
            pending[e.actor] = e
        elif e.event_type == "inference_completed":
            d = pending.pop(e.actor, None)
            dp = d.payload if d else {}
            snap = dp.get("snapshot") or {}
            records.append({
                "seq": e.seq,
                "timestamp": e.timestamp,
                "actor": e.actor,
                "adapter_version_applied": e.payload.get("adapter_id"),
                "model": e.payload.get("model"),
                "backend": e.payload.get("backend"),
                "tier_requested": dp.get("requested_tier"),
                "tier_served": e.payload.get("tier"),
                "routing_rationale": dp.get("reasons", []),
                "device_state": {
                    "memory_percent": snap.get("memory_percent"),
                    "cpu_percent": snap.get("cpu_percent"),
                    "battery_percent": snap.get("battery_percent"),
                    "thermal_celsius": snap.get("thermal_celsius"),
                },
                "latency_ms": e.payload.get("latency_ms"),
                "decision_entry_hash": d.entry_hash if d else None,
                "outcome_entry_hash": e.entry_hash,
            })

    # ---- control events --------------------------------------------------
    control_events = []
    for e in sorted(window, key=lambda x: x.seq):
        p = e.payload
        if e.event_type == "adapter_shadow_eval":
            passed = (p.get("score") is not None
                      and p.get("threshold") is not None
                      and p["score"] >= p["threshold"])
            control_events.append({
                "seq": e.seq, "timestamp": e.timestamp, "actor": e.actor,
                "control": "pre-deployment validation gate",
                "subject": f"{p.get('adapter_id')}@{p.get('version')}",
                "result": "passed" if passed else "failed",
                "detail": f"score {p.get('score')} against threshold {p.get('threshold')}",
            })
        elif e.event_type == "chat_adapter_not_promoted":
            control_events.append({
                "seq": e.seq, "timestamp": e.timestamp, "actor": e.actor,
                "control": "promotion gate at serving time",
                "subject": p.get("adapter_id"),
                "result": "denied",
                "detail": "requested adapter was not in promoted state; request served without it",
            })
        elif e.event_type == "adapter_rolled_back":
            control_events.append({
                "seq": e.seq, "timestamp": e.timestamp, "actor": e.actor,
                "control": "rollback",
                "subject": f"{p.get('adapter_id')}@{p.get('version')}",
                "result": "reverted",
                "detail": p.get("reason", "no reason recorded"),
            })

    # ---- adapter provenance (live registry state, clearly labelled) ------
    provenance = []
    for a in (adapters or []):
        provenance.append({
            "adapter_id": a.get("adapter_id"),
            "version": a.get("version"),
            "base_model": a.get("base_model"),
            "content_sha256": a.get("content_sha256"),
            "signer_key_id": a.get("signer_key_id"),
            "signature_recorded": bool(a.get("signature_hex")),
            "status": a.get("status"),
            "eval_score": a.get("eval_score"),
            "eval_threshold": a.get("eval_threshold"),
            "promoted_at": a.get("promoted_at"),
            "eligible_to_serve": a.get("status") == "promoted",
        })

    return {
        "schema": SCHEMA_VERSION,
        "organization": organization,
        # Carried so a demo export can never be mistaken for a record of
        # real activity — the renderer leads with it.
        "demo_mode": demo_mode,
        "period": {
            "since": since,
            "until": until,
            "first_entry": _iso(window, True),
            "last_entry": _iso(window, False),
            "entries_in_period": len(window),
            "entries_in_log": len(all_entries),
        },
        "attestation": {
            "record_integrity_verified": chain_ok,
            "verification_error": chain_error,
            "method": (
                "Each entry embeds the SHA-256 hash of its predecessor. The chain "
                "was recomputed end-to-end at export time; any insertion, edit or "
                "deletion of a past entry breaks verification."
            ),
            "scope_note": (
                "Integrity is verified across the entire log, not only the "
                "selected period, because the chain is only meaningful whole."
            ),
        },
        "ai_system_inventory": {
            "basis": _SECTION_BASIS["ai_system_inventory"],
            "total_inferences": len(inferences),
            "total_routing_decisions": len(decisions),
            "models": list(models.values()),
            "adapters_applied": [
                {"adapter_version": k, "invocations": v}
                for k, v in adapters_applied.most_common()
            ],
            "actors": [{"actor": k, "events": v} for k, v in actors.most_common()],
        },
        "adapter_provenance": {
            "basis": _SECTION_BASIS["adapter_provenance"],
            "source": "live registry state at export time (not historical record)",
            "adapters": provenance,
        },
        "decision_records": {
            "basis": _SECTION_BASIS["decision_records"],
            "count": len(records),
            "records": records,
        },
        "control_events": {
            "basis": _SECTION_BASIS["control_events"],
            "count": len(control_events),
            "events": control_events,
        },
        "coverage": {
            "substantiated": [
                "Which model and adapter version served each recorded request.",
                "The routing rationale and device conditions behind each decision.",
                "That adapter artifacts were hashed and signed at registration.",
                "That the validation gate and promotion gate were exercised.",
                "That the record has not been altered since it was written.",
            ],
            "not_substantiated": [
                "That the signing key is held under organisational key management — "
                "this build signs with a locally generated Ed25519 key, not a KMS "
                "or a transparency log.",
                "That adapter weights changed model behaviour at inference time — "
                "no backend in this build applies adapter weights.",
                "The content of prompts or generated output; only metadata is recorded.",
                "Conformity with any named regulation. Mapping this evidence to a "
                "specific obligation is a control-owner judgement, not a product claim.",
            ],
        },
    }


def render_markdown(report: dict) -> str:
    """Render the report as a document an examiner can read without tooling."""
    p, att = report["period"], report["attestation"]
    inv, prov = report["ai_system_inventory"], report["adapter_provenance"]
    dec, ctl, cov = report["decision_records"], report["control_events"], report["coverage"]

    ok = att["record_integrity_verified"]
    out: list[str] = []
    w = out.append

    w("# AI System Evidence Report")
    if report.get("demo_mode"):
        w("\n> **DEMONSTRATION ONLY — SIMULATED DEVICE.** This report was generated\n> from a demo instance running against a synthetic device. It is not a\n> record of real activity and must not be used as evidence.")
    if report.get("organization"):
        w(f"\n**Organisation:** {report['organization']}")
    w(f"\n**Period:** {p['since'] or p['first_entry'] or 'n/a'} to "
      f"{p['until'] or p['last_entry'] or 'n/a'}  ")
    w(f"**Entries in period:** {p['entries_in_period']} of {p['entries_in_log']} total  ")
    w(f"**Schema:** `{report['schema']}`")

    w("\n## 1. Record integrity attestation\n")
    w(f"**Status: {'VERIFIED' if ok else 'FAILED — ' + str(att['verification_error'])}**\n")
    w(att["method"] + "\n")
    w("> " + att["scope_note"])

    w("\n## 2. AI system inventory\n")
    w(f"_{inv['basis']}_\n")
    w(f"Recorded inferences: **{inv['total_inferences']}** across "
      f"**{len(inv['models'])}** distinct model(s).\n")
    if inv["models"]:
        w("| Backend | Model | Tiers served | Invocations | First seen | Last seen |")
        w("|---|---|---|---|---|---|")
        for m in inv["models"]:
            w(f"| {m['backend']} | `{m['model']}` | {', '.join(m['tiers_served']) or '—'} "
              f"| {m['invocations']} | {m['first_seen'][:19]} | {m['last_seen'][:19]} |")
    else:
        w("_No inferences recorded in this period._")
    if inv["adapters_applied"]:
        w("\n**Adapter versions applied:**\n")
        for a in inv["adapters_applied"]:
            w(f"- `{a['adapter_version']}` — {a['invocations']} invocation(s)")

    w("\n## 3. Adapter provenance\n")
    w(f"_{prov['basis']}_\n")
    w(f"> Source: {prov['source']}\n")
    if prov["adapters"]:
        w("| Adapter | Version | Base model | Content SHA-256 | Signed | Status | Validation | Eligible to serve |")
        w("|---|---|---|---|---|---|---|---|")
        for a in prov["adapters"]:
            ev = (f"{a['eval_score']} / {a['eval_threshold']}"
                  if a["eval_score"] is not None else "—")
            w(f"| {a['adapter_id']} | {a['version']} | {a['base_model']} "
              f"| `{(a['content_sha256'] or '')[:16]}…` "
              f"| {'yes (' + str(a['signer_key_id']) + ')' if a['signature_recorded'] else 'NO'} "
              f"| {a['status']} | {ev} | {'yes' if a['eligible_to_serve'] else 'no'} |")
    else:
        w("_No adapters registered._")

    w("\n## 4. Decision records\n")
    w(f"_{dec['basis']}_\n")
    if dec["records"]:
        w("| # | Timestamp | Actor | Adapter version applied | Model | Requested → served | Memory | Latency |")
        w("|---|---|---|---|---|---|---|---|")
        for r in dec["records"]:
            mem = r["device_state"]["memory_percent"]
            w(f"| {r['seq']} | {r['timestamp'][:19]} | {r['actor']} "
              f"| {r['adapter_version_applied'] or '—'} | `{r['model']}` "
              f"| {r['tier_requested']} → {r['tier_served']} "
              f"| {mem if mem is not None else '—'}% | {r['latency_ms']} ms |")
        w("\n**Routing rationale, by record:**\n")
        for r in dec["records"]:
            reasons = "; ".join(r["routing_rationale"]) or "not recorded"
            w(f"- **#{r['seq']}** — {reasons}")
    else:
        w("_No completed inferences in this period._")

    w("\n## 5. Control events\n")
    w(f"_{ctl['basis']}_\n")
    if ctl["events"]:
        w("| # | Timestamp | Control | Subject | Result | Detail |")
        w("|---|---|---|---|---|---|")
        for c in ctl["events"]:
            w(f"| {c['seq']} | {c['timestamp'][:19]} | {c['control']} | {c['subject']} "
              f"| **{c['result']}** | {c['detail']} |")
    else:
        w("_No control events recorded in this period._")

    w("\n## 6. Coverage and limits\n")
    w("**This report substantiates:**\n")
    for s in cov["substantiated"]:
        w(f"- {s}")
    w("\n**This report does not substantiate:**\n")
    for s in cov["not_substantiated"]:
        w(f"- {s}")
    w("\n---\n")
    w("_Generated from the runtime's append-only audit log. This document is "
      "evidence of system behaviour; it is not a compliance determination._")
    return "\n".join(out)
