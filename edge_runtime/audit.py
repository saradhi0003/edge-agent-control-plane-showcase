"""Tamper-evident audit log for compliance-grade lineage.

Per findings #7/#8: EU AI Act Article 11 expects supply-chain and
decision documentation for high-risk systems, and enterprises adopting
agent autonomy increasingly need "auditable lineage of which adapter
version acted on which data" (dynamic adapter management design).
Every scheduling decision, adapter lifecycle transition, and inference
request this runtime handles should be attributable after the fact.

Implementation: an append-only JSON-Lines file where each entry embeds
the SHA-256 hash of the previous entry (a Merkle/blockchain-style hash
chain). This doesn't require any external infrastructure, but it does
mean any after-the-fact edit or deletion of a past entry is detectable
by recomputing the chain — `AuditLog.verify_chain()` does exactly that.
This is a lightweight stand-in for a production design that would also
anchor periodic chain roots to an external transparency log (e.g. via
Sigstore/Rekor), consistent with the OpenSSF Model Signing approach
referenced for adapter artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

GENESIS_HASH = "0" * 64


@dataclass
class AuditEntry:
    seq: int
    timestamp: str
    event_type: str
    actor: str
    payload: dict
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "actor": self.actor,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


def _compute_hash(seq: int, timestamp: str, event_type: str, actor: str, payload: dict, prev_hash: str) -> str:
    canonical = json.dumps(
        {
            "seq": seq,
            "timestamp": timestamp,
            "event_type": event_type,
            "actor": actor,
            "payload": payload,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ChainIntegrityError(RuntimeError):
    pass


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()
        # record() runs on every request and the API serves sync endpoints
        # from a threadpool, so appends must be serialized — two concurrent
        # records reading the same tail would fork the hash chain.
        self._lock = threading.Lock()
        # Cache the chain tail once at startup instead of re-reading the
        # whole file on every append.
        self._last_hash, self._last_seq = self._read_tail()

    def _read_tail(self) -> tuple[str, int]:
        last_hash, last_seq = GENESIS_HASH, -1
        for entry in self._iter_raw():
            last_hash = entry["entry_hash"]
            last_seq = entry["seq"]
        return last_hash, last_seq

    def _iter_raw(self) -> Iterator[dict]:
        with self.path.open("r") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    def record(self, event_type: str, actor: str, payload: Optional[dict] = None) -> AuditEntry:
        with self._lock:
            prev_hash, last_seq = self._last_hash, self._last_seq
            seq = last_seq + 1
            timestamp = datetime.now(timezone.utc).isoformat()
            payload = payload or {}
            entry_hash = _compute_hash(seq, timestamp, event_type, actor, payload, prev_hash)

            entry = AuditEntry(
                seq=seq,
                timestamp=timestamp,
                event_type=event_type,
                actor=actor,
                payload=payload,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            with self.path.open("a") as f:
                f.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._last_hash, self._last_seq = entry_hash, seq
            return entry

    def all_entries(self) -> list[AuditEntry]:
        return [AuditEntry(**e) for e in self._iter_raw()]

    def verify_chain(self) -> tuple[bool, Optional[str]]:
        """Recompute every hash and link; returns (ok, first_error_message)."""
        prev_hash = GENESIS_HASH
        expected_seq = 0
        for raw in self._iter_raw():
            if raw["seq"] != expected_seq:
                return False, f"sequence gap at seq={raw['seq']} (expected {expected_seq})"
            if raw["prev_hash"] != prev_hash:
                return False, f"broken chain link at seq={raw['seq']}"
            recomputed = _compute_hash(
                raw["seq"], raw["timestamp"], raw["event_type"], raw["actor"], raw["payload"], raw["prev_hash"]
            )
            if recomputed != raw["entry_hash"]:
                return False, f"hash mismatch at seq={raw['seq']} (entry was tampered with)"
            prev_hash = raw["entry_hash"]
            expected_seq += 1
        return True, None
