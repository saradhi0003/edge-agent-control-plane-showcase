"""LoRA adapter lifecycle: register, sign, shadow-evaluate, promote, rollback.

Reference design (finding #2 / "Dynamic adapter management design" in
the research): a base model loaded once, adapters paged in on demand,
each adapter cryptographically signed (OpenSSF Model Signing /
Sigstore-style — here implemented with local Ed25519 keys as a
stand-in for a full Sigstore/KMS integration), versioned, and gated
behind a shadow-evaluation promotion step before it can serve live
traffic. This is the part of the stack the research identifies as the
clearest compliance/governance moat, so the registry is intentionally
strict: nothing reaches PROMOTED without a recorded eval score beating
a threshold, and every state transition is meant to be mirrored into
the audit log by the caller (see `api.py`).

This module manages adapter *metadata and governance state*. Actually
applying an adapter's weights at inference time is a backend concern
(see `runtimes/`); most edge backends in 2026 don't yet support
sub-millisecond multi-adapter hot-swap the way S-LoRA/LoRAX do on GPU
servers (finding #2), so this registry is deliberately backend-agnostic
and ready to plug into one that does.
"""

from __future__ import annotations

import enum
import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature


class AdapterStatus(str, enum.Enum):
    REGISTERED = "registered"       # signed and stored, not yet evaluated
    SHADOW_EVAL = "shadow_eval"      # eval score recorded, pending promotion decision
    PROMOTED = "promoted"          # live / eligible to serve traffic
    ROLLED_BACK = "rolled_back"       # previously promoted, reverted
    REVOKED = "revoked"           # signature/compliance failure — never serve


class AdapterError(RuntimeError):
    pass


class SignatureVerificationError(AdapterError):
    pass


class PromotionGateError(AdapterError):
    pass


@dataclass
class Adapter:
    adapter_id: str
    base_model: str
    version: str
    rank: int
    content_sha256: str
    artifact_path: str
    signature_hex: str
    signer_key_id: str
    status: AdapterStatus
    created_at: str
    eval_score: Optional[float] = None
    eval_threshold: Optional[float] = None
    promoted_at: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @staticmethod
    def from_dict(d: dict) -> "Adapter":
        d = dict(d)
        d["status"] = AdapterStatus(d["status"])
        return Adapter(**d)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AdapterRegistry:
    """A signed, versioned, promotion-gated adapter store.

    Persists to a JSON file plus adapter artifact blobs under
    `storage_dir`. A production deployment would swap the local Ed25519
    keypair for org-managed KMS/Sigstore keys and the JSON file for a
    real database, without changing this class's public interface.
    """

    def __init__(self, storage_dir: str | Path, key_id: str = "local-dev-key"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.key_id = key_id

        self._registry_path = self.storage_dir / "registry.json"
        self._private_key_path = self.storage_dir / f"{key_id}.ed25519"
        self._private_key = self._load_or_create_key()
        self._adapters: dict[str, Adapter] = self._load_registry()
        # Lifecycle transitions are read-modify-write against _adapters and
        # registry.json; the API serves them from a threadpool, so serialize.
        self._lock = threading.RLock()

    # -- key management -----------------------------------------------
    def _load_or_create_key(self) -> Ed25519PrivateKey:
        if self._private_key_path.exists():
            raw = self._private_key_path.read_bytes()
            return Ed25519PrivateKey.from_private_bytes(raw)
        key = Ed25519PrivateKey.generate()
        raw = key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        self._private_key_path.write_bytes(raw)
        self._private_key_path.chmod(0o600)
        return key

    @property
    def public_key_hex(self) -> str:
        pub = self._private_key.public_key()
        raw = pub.public_bytes(
            encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
        )
        return raw.hex()

    # -- persistence -----------------------------------------------
    def _load_registry(self) -> dict[str, Adapter]:
        if not self._registry_path.exists():
            return {}
        data = json.loads(self._registry_path.read_text())
        return {k: Adapter.from_dict(v) for k, v in data.items()}

    def _save_registry(self) -> None:
        data = {k: v.to_dict() for k, v in self._adapters.items()}
        self._registry_path.write_text(json.dumps(data, indent=2, sort_keys=True))

    # -- lifecycle -----------------------------------------------
    def register(
        self,
        adapter_id: str,
        *,
        base_model: str,
        version: str,
        rank: int,
        content: bytes,
        metadata: Optional[dict] = None,
    ) -> Adapter:
        """Register + sign a new adapter version.

        `content` stands in for the adapter weight artifact (a real
        deployment would hash the actual LoRA safetensors file).
        """
        with self._lock:
            key = f"{adapter_id}@{version}"
            if key in self._adapters:
                raise AdapterError(f"adapter {key} already registered")

            digest = hashlib.sha256(content).digest()
            signature = self._private_key.sign(digest)

            artifact_path = self.storage_dir / f"{adapter_id}__{version}.bin"
            artifact_path.write_bytes(content)

            adapter = Adapter(
                adapter_id=adapter_id,
                base_model=base_model,
                version=version,
                rank=rank,
                content_sha256=digest.hex(),
                artifact_path=str(artifact_path),
                signature_hex=signature.hex(),
                signer_key_id=self.key_id,
                status=AdapterStatus.REGISTERED,
                created_at=_now(),
                metadata=metadata or {},
                history=[{"ts": _now(), "event": "registered"}],
            )
            self._adapters[key] = adapter
            self._save_registry()
            return adapter

    def verify(self, adapter_id: str, version: str) -> bool:
        """Re-verify a stored adapter's signature against its artifact bytes."""
        adapter = self.get(adapter_id, version)
        content = Path(adapter.artifact_path).read_bytes()
        digest = hashlib.sha256(content).digest()
        if digest.hex() != adapter.content_sha256:
            return False
        pub = self._private_key.public_key()
        try:
            pub.verify(bytes.fromhex(adapter.signature_hex), digest)
            return True
        except InvalidSignature:
            return False

    def record_shadow_eval(
        self, adapter_id: str, version: str, *, score: float, threshold: float
    ) -> Adapter:
        """Record a shadow-evaluation result against a held-out eval set.

        Mirrors Stage 3's promotion threshold from the research roadmap:
        "must beat incumbent on a held-out eval set + pass safety/red-team
        checks + carry a signed AI-BOM entry" — the signature is enforced
        at register() time, the score/threshold gate here.
        """
        adapter = self.get(adapter_id, version)
        with self._lock:
            adapter.eval_score = score
            adapter.eval_threshold = threshold
            adapter.status = AdapterStatus.SHADOW_EVAL
            adapter.history.append(
                {"ts": _now(), "event": "shadow_eval", "score": score, "threshold": threshold}
            )
            self._save_registry()
        return adapter

    def promote(self, adapter_id: str, version: str) -> Adapter:
        with self._lock:
            adapter = self.get(adapter_id, version)

            if not self.verify(adapter_id, version):
                adapter.status = AdapterStatus.REVOKED
                adapter.history.append({"ts": _now(), "event": "revoked", "reason": "signature verification failed"})
                self._save_registry()
                raise SignatureVerificationError(f"adapter {adapter_id}@{version} failed signature verification")

            if adapter.status != AdapterStatus.SHADOW_EVAL:
                raise PromotionGateError(
                    f"adapter {adapter_id}@{version} must complete shadow_eval before promotion (status={adapter.status.value})"
                )
            if adapter.eval_score is None or adapter.eval_threshold is None:
                raise PromotionGateError(f"adapter {adapter_id}@{version} has no recorded eval score/threshold")
            if adapter.eval_score < adapter.eval_threshold:
                raise PromotionGateError(
                    f"adapter {adapter_id}@{version} failed promotion gate: "
                    f"score {adapter.eval_score} < threshold {adapter.eval_threshold}"
                )

            # Demote any currently-promoted version of the same adapter_id.
            for other in self._adapters.values():
                if other.adapter_id == adapter_id and other.version != version and other.status == AdapterStatus.PROMOTED:
                    other.status = AdapterStatus.ROLLED_BACK
                    other.history.append({"ts": _now(), "event": "superseded_by", "version": version})

            adapter.status = AdapterStatus.PROMOTED
            adapter.promoted_at = _now()
            adapter.history.append({"ts": _now(), "event": "promoted"})
            self._save_registry()
            return adapter

    def rollback(self, adapter_id: str, version: str, *, reason: str) -> Adapter:
        with self._lock:
            adapter = self.get(adapter_id, version)
            adapter.status = AdapterStatus.ROLLED_BACK
            adapter.history.append({"ts": _now(), "event": "rolled_back", "reason": reason})
            self._save_registry()
            return adapter

    def get(self, adapter_id: str, version: str) -> Adapter:
        key = f"{adapter_id}@{version}"
        if key not in self._adapters:
            raise AdapterError(f"unknown adapter {key}")
        return self._adapters[key]

    def get_promoted(self, adapter_id: str) -> Optional[Adapter]:
        for a in self._adapters.values():
            if a.adapter_id == adapter_id and a.status == AdapterStatus.PROMOTED:
                return a
        return None

    def list(self) -> list[Adapter]:
        return sorted(self._adapters.values(), key=lambda a: (a.adapter_id, a.version))
