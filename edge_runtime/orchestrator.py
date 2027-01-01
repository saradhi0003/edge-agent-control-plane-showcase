"""Wires the control-plane components together.

This is the one place that knows about all the modules; `api.py`,
`mcp_server.py`, and `cli.py` are all thin front-ends over a single
`Orchestrator` instance so that the FastAPI surface, the MCP tool
surface, and the CLI stay behaviorally identical (finding #6: a
credible runtime must speak MCP natively alongside any REST/CLI
surface, not bolt it on as an afterthought).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

from .adapters.registry import Adapter, AdapterRegistry
from .audit import AuditLog
from .demo import (
    DEMO_TIER_MODELS,
    DemoResourceMonitor,
    DemoRuntime,
    is_demo,
)
from .evidence import build_report
from .resource_monitor import ResourceMonitor
from .runtimes.base import ModelTier, RuntimeUnavailableError
from .runtimes.mock_runtime import MockRuntime
from .runtimes.ollama_runtime import OllamaRuntime
from .scheduler import Scheduler, SchedulerPolicy, SchedulingDecision

DEFAULT_TIER_MODELS: dict[ModelTier, dict[str, str]] = {
    ModelTier.NANO: {"ollama": "qwen3:0.6b", "mock": "mock-nano-0.5b-int4"},
    ModelTier.SMALL: {"ollama": "llama3.2:3b", "mock": "mock-small-3b-int4"},
    ModelTier.MEDIUM: {"ollama": "llama3.1:8b", "mock": "mock-medium-7b-int4"},
    ModelTier.LARGE: {"mock": "mock-large-14b-int4"},
    ModelTier.CLOUD: {"mock": "mock-cloud-frontier"},
}


def _ensure_writable(data_dir: str) -> str:
    """Return data_dir if usable, else a /tmp fallback.

    Serverless filesystems (e.g. Vercel) are read-only outside /tmp, and
    the registry/audit log write under data_dir at startup — without the
    fallback the app would crash at import time there.
    """
    try:
        path = Path(data_dir)
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write-probe"
        probe.touch()
        probe.unlink()
        return data_dir
    except OSError:
        fallback = os.path.join(tempfile.gettempdir(), "edge-runtime-data")
        Path(fallback).mkdir(parents=True, exist_ok=True)
        return fallback


class Orchestrator:
    def __init__(
        self,
        data_dir: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
        actor: str = "system",
        demo: Optional[bool] = None,
    ):
        self.data_dir = _ensure_writable(data_dir or os.environ.get("EDGE_RUNTIME_DATA_DIR", "./data"))
        self.actor = actor
        # Hosted, there is no device to read and no models installed, so a
        # real reading would be the host's container presented as edge
        # telemetry. Demo mode substitutes a declared simulated device.
        self.demo_mode = demo if demo is not None else is_demo()

        if self.demo_mode:
            self.monitor = DemoResourceMonitor()
            self.backends = [DemoRuntime()]
            tier_models = DEMO_TIER_MODELS
        else:
            self.monitor = ResourceMonitor()
            self.backends = [
                OllamaRuntime(
                    base_url=ollama_base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
                    timeout_s=float(os.environ.get("OLLAMA_TIMEOUT_S", "300")),
                ),
                MockRuntime(),
            ]
            tier_models = DEFAULT_TIER_MODELS

        self.scheduler = Scheduler(
            monitor=self.monitor,
            backends=self.backends,
            tier_models=tier_models,
            policy=SchedulerPolicy(),
        )
        self.registry = AdapterRegistry(storage_dir=f"{self.data_dir}/adapters")
        self.audit = AuditLog(path=f"{self.data_dir}/audit/audit.jsonl")

        self.audit.record(
            "orchestrator_started",
            self.actor,
            {"backends": [b.name for b in self.backends], "demo_mode": self.demo_mode},
        )

    # -- status -----------------------------------------------
    def status(self) -> dict:
        snap = self.monitor.sample()
        backend_status = {b.name: b.is_available() for b in self.backends}
        policy = self.scheduler.policy
        return {
            "demo_mode": self.demo_mode,
            "resource": snap.to_dict(),
            "backends": backend_status,
            "adapters_promoted": [
                a.adapter_id for a in self.registry.list() if a.status.value == "promoted"
            ],
            # Surfaced so a caller can show a reading against the threshold
            # that would act on it, rather than a bare number.
            "policy": {
                "memory_pressure_downgrade": policy.memory_pressure_downgrade,
                "memory_pressure_critical": policy.memory_pressure_critical,
                "cpu_busy_percent": policy.cpu_busy_percent,
                "battery_low_percent": policy.battery_low_percent,
                "thermal_downgrade_celsius": policy.thermal_downgrade_celsius,
                "thermal_critical_celsius": policy.thermal_critical_celsius,
                "allow_cloud_fallback": policy.allow_cloud_fallback,
            },
            "tier_models": {
                tier.value: models for tier, models in self.scheduler.tier_models.items()
            },
        }

    def model_inventory(self) -> dict:
        """Every model present on each live backend, by governance state.

        Deliberately not folded into `status()`: `list_models()` is a network
        call per backend, and `status()` is polled on a short interval. An
        inventory changes when someone pulls a model, not every few seconds.

        Three states, because "what is installed" and "what we route to" are
        different questions and the gap between them is the interesting part:

        - ``routed``      — present, and a tier maps to it
        - ``ungoverned``  — present, but nothing routes to it: it can be
                            invoked outside this control plane entirely
        - ``missing``     — a tier maps to it, but it was never pulled
        """
        # tier_models is tier -> {backend: model}; invert to backend -> {model: [tiers]}
        routed: dict[str, dict[str, list[str]]] = {}
        for tier, mapping in self.scheduler.tier_models.items():
            for backend_name, model in mapping.items():
                routed.setdefault(backend_name, {}).setdefault(model, []).append(tier.value)

        order = {"routed": 0, "ungoverned": 1, "missing": 2}
        backends: list[dict] = []
        totals = {"routed": 0, "ungoverned": 0, "missing": 0}

        for backend in self.backends:
            mapped = routed.get(backend.name, {})
            present: list[str] = []
            error: Optional[str] = None
            available = backend.is_available()
            if available:
                try:
                    present = sorted(backend.list_models())
                except RuntimeUnavailableError as exc:
                    available, error = False, str(exc)

            models = [
                {
                    "model": m,
                    "state": "routed" if m in mapped else "ungoverned",
                    "tiers": mapped.get(m, []),
                }
                for m in present
            ]
            # A tier pointing at an absent model is a live misconfiguration;
            # today it only surfaces as a scheduler reason string mid-request.
            models += [
                {"model": m, "state": "missing", "tiers": tiers}
                for m, tiers in mapped.items()
                if m not in present
            ]
            models.sort(key=lambda r: (order[r["state"]], r["model"]))

            for r in models:
                totals[r["state"]] += 1
            backends.append({
                "backend": backend.name,
                "available": available,
                "error": error,
                "models": models,
            })

        return {"backends": backends, "totals": totals}

    def recent_audit_entries(self, limit: int = 40) -> list[dict]:
        """Most recent audit entries, newest first."""
        entries = self.audit.all_entries()
        return [e.to_dict() for e in reversed(entries[-limit:])]

    def evidence_report(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
        organization: Optional[str] = None,
    ) -> dict:
        """Compile the audit log into an examiner-shaped evidence report.

        Deliberately not audited itself: producing evidence is a read, and
        recording it would append to the very log under examination.
        """
        ok, err = self.audit.verify_chain()
        return build_report(
            self.audit.all_entries(),
            chain_ok=ok,
            chain_error=err,
            adapters=self.list_adapters(),
            since=since,
            until=until,
            organization=organization,
            demo_mode=self.demo_mode,
        )

    # -- inference -----------------------------------------------
    def chat(
        self,
        prompt: str,
        requested_tier: ModelTier = ModelTier.SMALL,
        adapter_id: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> dict:
        decision: SchedulingDecision = self.scheduler.decide(requested_tier)

        adapter_path = None
        resolved_adapter_id = None
        adapter_warning = None
        if adapter_id:
            promoted = self.registry.get_promoted(adapter_id)
            if promoted is None:
                adapter_warning = (
                    f"requested adapter {adapter_id!r} is not in promoted state; serving without it"
                )
                self.audit.record(
                    "chat_adapter_not_promoted",
                    self.actor,
                    {"adapter_id": adapter_id, "prompt_preview": prompt[:120]},
                )
            else:
                adapter_path = promoted.artifact_path
                resolved_adapter_id = f"{promoted.adapter_id}@{promoted.version}"

        self.audit.record(
            "scheduling_decision",
            self.actor,
            {**decision.to_dict(), "adapter_requested": adapter_id},
        )

        try:
            result = self.scheduler.execute(
                prompt,
                decision,
                adapter_id=resolved_adapter_id,
                adapter_path=adapter_path,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            # Failures are as much a part of the compliance record as
            # completions — an examiner should see errored requests too.
            self.audit.record(
                "inference_failed",
                self.actor,
                {
                    "backend": decision.backend_name,
                    "model": decision.model,
                    "tier": decision.resolved_tier.value,
                    "adapter_id": resolved_adapter_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            raise

        self.audit.record(
            "inference_completed",
            self.actor,
            {
                "backend": result.backend,
                "model": result.model,
                "tier": result.tier.value,
                "adapter_id": result.adapter_id,
                "latency_ms": result.latency_ms,
                "prompt_tokens_est": result.prompt_tokens_est,
                "completion_tokens_est": result.completion_tokens_est,
            },
        )

        return {
            "text": result.text,
            "thinking": result.thinking,
            "model": result.model,
            "backend": result.backend,
            "tier": result.tier.value,
            "adapter_id": result.adapter_id,
            "adapter_warning": adapter_warning,
            "latency_ms": result.latency_ms,
            "truncated": result.truncated,
            "prompt_tokens_est": result.prompt_tokens_est,
            "completion_tokens_est": result.completion_tokens_est,
            "scheduling": decision.to_dict(),
        }

    # -- adapter lifecycle -----------------------------------------------
    def register_adapter(
        self, adapter_id: str, base_model: str, version: str, rank: int, content: bytes, metadata: dict
    ) -> Adapter:
        adapter = self.registry.register(
            adapter_id, base_model=base_model, version=version, rank=rank, content=content, metadata=metadata
        )
        self.audit.record(
            "adapter_registered",
            self.actor,
            {
                "adapter_id": adapter_id,
                "version": version,
                "base_model": base_model,
                "rank": rank,
                "content_sha256": adapter.content_sha256,
            },
        )
        return adapter

    def shadow_eval_adapter(self, adapter_id: str, version: str, score: float, threshold: float) -> Adapter:
        adapter = self.registry.record_shadow_eval(adapter_id, version, score=score, threshold=threshold)
        self.audit.record(
            "adapter_shadow_eval",
            self.actor,
            {"adapter_id": adapter_id, "version": version, "score": score, "threshold": threshold},
        )
        return adapter

    def promote_adapter(self, adapter_id: str, version: str) -> Adapter:
        adapter = self.registry.promote(adapter_id, version)
        self.audit.record(
            "adapter_promoted",
            self.actor,
            {"adapter_id": adapter_id, "version": version, "eval_score": adapter.eval_score},
        )
        return adapter

    def rollback_adapter(self, adapter_id: str, version: str, reason: str) -> Adapter:
        adapter = self.registry.rollback(adapter_id, version, reason=reason)
        self.audit.record(
            "adapter_rolled_back", self.actor, {"adapter_id": adapter_id, "version": version, "reason": reason}
        )
        return adapter

    def list_adapters(self) -> list[dict]:
        return [a.to_dict() for a in self.registry.list()]

    # -- audit -----------------------------------------------
    def verify_audit_chain(self) -> dict:
        ok, error = self.audit.verify_chain()
        return {"ok": ok, "error": error, "entry_count": len(self.audit.all_entries())}
