"""Resource-adaptive scheduler.

Implements the adaptation strategies described in the research's
"Resource monitoring and adaptation" section: model swapping across
quantization/capability tiers, CPU/GPU offload is left to the backend,
and hybrid edge-cloud fallback when local resources can't safely serve
a request. This module makes the *decision*; the caller (see `api.py`)
executes it against a `ModelRuntime`.

Design note: this is deliberately a small, explainable rule engine
rather than a learned policy — for a compliance-oriented control plane,
every scheduling decision should be auditable in plain language (see
`audit.py`), which a black-box policy would undermine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .resource_monitor import ResourceMonitor, ResourceSnapshot
from .runtimes.base import ModelRuntime, ModelTier, RuntimeUnavailableError

# Capability ordering, low -> high. Downgrades step left; hybrid
# edge-cloud fallback is the (rare) escape hatch to the right.
_TIER_ORDER: list[ModelTier] = [
    ModelTier.NANO,
    ModelTier.SMALL,
    ModelTier.MEDIUM,
    ModelTier.LARGE,
    ModelTier.CLOUD,
]


class NoBackendAvailableError(RuntimeError):
    """Raised when no configured backend can serve any tier right now."""


@dataclass
class SchedulerPolicy:
    """Thresholds that trigger a downgrade or hybrid fallback.

    Defaults are conservative starting points, not benchmarked constants
    — the research explicitly flags energy/thermal-aware scheduling as
    an active research area (finding on resource monitoring), so these
    are meant to be tuned per fleet/device class.
    """

    memory_pressure_downgrade: float = 0.80  # 0..1, from ResourceSnapshot.memory_pressure
    memory_pressure_critical: float = 0.93
    cpu_busy_percent: float = 90.0
    battery_low_percent: float = 30.0
    thermal_downgrade_celsius: float = 80.0
    thermal_critical_celsius: float = 90.0
    allow_cloud_fallback: bool = True


@dataclass
class SchedulingDecision:
    requested_tier: ModelTier
    resolved_tier: ModelTier
    backend_name: str
    model: str
    reasons: list[str] = field(default_factory=list)
    snapshot: Optional[ResourceSnapshot] = None

    def to_dict(self) -> dict:
        return {
            "requested_tier": self.requested_tier.value,
            "resolved_tier": self.resolved_tier.value,
            "backend": self.backend_name,
            "model": self.model,
            "reasons": self.reasons,
            "snapshot": self.snapshot.to_dict() if self.snapshot else None,
        }


class Scheduler:
    def __init__(
        self,
        monitor: ResourceMonitor,
        backends: list[ModelRuntime],
        tier_models: dict[ModelTier, dict[str, str]],
        policy: Optional[SchedulerPolicy] = None,
    ):
        """
        backends: ordered by preference (first = most preferred when tied).
        tier_models: {tier: {backend_name: model_name}} — which concrete
            model a given backend should load to serve a given tier.
        """
        self.monitor = monitor
        self.backends = backends
        self.tier_models = tier_models
        self.policy = policy or SchedulerPolicy()

    def _resolve_tier(self, requested: ModelTier, snap: ResourceSnapshot) -> tuple[ModelTier, list[str]]:
        reasons: list[str] = []
        idx = _TIER_ORDER.index(requested)
        p = self.policy

        downgrades = 0
        if snap.memory_pressure >= p.memory_pressure_critical:
            downgrades += 2
            reasons.append(
                f"memory pressure {snap.memory_pressure:.2f} >= critical {p.memory_pressure_critical:.2f}: downgrade x2"
            )
        elif snap.memory_pressure >= p.memory_pressure_downgrade:
            downgrades += 1
            reasons.append(
                f"memory pressure {snap.memory_pressure:.2f} >= threshold {p.memory_pressure_downgrade:.2f}: downgrade x1"
            )

        if snap.cpu_percent >= p.cpu_busy_percent:
            downgrades += 1
            reasons.append(f"cpu busy {snap.cpu_percent:.1f}% >= {p.cpu_busy_percent:.1f}%: downgrade x1")

        if snap.is_thermal_constrained or (
            snap.thermal_celsius is not None and snap.thermal_celsius >= p.thermal_downgrade_celsius
        ):
            downgrades += 1
            if snap.thermal_celsius is not None:
                reasons.append(f"thermal {snap.thermal_celsius}C >= {p.thermal_downgrade_celsius}C: downgrade x1")
            else:
                reasons.append("platform reports thermal pressure (no sensor reading): downgrade x1")

        if snap.is_battery_constrained:
            downgrades += 1
            reasons.append(
                f"battery {snap.battery_percent}% on battery power < {p.battery_low_percent}%: downgrade x1"
            )

        new_idx = max(0, idx - downgrades)

        # Hybrid edge-cloud fallback: if the device is so constrained that
        # even the nano tier is unsafe (critical memory + critical thermal
        # simultaneously), escalate to cloud instead of degrading quality
        # silently — mirrors Cactus's uncertainty-triggered handoff pattern
        # referenced in the research, generalized to a resource trigger.
        critical = (
            snap.memory_pressure >= p.memory_pressure_critical
            and snap.thermal_celsius is not None
            and snap.thermal_celsius >= p.thermal_critical_celsius
        )
        if critical and p.allow_cloud_fallback:
            reasons.append("device critically constrained on 2+ axes: hybrid edge-cloud fallback")
            return ModelTier.CLOUD, reasons

        if downgrades > 0:
            reasons.append(
                f"resolved tier {_TIER_ORDER[new_idx].value} (requested {requested.value}, -{downgrades})"
            )
        else:
            reasons.append(f"resources nominal: serving requested tier {requested.value}")

        return _TIER_ORDER[new_idx], reasons

    def decide(self, requested_tier: ModelTier = ModelTier.SMALL) -> SchedulingDecision:
        snap = self.monitor.sample()
        resolved_tier, reasons = self._resolve_tier(requested_tier, snap)

        # Walk down from resolved_tier looking for an available backend +
        # model mapping; this handles the case where the "right" tier is
        # resource-appropriate but no backend actually has that model.
        search_order = _TIER_ORDER[_TIER_ORDER.index(resolved_tier) :: -1]
        # `is_available()` is only a daemon-liveness check, so a backend can
        # be up while the tier's model was never pulled. Consult the
        # backend's inventory too, otherwise the walk below "succeeds" and
        # the failure surfaces later as a generate() error. Cached per
        # decision: list_models() is a network call for remote backends.
        inventory: dict[str, set[str]] = {}

        def _has_model(backend: ModelRuntime, model: str) -> bool:
            if backend.name not in inventory:
                try:
                    inventory[backend.name] = set(backend.list_models())
                except RuntimeUnavailableError:
                    inventory[backend.name] = set()
            return model in inventory[backend.name]

        for tier in search_order:
            candidates = self.tier_models.get(tier, {})
            for backend in self.backends:
                model = candidates.get(backend.name)
                if not model:
                    continue
                if not backend.is_available():
                    continue
                if not _has_model(backend, model):
                    reasons.append(
                        f"{backend.name} is up but has no {model} pulled: skipping"
                    )
                    continue
                if tier != resolved_tier:
                    reasons.append(
                        f"no available backend for {resolved_tier.value}; further downgraded to {tier.value}"
                    )
                return SchedulingDecision(
                    requested_tier=requested_tier,
                    resolved_tier=tier,
                    backend_name=backend.name,
                    model=model,
                    reasons=reasons,
                    snapshot=snap,
                )

        raise NoBackendAvailableError(
            f"No available backend could serve any tier at or below {resolved_tier.value}"
        )

    def execute(self, prompt: str, decision: SchedulingDecision, **gen_kwargs):
        backend = next(b for b in self.backends if b.name == decision.backend_name)
        try:
            return backend.generate(
                prompt, model=decision.model, tier=decision.resolved_tier, **gen_kwargs
            )
        except RuntimeUnavailableError:
            raise
