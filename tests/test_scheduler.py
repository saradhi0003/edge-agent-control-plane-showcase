from dataclasses import replace

from edge_runtime.resource_monitor import ResourceMonitor, ResourceSnapshot
from edge_runtime.runtimes.base import ModelTier
from edge_runtime.runtimes.mock_runtime import MockRuntime
from edge_runtime.scheduler import Scheduler, SchedulerPolicy


def _base_snapshot(**overrides) -> ResourceSnapshot:
    snap = ResourceSnapshot(
        timestamp="2026-01-01T00:00:00+00:00",
        cpu_percent=10.0,
        cpu_count=8,
        load_avg_1m=0.5,
        memory_total_mb=16000.0,
        memory_available_mb=12000.0,
        memory_percent=25.0,
        disk_free_gb=100.0,
        battery_percent=None,
        battery_plugged=None,
    )
    return replace(snap, **overrides)


class FixedMonitor(ResourceMonitor):
    def __init__(self, snapshot: ResourceSnapshot):
        self._snapshot = snapshot

    def sample(self) -> ResourceSnapshot:  # type: ignore[override]
        return self._snapshot


DEFAULT_TIER_MODELS = {
    ModelTier.NANO: {"mock": "mock-nano-0.5b-int4"},
    ModelTier.SMALL: {"mock": "mock-small-3b-int4"},
    ModelTier.MEDIUM: {"mock": "mock-medium-7b-int4"},
    ModelTier.LARGE: {"mock": "mock-large-14b-int4"},
    ModelTier.CLOUD: {"mock": "mock-cloud-frontier"},
}


def make_scheduler(snapshot: ResourceSnapshot, policy: SchedulerPolicy | None = None) -> Scheduler:
    return Scheduler(
        monitor=FixedMonitor(snapshot),
        backends=[MockRuntime()],
        tier_models=DEFAULT_TIER_MODELS,
        policy=policy or SchedulerPolicy(),
    )


def test_nominal_resources_serve_requested_tier():
    sched = make_scheduler(_base_snapshot())
    decision = sched.decide(ModelTier.MEDIUM)
    assert decision.resolved_tier == ModelTier.MEDIUM
    assert decision.backend_name == "mock"
    assert "nominal" in " ".join(decision.reasons)


def test_high_memory_pressure_downgrades_one_tier():
    snap = _base_snapshot(memory_percent=85.0)
    sched = make_scheduler(snap)
    decision = sched.decide(ModelTier.MEDIUM)
    assert decision.resolved_tier == ModelTier.SMALL


def test_critical_memory_pressure_downgrades_two_tiers():
    snap = _base_snapshot(memory_percent=96.0)
    sched = make_scheduler(snap)
    decision = sched.decide(ModelTier.MEDIUM)
    assert decision.resolved_tier == ModelTier.NANO


def test_low_battery_downgrades():
    snap = _base_snapshot(battery_percent=15.0, battery_plugged=False)
    sched = make_scheduler(snap)
    decision = sched.decide(ModelTier.SMALL)
    assert decision.resolved_tier == ModelTier.NANO


def test_plugged_in_low_battery_is_not_constrained():
    snap = _base_snapshot(battery_percent=15.0, battery_plugged=True)
    sched = make_scheduler(snap)
    decision = sched.decide(ModelTier.SMALL)
    assert decision.resolved_tier == ModelTier.SMALL


def test_double_critical_pressure_triggers_cloud_fallback():
    snap = _base_snapshot(memory_percent=97.0, thermal_celsius=95.0)
    sched = make_scheduler(snap)
    decision = sched.decide(ModelTier.MEDIUM)
    assert decision.resolved_tier == ModelTier.CLOUD
    assert any("hybrid edge-cloud fallback" in r for r in decision.reasons)


def test_execute_runs_backend_and_returns_result():
    sched = make_scheduler(_base_snapshot())
    decision = sched.decide(ModelTier.SMALL)
    result = sched.execute("hello world", decision)
    assert result.backend == "mock"
    assert result.tier == ModelTier.SMALL
    assert "hello world" in result.text


def test_backend_up_but_model_not_pulled_is_skipped():
    """A live backend that lacks the tier's model must not be selected.

    `is_available()` is only a daemon liveness probe, so a backend can be
    reachable while the mapped model was never pulled. The scheduler has
    to consult the backend's inventory, otherwise it hands back a
    decision that only fails later, at generate() time.
    """
    tier_models = {
        ModelTier.NANO: {"mock": "mock-nano-0.5b-int4"},
        ModelTier.SMALL: {"mock": "never-pulled-7b"},
    }
    sched = Scheduler(
        monitor=FixedMonitor(_base_snapshot()),
        backends=[MockRuntime()],
        tier_models=tier_models,
        policy=SchedulerPolicy(),
    )

    decision = sched.decide(ModelTier.SMALL)

    # Resources are nominal, so SMALL was resource-appropriate; it is only
    # the missing artifact that forces the walk down to NANO.
    assert decision.resolved_tier == ModelTier.NANO
    assert decision.model == "mock-nano-0.5b-int4"
    assert any("never-pulled-7b" in r for r in decision.reasons)
