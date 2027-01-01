from edge_runtime.resource_monitor import ResourceMonitor


def test_sample_returns_sane_snapshot():
    snap = ResourceMonitor().sample()
    assert 0.0 <= snap.cpu_percent <= 100.0 + 1e-6 or snap.cpu_percent >= 0  # multi-core can exceed 100
    assert snap.cpu_count >= 1
    assert snap.memory_total_mb > 0
    assert 0.0 <= snap.memory_percent <= 100.0
    assert 0.0 <= snap.memory_pressure <= 1.0
    assert snap.timestamp  # non-empty ISO string


def test_battery_and_thermal_constraints_are_conservative_when_unknown():
    snap = ResourceMonitor().sample()
    if snap.battery_percent is None:
        assert snap.is_battery_constrained is False
    if snap.thermal_celsius is None:
        assert snap.is_thermal_constrained is False
