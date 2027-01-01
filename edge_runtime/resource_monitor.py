"""Resource monitoring for the edge control plane.

Samples CPU, memory, disk, battery/power, and (best-effort) GPU/NPU
pressure so the scheduler can make resource-adaptive decisions
(quantization tier, CPU/GPU offload, hybrid edge-cloud fallback), per
the "Resource monitoring and adaptation" section of the feasibility
research this project is based on.

GPU/NPU telemetry is intentionally best-effort: on most edge devices
there is no portable cross-vendor API, so we probe optional tools
(nvidia-smi) and degrade gracefully to `None` when unavailable rather
than failing the whole snapshot.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

import psutil


@dataclass
class ResourceSnapshot:
    """A point-in-time view of device resource pressure."""

    timestamp: str
    cpu_percent: float
    cpu_count: int
    load_avg_1m: Optional[float]
    memory_total_mb: float
    memory_available_mb: float
    memory_percent: float
    disk_free_gb: float
    battery_percent: Optional[float]
    battery_plugged: Optional[bool]
    gpu_percent: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None
    gpu_memory_total_mb: Optional[float] = None
    thermal_celsius: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def memory_pressure(self) -> float:
        """0.0 (idle) .. 1.0 (exhausted) memory pressure score."""
        return round(self.memory_percent / 100.0, 4)

    @property
    def is_battery_constrained(self) -> bool:
        """True when running on battery below a conservative threshold."""
        if self.battery_percent is None:
            return False
        return (not self.battery_plugged) and self.battery_percent < 30.0

    @property
    def is_thermal_constrained(self) -> bool:
        if self.thermal_celsius is None:
            return False
        return self.thermal_celsius >= 85.0


class ResourceMonitor:
    """Samples host resource state for the scheduler.

    Usage:
        monitor = ResourceMonitor()
        snap = monitor.sample()
    """

    def __init__(self, sample_interval_s: float = 0.0):
        # sample_interval_s > 0 makes psutil.cpu_percent block for a more
        # accurate reading; 0.0 uses the non-blocking "since last call" mode,
        # which is fine for a control loop that polls periodically.
        self._sample_interval_s = sample_interval_s
        self._has_nvidia_smi = shutil.which("nvidia-smi") is not None
        # In non-blocking mode psutil measures CPU *since the last call*, so
        # the first call in a process always returns 0.0. Prime it here so
        # the first real sample has a reference window and the first reading
        # a user sees isn't a flat zero on a busy machine.
        if not self._sample_interval_s:
            psutil.cpu_percent(None)
        self._last_cpu_t = time.monotonic()
        self._last_cpu: Optional[float] = None

    # Below this gap the non-blocking reading's window is too narrow to mean
    # anything, and psutil reports ~0 regardless of real load.
    _MIN_CPU_WINDOW_S = 0.4

    def _cpu_percent(self) -> float:
        """CPU load that stays honest however often it is asked for.

        Callers arrive at wildly different cadences — the console refreshes
        on a timer or a button, while the scheduler samples once per
        inference. "Since the last call" collapses to ~0 when two calls land
        close together, so a too-narrow window reuses the previous reading
        rather than reporting a zero the machine never saw.
        """
        if self._sample_interval_s:
            return psutil.cpu_percent(interval=self._sample_interval_s)

        now = time.monotonic()
        if now - self._last_cpu_t < self._MIN_CPU_WINDOW_S:
            if self._last_cpu is not None:
                return self._last_cpu
            # Nothing cached yet and no usable window: pay a brief blocking
            # measure once rather than open with a false zero.
            value = psutil.cpu_percent(interval=self._MIN_CPU_WINDOW_S)
        else:
            value = psutil.cpu_percent(None)

        self._last_cpu_t = time.monotonic()
        self._last_cpu = value
        return value

    def sample(self) -> ResourceSnapshot:
        notes: list[str] = []

        cpu_percent = self._cpu_percent()
        cpu_count = psutil.cpu_count(logical=True) or 1

        load_avg_1m: Optional[float] = None
        try:
            load_avg_1m = psutil.getloadavg()[0]
        except (AttributeError, OSError):
            notes.append("load_avg unavailable on this platform")

        vmem = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        battery_percent: Optional[float] = None
        battery_plugged: Optional[bool] = None
        try:
            batt = psutil.sensors_battery()
            if batt is not None:
                battery_percent = batt.percent
                battery_plugged = bool(batt.power_plugged)
        except (AttributeError, OSError):
            notes.append("battery telemetry unavailable (likely a server/desktop host)")

        thermal_celsius: Optional[float] = None
        try:
            temps = psutil.sensors_temperatures()
            if temps:
                all_readings = [t.current for group in temps.values() for t in group if t.current]
                if all_readings:
                    thermal_celsius = max(all_readings)
        except (AttributeError, OSError):
            notes.append("thermal telemetry unavailable")

        gpu_percent, gpu_used_mb, gpu_total_mb = self._sample_gpu(notes)

        return ResourceSnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(),
            cpu_percent=cpu_percent,
            cpu_count=cpu_count,
            load_avg_1m=load_avg_1m,
            memory_total_mb=round(vmem.total / (1024**2), 1),
            memory_available_mb=round(vmem.available / (1024**2), 1),
            memory_percent=vmem.percent,
            disk_free_gb=round(disk.free / (1024**3), 2),
            battery_percent=battery_percent,
            battery_plugged=battery_plugged,
            gpu_percent=gpu_percent,
            gpu_memory_used_mb=gpu_used_mb,
            gpu_memory_total_mb=gpu_total_mb,
            thermal_celsius=thermal_celsius,
            notes=notes,
        )

    def _sample_gpu(self, notes: list[str]):
        if not self._has_nvidia_smi:
            return None, None, None
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=True,
            )
            first_line = out.stdout.strip().splitlines()[0]
            util_str, used_str, total_str = [p.strip() for p in first_line.split(",")]
            return float(util_str), float(used_str), float(total_str)
        except Exception as exc:  # noqa: BLE001 - best-effort telemetry
            notes.append(f"nvidia-smi probe failed: {exc}")
            return None, None, None
