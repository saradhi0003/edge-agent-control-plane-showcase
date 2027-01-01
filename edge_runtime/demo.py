"""Demo mode — a simulated device, for showing the console without one.

The product governs AI agents on hardware you control. That makes it
awkward to demonstrate over a link: hosted, the resource monitor reports
the *host's* container, the model inventory is empty because no models are
installed there, and the audit chain resets on every cold start. A naive
hosted deployment therefore argues against the product rather than for it.

Demo mode substitutes a synthetic edge device — an eight-gigabyte branch
gateway under real memory pressure — so a visitor sees what the control
plane does. Three rules keep it honest:

1. **It announces itself.** The console shows a banner and the evidence
   report carries `demo_mode: true`. Nobody should be able to mistake a
   demo export for a record of real activity.
2. **Nothing claims to be real inference.** The demo backend returns
   clearly-labelled placeholder text. The scheduling decision, adapter
   resolution and audit trail are the parts being demonstrated, and those
   are the real code paths, not simulations of them.
3. **The device is under pressure on purpose.** A device sitting at
   nominal shows a scheduler that never does anything. This one sits just
   above the downgrade threshold, so every request demonstrates a real
   tier downgrade with its reasoning.
"""

from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from typing import Optional

from .resource_monitor import ResourceMonitor, ResourceSnapshot
from .runtimes.base import GenerationResult, ModelRuntime, ModelTier

# Models the simulated gateway has on disk. The mix is the point: one the
# control plane routes to, two it does not, and a tier mapping below that
# points at something absent.
DEMO_MODELS = [
    "qwen3:0.6b",          # routed -> nano
    "phi4-mini:3.8b",      # routed -> small
    "all-minilm:latest",   # ungoverned: an embedding model someone pulled
    "codellama:7b",        # ungoverned: pulled for a side project, never removed
]

DEMO_TIER_MODELS: dict[ModelTier, dict[str, str]] = {
    ModelTier.NANO: {"demo": "qwen3:0.6b"},
    ModelTier.SMALL: {"demo": "phi4-mini:3.8b"},
    ModelTier.MEDIUM: {"demo": "llama3.1:8b"},   # configured, never pulled
    ModelTier.LARGE: {"demo": "llama3.3:70b"},   # configured, never pulled
    ModelTier.CLOUD: {"demo": "frontier-via-gateway"},
}


def is_demo() -> bool:
    """True when running as a hosted demo.

    Auto-enables on Vercel, where a real device reading is impossible, so a
    deploy can never silently present container metrics as edge telemetry.
    """
    if os.environ.get("EDGE_RUNTIME_DEMO", "").lower() in {"1", "true", "yes"}:
        return True
    return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))


class DemoResourceMonitor(ResourceMonitor):
    """A branch gateway at 8 GB, sitting just over the downgrade threshold."""

    TOTAL_MB = 8192.0

    def sample(self) -> ResourceSnapshot:  # type: ignore[override]
        # Slow drift so the console looks alive, centred above the 0.80
        # memory downgrade threshold so the scheduler visibly acts.
        t = time.time()
        mem_pct = 84.0 + 3.2 * math.sin(t / 47.0)
        cpu_pct = 46.0 + 22.0 * math.sin(t / 23.0)
        thermal = 71.0 + 5.0 * math.sin(t / 61.0)

        return ResourceSnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(),
            cpu_percent=round(max(2.0, cpu_pct), 1),
            cpu_count=4,
            load_avg_1m=round(2.1 + 0.9 * math.sin(t / 31.0), 2),
            memory_total_mb=self.TOTAL_MB,
            memory_available_mb=round(self.TOTAL_MB * (1 - mem_pct / 100.0), 1),
            memory_percent=round(mem_pct, 1),
            disk_free_gb=41.6,
            battery_percent=None,          # a gateway, not a laptop
            battery_plugged=True,
            thermal_celsius=round(thermal, 1),
            notes=["simulated device — demo mode, not this machine"],
        )


class DemoRuntime(ModelRuntime):
    """Backend for the simulated device.

    Returns labelled placeholder text: this demonstrates governance, and
    pretending to do inference would be the one dishonest part of it.
    """

    name = "demo"

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return list(DEMO_MODELS)

    def generate(
        self,
        prompt: str,
        *,
        model: str,
        tier: ModelTier,
        adapter_id: Optional[str] = None,
        adapter_path: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> GenerationResult:
        applied = f" with adapter {adapter_id}" if adapter_id else ""
        text = (
            f"[demo mode — no model was run]\n\n"
            f"A real deployment would serve this prompt with {model} at the "
            f"{tier.value} tier{applied}. What is real on this page is "
            f"everything around the answer: the routing decision and its "
            f"reasoning, the adapter that was and wasn't allowed to apply, "
            f"and the audit entry now appended below."
        )
        return GenerationResult(
            text=text,
            model=model,
            backend=self.name,
            tier=tier,
            latency_ms=round(38.0 + len(prompt) * 0.4, 2),
            adapter_id=adapter_id,
            prompt_tokens_est=max(1, len(prompt) // 4),
            completion_tokens_est=len(text) // 4,
        )


def seed(orchestrator) -> None:
    """Populate a fresh demo instance with a plausible history.

    Serverless filesystems are ephemeral, so this runs on cold start and is
    idempotent — an already-seeded instance is left alone.
    """
    if orchestrator.registry.list():
        return

    # An adapter that cleared its gate and serves today.
    orchestrator.register_adapter(
        "claims-triage", "phi4-mini:3.8b", "v3", 16,
        b"demo-adapter-claims-triage-v3",
        {"owner": "Claims Automation", "source": "demo seed"},
    )
    orchestrator.shadow_eval_adapter("claims-triage", "v3", 0.88, 0.75)
    orchestrator.promote_adapter("claims-triage", "v3")

    # One that failed its gate and therefore cannot serve — the control
    # event an examiner actually wants to see.
    orchestrator.register_adapter(
        "fraud-scoring", "phi4-mini:3.8b", "v1", 8,
        b"demo-adapter-fraud-scoring-v1",
        {"owner": "Financial Crime", "source": "demo seed"},
    )
    orchestrator.shadow_eval_adapter("fraud-scoring", "v1", 0.52, 0.75)

    # A superseded version, rolled back after drift was detected.
    orchestrator.register_adapter(
        "claims-triage", "phi4-mini:3.8b", "v2", 16,
        b"demo-adapter-claims-triage-v2",
        {"owner": "Claims Automation", "source": "demo seed"},
    )
    orchestrator.shadow_eval_adapter("claims-triage", "v2", 0.81, 0.75)
    orchestrator.promote_adapter("claims-triage", "v2")
    orchestrator.rollback_adapter(
        "claims-triage", "v2", "output drift detected on total-loss decisions"
    )
    orchestrator.promote_adapter("claims-triage", "v3")

    # A little traffic, including a request for an adapter that never
    # cleared its gate, so the denial appears in the record.
    orchestrator.chat("Summarise claim 44192 for adjuster review.",
                      requested_tier=ModelTier.SMALL, adapter_id="claims-triage")
    orchestrator.chat("Is claim 44192 a total loss?",
                      requested_tier=ModelTier.MEDIUM)
    orchestrator.chat("Score claim 44192 for fraud indicators.",
                      requested_tier=ModelTier.SMALL, adapter_id="fraud-scoring")
