"""A dependency-free deterministic runtime for demos, CI, and offline dev.

This is what makes the prototype runnable without any local model server
installed. It simulates latency proportional to model tier and (when an
adapter is attached) reflects that in the response text, so the adapter
lifecycle and scheduler behavior can be exercised end-to-end without a GPU.
"""

from __future__ import annotations

import time
from typing import Optional

from .base import GenerationResult, ModelRuntime, ModelTier

_SIMULATED_LATENCY_MS = {
    ModelTier.NANO: 40.0,
    ModelTier.SMALL: 120.0,
    ModelTier.MEDIUM: 350.0,
    ModelTier.LARGE: 900.0,
    ModelTier.CLOUD: 600.0,
}

_TIER_MODELS = {
    ModelTier.NANO: ["mock-nano-0.5b-int4"],
    ModelTier.SMALL: ["mock-small-3b-int4"],
    ModelTier.MEDIUM: ["mock-medium-7b-int4"],
    ModelTier.LARGE: ["mock-large-14b-int4"],
    ModelTier.CLOUD: ["mock-cloud-frontier"],
}


class MockRuntime(ModelRuntime):
    name = "mock"

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return [m for models in _TIER_MODELS.values() for m in models]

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
        start = time.perf_counter()
        # Simulate compute time scaled by tier without actually sleeping
        # the full amount in tests; sleep a token amount capped low.
        simulated_ms = _SIMULATED_LATENCY_MS.get(tier, 200.0)
        time.sleep(min(simulated_ms, 15.0) / 1000.0)

        adapter_note = f" [adapter={adapter_id}]" if adapter_id else ""
        text = (
            f"(mock:{tier.value}{adapter_note}) response to: "
            f"{prompt.strip()[:200]}"
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return GenerationResult(
            text=text,
            model=model,
            backend=self.name,
            tier=tier,
            latency_ms=round(elapsed_ms, 2),
            adapter_id=adapter_id,
            prompt_tokens_est=max(1, len(prompt.split())),
            completion_tokens_est=min(max_tokens, 32),
            truncated=False,
            raw={"simulated": True},
        )
