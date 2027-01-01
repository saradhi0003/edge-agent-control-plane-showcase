"""Runtime abstraction layer.

Per finding #1 of the feasibility research, the inference substrate
(llama.cpp, Ollama, ONNX Runtime, ExecuTorch, MLX, ...) is a solved,
commoditized layer that this project deliberately does not reimplement.
Instead, `ModelRuntime` is a thin, uniform interface the orchestrator
programs against, and concrete backends (see `ollama_runtime.py`,
`mock_runtime.py`) adapt whatever engine is actually installed on the
device. A production build would add llama.cpp-server, ONNX Runtime,
ExecuTorch, and MLX adapters behind this same interface without
touching the scheduler, adapter registry, or API layer.
"""

from __future__ import annotations

import abc
import enum
from dataclasses import dataclass, field
from typing import Optional


class ModelTier(str, enum.Enum):
    """Coarse capability/cost tiers used by the scheduler.

    Mirrors the hardware/quantization envelope described in the research
    (NANO ~ sub-1B int4 for microcontrollers/embedded, up through CLOUD
    for hybrid edge-cloud fallback when local resources can't serve the
    request safely).
    """

    NANO = "nano"       # <=1B params, int4 — embedded / microcontroller class
    SMALL = "small"      # 1-4B params — phones, Jetson Orin Nano, AI PC NPU
    MEDIUM = "medium"     # 4-8B params — AI PC / laptop, Jetson AGX class
    LARGE = "large"      # 8B+ params — edge server / on-prem GPU box
    CLOUD = "cloud"      # hybrid fallback to a frontier model off-device


@dataclass
class GenerationResult:
    text: str
    model: str
    backend: str
    tier: ModelTier
    latency_ms: float
    # Reasoning models (Qwen3, DeepSeek-R1, ...) return their chain of
    # thought separately from the answer. Kept distinct rather than
    # concatenated: the answer is what a caller renders, while the trace
    # is what an auditor inspects.
    thinking: Optional[str] = None
    adapter_id: Optional[str] = None
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0
    truncated: bool = False
    raw: dict = field(default_factory=dict)


class RuntimeUnavailableError(RuntimeError):
    """Raised when a backend cannot serve a request (not installed, down)."""


class ModelRuntime(abc.ABC):
    """Common interface every inference backend adapter implements."""

    name: str = "base"

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Cheap liveness check (no model load) — used for health/status."""

    @abc.abstractmethod
    def list_models(self) -> list[str]:
        """Models this backend can currently serve."""

    @abc.abstractmethod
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
        """Run one generation request against this backend."""
