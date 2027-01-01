"""Adapter for Ollama — the dominant local-deployment runtime in 2026
(finding #1: ~175k+ GitHub stars, ~100-200MB idle RAM footprint). This
project orchestrates on top of it rather than reimplementing model
serving.

Requires a local Ollama daemon (default http://localhost:11434). Safe to
import and construct even when Ollama isn't installed/running —
`is_available()` returns False and `generate()` raises
`RuntimeUnavailableError`, letting the scheduler fall back to another
backend or tier.
"""

from __future__ import annotations

import time
from typing import Optional

import httpx

from .base import GenerationResult, ModelRuntime, ModelTier, RuntimeUnavailableError


class OllamaRuntime(ModelRuntime):
    name = "ollama"

    # CPU-only edge devices generate at single-digit-to-tens of tokens/sec,
    # and a reasoning model spends most of its budget thinking before it
    # emits anything, so a request can legitimately run for minutes. The
    # old 30s default turned that into a spurious backend-unavailable error.
    def __init__(self, base_url: str = "http://localhost:11434", timeout_s: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except httpx.HTTPError as exc:
            raise RuntimeUnavailableError(f"Ollama not reachable at {self.base_url}") from exc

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
        # Note: LoRA hot-swap via Ollama's HTTP API is not yet generally
        # available the way LoRAX/S-LoRA multi-adapter serving is on GPU
        # servers (finding #2) — adapter_path is accepted for interface
        # symmetry with future backends (vLLM/LoRAX-style) and is
        # recorded in the audit trail even when this backend can't apply
        # it at inference time.
        start = time.perf_counter()
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        try:
            resp = httpx.post(
                f"{self.base_url}/api/generate", json=payload, timeout=self._timeout_s
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeUnavailableError(f"Ollama generate failed: {exc}") from exc

        data = resp.json()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # A reasoning model spends its num_predict budget on `thinking`
        # first, so hitting the cap yields done=True with an empty
        # `response`. Treat that as truncation, otherwise the caller gets
        # a silent blank answer and no indication why.
        truncated = not data.get("done", True) or data.get("done_reason") == "length"

        return GenerationResult(
            text=data.get("response", ""),
            model=model,
            backend=self.name,
            tier=tier,
            latency_ms=round(elapsed_ms, 2),
            thinking=data.get("thinking") or None,
            adapter_id=adapter_id,
            prompt_tokens_est=data.get("prompt_eval_count", 0) or 0,
            completion_tokens_est=data.get("eval_count", 0) or 0,
            truncated=truncated,
            raw=data,
        )
