"""MCP tool server exposing the orchestrator to any MCP-speaking agent.

Finding #6: MCP is the de facto standard for agent tool access (97M+
monthly SDK downloads, 10,000+ public servers, now stewarded by the
Linux Foundation's Agentic AI Foundation alongside A2A). Any credible
edge agent runtime needs to speak MCP natively rather than bolting on
a proprietary tool protocol — this module is that surface.

Run standalone over stdio (for local agent frameworks / Claude Desktop
style clients):

    python -m edge_runtime.mcp_server

Or import `mcp` and mount it in a larger process.
"""

from __future__ import annotations

from typing import Optional

from mcp.server.fastmcp import FastMCP

from .orchestrator import Orchestrator
from .runtimes.base import ModelTier

mcp = FastMCP(
    name="edge-agent-runtime",
    instructions=(
        "Tools for orchestrating a local/edge AI agent runtime: checking device "
        "resource state, running inference with resource-aware model-tier "
        "selection, and managing the signed LoRA adapter lifecycle "
        "(register -> shadow-eval -> promote -> rollback)."
    ),
)

_orchestrator: Optional[Orchestrator] = None


def _get_orchestrator() -> Orchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = Orchestrator(actor="mcp-client")
    return _orchestrator


@mcp.tool()
def get_device_status() -> dict:
    """Get current device resource pressure (CPU/memory/battery/thermal/GPU)
    and which inference backends are currently reachable."""
    return _get_orchestrator().status()


@mcp.tool()
def run_inference(
    prompt: str,
    tier: str = "small",
    adapter_id: Optional[str] = None,
    max_tokens: int = 256,
    temperature: float = 0.2,
) -> dict:
    """Run a generation request. `tier` is one of nano/small/medium/large/cloud
    and is a *request*: the scheduler may downgrade it (or trigger hybrid
    edge-cloud fallback) based on live device resource pressure. If
    `adapter_id` is given, the currently PROMOTED version of that adapter is
    applied when the serving backend supports it."""
    return _get_orchestrator().chat(
        prompt,
        requested_tier=ModelTier(tier),
        adapter_id=adapter_id,
        max_tokens=max_tokens,
        temperature=temperature,
    )


@mcp.tool()
def list_adapters() -> list[dict]:
    """List all registered LoRA adapters and their lifecycle status
    (registered / shadow_eval / promoted / rolled_back / revoked)."""
    return _get_orchestrator().list_adapters()


@mcp.tool()
def promote_adapter(adapter_id: str, version: str) -> dict:
    """Promote a shadow-evaluated adapter version to live traffic. Fails
    closed if the signature doesn't verify or the recorded eval score is
    below its promotion threshold."""
    return _get_orchestrator().promote_adapter(adapter_id, version).to_dict()


@mcp.tool()
def rollback_adapter(adapter_id: str, version: str, reason: str) -> dict:
    """Roll back a promoted adapter version, e.g. after detecting drift or a
    safety regression."""
    return _get_orchestrator().rollback_adapter(adapter_id, version, reason).to_dict()


@mcp.tool()
def verify_audit_log() -> dict:
    """Recompute the audit log's hash chain and report whether it is intact
    (i.e. no entry has been tampered with or removed since it was written)."""
    return _get_orchestrator().verify_audit_chain()


if __name__ == "__main__":
    mcp.run()
