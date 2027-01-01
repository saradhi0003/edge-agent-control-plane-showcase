"""Command-line front-end for the edge agent runtime control plane."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .orchestrator import Orchestrator
from .runtimes.base import ModelTier

app = typer.Typer(help="Edge-native orchestration control plane for autonomous AI agents.")
adapters_app = typer.Typer(help="Manage the signed LoRA adapter lifecycle.")
app.add_typer(adapters_app, name="adapters")


def _print(obj) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


@app.command()
def status():
    """Show current device resource pressure and backend availability."""
    _print(Orchestrator(actor="cli").status())


@app.command()
def chat(
    prompt: str,
    tier: ModelTier = typer.Option(ModelTier.SMALL, help="Requested model tier."),
    adapter_id: Optional[str] = typer.Option(None, help="Promoted adapter to apply, if any."),
    max_tokens: int = typer.Option(256),
    temperature: float = typer.Option(0.2),
):
    """Run one generation request through the resource-aware scheduler."""
    result = Orchestrator(actor="cli").chat(
        prompt, requested_tier=tier, adapter_id=adapter_id, max_tokens=max_tokens, temperature=temperature
    )
    _print(result)


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Start the FastAPI control-plane server."""
    import uvicorn

    uvicorn.run("edge_runtime.api:app", host=host, port=port, reload=reload)


@app.command("serve-mcp")
def serve_mcp():
    """Start the MCP tool server over stdio."""
    from .mcp_server import mcp

    mcp.run()


@app.command("verify-audit")
def verify_audit():
    """Recompute the audit log hash chain and report whether it is intact."""
    _print(Orchestrator(actor="cli").verify_audit_chain())


@app.command()
def evidence(
    since: Optional[str] = typer.Option(None, help="ISO timestamp lower bound, e.g. 2026-09-01."),
    until: Optional[str] = typer.Option(None, help="ISO timestamp upper bound."),
    organization: Optional[str] = typer.Option(None, help="Name to print on the report."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of the document."),
    out: Optional[Path] = typer.Option(None, help="Write to a file instead of stdout."),
):
    """Compile the audit log into an evidence report for an examiner."""
    from .evidence import render_markdown

    report = Orchestrator(actor="cli").evidence_report(
        since=since, until=until, organization=organization
    )
    text = json.dumps(report, indent=2, default=str) if json_out else render_markdown(report)
    if out:
        Path(out).write_text(text)
        typer.echo(f"wrote {out}")
    else:
        typer.echo(text)


@adapters_app.command("list")
def adapters_list():
    _print(Orchestrator(actor="cli").list_adapters())


@adapters_app.command("register")
def adapters_register(
    adapter_id: str,
    base_model: str,
    version: str,
    rank: int = 16,
    file: Path = typer.Option(..., exists=True, readable=True, help="Path to the adapter artifact."),
):
    content = Path(file).read_bytes()
    orch = Orchestrator(actor="cli")
    adapter = orch.register_adapter(adapter_id, base_model, version, rank, content, {"source_file": str(file)})
    _print(adapter.to_dict())


@adapters_app.command("shadow-eval")
def adapters_shadow_eval(adapter_id: str, version: str, score: float, threshold: float = 0.0):
    orch = Orchestrator(actor="cli")
    adapter = orch.shadow_eval_adapter(adapter_id, version, score, threshold)
    _print(adapter.to_dict())


@adapters_app.command("promote")
def adapters_promote(adapter_id: str, version: str):
    orch = Orchestrator(actor="cli")
    adapter = orch.promote_adapter(adapter_id, version)
    _print(adapter.to_dict())


@adapters_app.command("rollback")
def adapters_rollback(adapter_id: str, version: str, reason: str):
    orch = Orchestrator(actor="cli")
    adapter = orch.rollback_adapter(adapter_id, version, reason)
    _print(adapter.to_dict())


if __name__ == "__main__":
    app()
