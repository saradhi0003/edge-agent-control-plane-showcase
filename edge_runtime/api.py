"""FastAPI control-plane surface.

Thin HTTP layer over `Orchestrator`. Kept intentionally small: this
prototype's job is to prove out the scheduling + adapter-lifecycle +
audit model end-to-end, not to be a full serving API. A production
build would add authn/authz (mTLS/OIDC), rate limiting, and request
tracing headers per OpenTelemetry GenAI semantic conventions (finding
#6) on top of this.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

_STATIC_DIR = Path(__file__).parent / "static"

from .adapters.registry import AdapterError, PromotionGateError, SignatureVerificationError
from .evidence import render_markdown
from .orchestrator import Orchestrator
from .runtimes.base import ModelTier, RuntimeUnavailableError
from .scheduler import NoBackendAvailableError

app = FastAPI(
    title="Edge Agent Runtime",
    description="Edge-native orchestration control plane for autonomous AI agents.",
    version="0.1.0",
)

orchestrator = Orchestrator()


class ChatRequest(BaseModel):
    prompt: str
    tier: ModelTier = ModelTier.SMALL
    adapter_id: str | None = None
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class AdapterRegisterRequest(BaseModel):
    adapter_id: str
    base_model: str
    version: str
    rank: int = Field(ge=1, le=256)
    content_b64: str
    metadata: dict = Field(default_factory=dict)


class AdapterShadowEvalRequest(BaseModel):
    score: float
    threshold: float = 0.0


class AdapterRollbackRequest(BaseModel):
    reason: str


@app.get("/v1/status")
def get_status():
    return orchestrator.status()


@app.post("/v1/chat")
def post_chat(req: ChatRequest):
    try:
        return orchestrator.chat(
            req.prompt,
            requested_tier=req.tier,
            adapter_id=req.adapter_id,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except NoBackendAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeUnavailableError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/v1/models")
def list_models():
    """Inventory of models on each backend, by governance state.

    Separate from /v1/status because it costs a call per backend and
    changes only when someone pulls or removes a model.
    """
    return orchestrator.model_inventory()


@app.get("/v1/adapters")
def list_adapters():
    return orchestrator.list_adapters()


@app.post("/v1/adapters", status_code=201)
def register_adapter(req: AdapterRegisterRequest):
    try:
        content = base64.b64decode(req.content_b64)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid base64 content: {exc}") from exc
    try:
        adapter = orchestrator.register_adapter(
            req.adapter_id, req.base_model, req.version, req.rank, content, req.metadata
        )
    except AdapterError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return adapter.to_dict()


@app.post("/v1/adapters/{adapter_id}/versions/{version}/shadow-eval")
def shadow_eval_adapter(adapter_id: str, version: str, req: AdapterShadowEvalRequest):
    try:
        adapter = orchestrator.shadow_eval_adapter(adapter_id, version, req.score, req.threshold)
    except AdapterError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return adapter.to_dict()


@app.post("/v1/adapters/{adapter_id}/versions/{version}/promote")
def promote_adapter(adapter_id: str, version: str):
    try:
        adapter = orchestrator.promote_adapter(adapter_id, version)
    except (SignatureVerificationError, PromotionGateError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AdapterError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return adapter.to_dict()


@app.post("/v1/adapters/{adapter_id}/versions/{version}/rollback")
def rollback_adapter(adapter_id: str, version: str, req: AdapterRollbackRequest):
    try:
        adapter = orchestrator.rollback_adapter(adapter_id, version, req.reason)
    except AdapterError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return adapter.to_dict()


@app.get("/v1/audit/verify")
def verify_audit():
    return orchestrator.verify_audit_chain()


@app.get("/v1/audit/entries")
def audit_entries(limit: int = 40):
    limit = max(1, min(limit, 500))
    return {"entries": orchestrator.recent_audit_entries(limit)}


@app.get("/v1/evidence")
def evidence(
    since: str | None = None,
    until: str | None = None,
    organization: str | None = None,
    format: Literal["json", "markdown"] = "json",
):
    """Compile the audit log into an evidence report for an examiner.

    `format=markdown` returns the readable document; the JSON form is for
    onward processing into a GRC platform.
    """
    report = orchestrator.evidence_report(since=since, until=until, organization=organization)
    if format == "markdown":
        return PlainTextResponse(render_markdown(report), media_type="text/markdown")
    return report


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/", include_in_schema=False)
def dashboard():
    """Operator console.

    The control plane's decisions (which tier, and why) are the product;
    without a view of them this surface is only legible through curl.
    """
    return FileResponse(_STATIC_DIR / "dashboard.html")
