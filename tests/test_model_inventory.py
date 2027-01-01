import pytest

from edge_runtime.orchestrator import Orchestrator
from edge_runtime.runtimes.base import (
    GenerationResult,
    ModelRuntime,
    ModelTier,
    RuntimeUnavailableError,
)


class FakeRuntime(ModelRuntime):
    """Backend whose availability and inventory are controllable."""

    def __init__(self, name, models, available=True, raises=False):
        self.name = name
        self._models = models
        self._available = available
        self._raises = raises

    def is_available(self) -> bool:
        return self._available

    def list_models(self) -> list[str]:
        if self._raises:
            raise RuntimeUnavailableError(f"{self.name} not reachable")
        return list(self._models)

    def generate(self, prompt, *, model, tier, **kw):  # pragma: no cover - unused
        return GenerationResult(text="", model=model, backend=self.name, tier=tier, latency_ms=0.0)


@pytest.fixture
def orch(tmp_path):
    return Orchestrator(data_dir=str(tmp_path), actor="test")


def _configure(orch, backends, tier_models):
    orch.backends = backends
    orch.scheduler.backends = backends
    orch.scheduler.tier_models = tier_models
    return orch


def test_classifies_routed_ungoverned_and_missing(orch):
    _configure(
        orch,
        [FakeRuntime("ollama", ["qwen3:0.6b", "all-minilm", "codellama:7b"])],
        {
            ModelTier.NANO: {"ollama": "qwen3:0.6b"},
            ModelTier.SMALL: {"ollama": "llama3.2:3b"},  # mapped but not pulled
        },
    )
    inv = orch.model_inventory()
    states = {m["model"]: m["state"] for m in inv["backends"][0]["models"]}

    assert states["qwen3:0.6b"] == "routed"
    # Present on the machine, nothing routes to them — the shadow-AI case.
    assert states["all-minilm"] == "ungoverned"
    assert states["codellama:7b"] == "ungoverned"
    # Configured for a tier but absent: a live misconfiguration.
    assert states["llama3.2:3b"] == "missing"
    assert inv["totals"] == {"routed": 1, "ungoverned": 2, "missing": 1}


def test_routed_model_reports_every_tier_it_serves(orch):
    _configure(
        orch,
        [FakeRuntime("ollama", ["qwen3:0.6b"])],
        {
            ModelTier.NANO: {"ollama": "qwen3:0.6b"},
            ModelTier.SMALL: {"ollama": "qwen3:0.6b"},
        },
    )
    row = orch.model_inventory()["backends"][0]["models"][0]
    assert sorted(row["tiers"]) == ["nano", "small"]


def test_unavailable_backend_is_not_probed(orch):
    """A down backend must not be reported as having zero models."""
    down = FakeRuntime("ollama", ["qwen3:0.6b"], available=False)
    _configure(orch, [down], {ModelTier.NANO: {"ollama": "qwen3:0.6b"}})
    b = orch.model_inventory()["backends"][0]
    assert b["available"] is False
    # The tier mapping still shows as missing — nothing can serve nano today.
    assert [m["state"] for m in b["models"]] == ["missing"]


def test_list_models_failure_marks_backend_down_not_empty(orch):
    flaky = FakeRuntime("ollama", ["qwen3:0.6b"], raises=True)
    _configure(orch, [flaky], {ModelTier.NANO: {"ollama": "qwen3:0.6b"}})
    b = orch.model_inventory()["backends"][0]
    assert b["available"] is False
    assert "not reachable" in b["error"]


def test_models_sorted_routed_first_then_ungoverned_then_missing(orch):
    _configure(
        orch,
        [FakeRuntime("ollama", ["zz-ungoverned", "aa-routed"])],
        {
            ModelTier.NANO: {"ollama": "aa-routed"},
            ModelTier.SMALL: {"ollama": "mm-missing"},
        },
    )
    order = [m["state"] for m in orch.model_inventory()["backends"][0]["models"]]
    assert order == ["routed", "ungoverned", "missing"]


def test_totals_aggregate_across_backends(orch):
    _configure(
        orch,
        [
            FakeRuntime("ollama", ["a", "spare"]),
            FakeRuntime("mock", ["m1"]),
        ],
        {
            ModelTier.NANO: {"ollama": "a", "mock": "m1"},
            ModelTier.SMALL: {"mock": "m-absent"},
        },
    )
    assert orch.model_inventory()["totals"] == {"routed": 2, "ungoverned": 1, "missing": 1}
