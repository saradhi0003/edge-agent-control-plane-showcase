# Edge Agent Control Plane · public showcase

![Edge Agent Control Plane one-page overview](docs/one-pager.png)

A governance and orchestration layer for AI agents that run on edge devices. It decides **which model may run** on a device given its live resources, makes sure **only approved, signed adapters** are used, and keeps a **tamper-evident record** of what ran.

This repository is a **public-safe showcase** of the prototype. It runs fully offline with a built-in mock model backend and a simulated edge device, so it needs no keys, no accounts and no GPU. The strategy and go-to-market material from the private project is not included.

## The problem

Agents are moving onto hardware nobody centrally controls: branch gateways, factory boxes, laptops in the field. Those devices have limited memory, battery and cooling, and the models or adapters on them can change. Operators need one neutral layer that fits the work to the device, gates which weights may serve, and leaves an audit trail a reviewer can check.

## How it works

```mermaid
flowchart LR
  clients["Agent clients: MCP, HTTP, CLI"] --> orch["Orchestrator"]
  orch --> sched["Resource-aware scheduler"]
  sched --> mon["Device resource monitor"]
  orch --> reg["Signed adapter registry"]
  orch --> backends["Model backends: mock or Ollama"]
  orch --> audit["Hash-chained audit log"]
```

1. A request arrives over the REST API, the MCP tool server, or the CLI.
2. The scheduler reads CPU, memory, battery and temperature, and picks a model tier. Under pressure it steps down to a smaller tier, or hands off when the device cannot cope. Every decision comes with a plain-language reason.
3. If an adapter is requested, only a version that is signed, evaluated and promoted is used.
4. The backend serves the request. Without Ollama, the mock backend answers with clearly labelled placeholder text.
5. The decision and outcome are appended to a hash-chained audit log, so later edits can be detected.

Adapter lifecycle: `register → shadow-eval → promote → rollback`.

## Quick start (demo mode, no keys)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Simulated edge device + mock model backend
export EDGE_RUNTIME_DEMO=1
python -m edge_runtime.cli status
python -m edge_runtime.cli chat "Summarize what this control plane does." --tier small

# Operator console
python -m edge_runtime.cli serve --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

Adapter lifecycle demo:

```bash
echo -n "sample-adapter-weights" > /tmp/adapter.bin
python -m edge_runtime.cli adapters register support-triage llama3.2-3b v1 --file /tmp/adapter.bin
python -m edge_runtime.cli adapters shadow-eval support-triage v1 0.86 --threshold 0.7
python -m edge_runtime.cli adapters promote support-triage v1
python -m edge_runtime.cli adapters list
python -m edge_runtime.cli verify-audit
```

With a local Ollama install, unset `EDGE_RUNTIME_DEMO` and the same commands route to the real local model when it is available.

## Screenshot

![Operator console in demo mode](docs/screenshot.png)

## Tests

```bash
pytest -q
```

## What's in this showcase

| Included | Left out on purpose |
|---|---|
| Runtime code: scheduler, resource monitor, adapter registry, audit log, orchestrator | Strategy brief and discovery kit (business and go-to-market material) |
| REST API, MCP tool server, CLI, operator console | Internal development notes |
| Mock backend and simulated-device demo mode | Any keys, hosts or deployment settings |
| Test suite | |

## Tech stack

Python, FastAPI, Typer, the MCP Python SDK, psutil, Ed25519 signing via `cryptography`, OpenTelemetry hooks, pytest. Optional: Ollama, Docker.

## License

MIT. See [LICENSE](LICENSE).
