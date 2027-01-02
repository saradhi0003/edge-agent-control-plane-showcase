# Edge Agent Control Plane

A governance layer for AI agents on edge devices: it picks a model tier from live device pressure, allows only signed and promoted adapters, and keeps a hash-chained record of what ran.

[![CI](https://github.com/saradhi0003/edge-agent-control-plane-showcase/actions/workflows/ci.yml/badge.svg)](https://github.com/saradhi0003/edge-agent-control-plane-showcase/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Live demo](https://img.shields.io/badge/live%20demo-placeholder-lightgrey.svg)](#quickstart)

**Live demo:** placeholder. This repository has no published hosted URL. Run the local demo in [Quickstart](#quickstart). The operator console screenshot below is from that demo.

![Operator console in demo mode](docs/screenshot.png)

## Walkthrough

[![Walkthrough poster](docs/demo/walkthrough-poster.png)](https://github.com/saradhi0003/edge-agent-control-plane-showcase/blob/main/docs/demo/walkthrough.mp4)

This walkthrough was recorded from the showcase app running locally with synthetic data. It shows the demonstration instance's device status, the models installed, request routing to a model tier, and the audit log and evidence.

This is a public-safe showcase. Demo mode uses a synthetic device and labelled placeholder model output. It needs no keys, accounts, or GPU. Strategy and go-to-market material from the private project is not included.

## The idea / problem

Agents are moving onto hardware nobody centrally controls: branch gateways, factory boxes, laptops in the field. Those devices have limited memory, battery, and cooling, and the models or adapters on them can change. Operators need one layer that fits the work to the device, gates which weights may serve, and leaves an audit trail a reviewer can check.

## Architecture

```mermaid
flowchart LR
  clients["Clients: MCP, HTTP, CLI"] --> orch["Orchestrator"]
  orch --> sched["Resource-aware scheduler"]
  sched --> mon["Resource monitor"]
  mon --> host["Host telemetry via psutil"]
  mon --> demoDev["Synthetic device in demo mode"]
  orch --> reg["Signed adapter registry"]
  orch --> backends["Model backends"]
  backends --> demoBe["Demo backend"]
  backends --> ollama["Ollama"]
  backends --> mock["Mock backend"]
  orch --> audit["Hash-chained audit log"]
  audit --> evidence["Evidence report"]
  http["FastAPI"] --> console["Operator console"]
  http --> orch
```

1. A request arrives over the REST API, the MCP tool server, or the CLI. The operator console is a FastAPI page over the same orchestrator.
2. The scheduler reads CPU, memory, battery, and temperature, then picks a model tier. Under pressure it steps down, or it requests the cloud tier when memory and temperature are both critical and cloud fallback is allowed. Every decision includes a plain-language reason.
3. If an adapter is requested, it is attached only when that adapter id has a promoted version. Otherwise the request still runs, without the adapter, and the denial is audited.
4. The backend serves the request. Demo mode uses a synthetic device and a demo backend that returns labelled placeholder text. Without demo mode, the runtime tries Ollama, then the mock backend.
5. The decision and outcome are appended to a hash-chained audit log. `verify-audit` recomputes the chain. The evidence report compiles that log for a reviewer and states what it can and cannot substantiate.

Adapter lifecycle: `register → shadow-eval → promote → rollback`. Promotion fails closed if the signature does not verify or the recorded eval score is below its threshold.

In this build, backends record the adapter id. They do not apply adapter weights at inference time.

## Features

- Resource-aware model tiers (`nano`, `small`, `medium`, `large`, `cloud`) with plain-language reasons
- Signed adapter lifecycle: register, shadow-eval, promote, roll back
- Hash-chained audit log that can be verified
- Evidence report as JSON or Markdown, including a demo-mode banner when the synthetic device is in use
- Model inventory that marks models as routed, ungoverned, or missing
- Operator console, REST API, MCP tools, and CLI
- Demo mode with a synthetic 8 GB gateway, no keys required
- Optional local Ollama backend when demo mode is off

## Quickstart

Demo mode, no keys. These commands were run against this tree.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Simulated edge device + labelled placeholder model backend
export EDGE_RUNTIME_DEMO=1
python -m edge_runtime.cli status
python -m edge_runtime.cli chat "Summarize what this control plane does." --tier small

# Operator console
python -m edge_runtime.cli serve --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

In demo mode the synthetic gateway sits above the memory downgrade threshold, so a `small` request is typically served at `nano` with that reason in the JSON.

Adapter lifecycle demo:

```bash
echo -n "sample-adapter-weights" > /tmp/adapter.bin
python -m edge_runtime.cli adapters register support-triage llama3.2-3b v1 --file /tmp/adapter.bin
python -m edge_runtime.cli adapters shadow-eval support-triage v1 0.86 --threshold 0.7
python -m edge_runtime.cli adapters promote support-triage v1
python -m edge_runtime.cli adapters list
python -m edge_runtime.cli verify-audit
```

Evidence report from the same demo data directory:

```bash
python -m edge_runtime.cli evidence
```

With a local Ollama install, unset `EDGE_RUNTIME_DEMO`. The same commands then route to Ollama when it is reachable, and to the mock backend otherwise.

`docker-compose.yml` starts this API next to an Ollama container. That path is optional and is not required for the demo above.

## Tech stack

Python 3.10+, FastAPI, Uvicorn, Typer, Pydantic, the MCP Python SDK, psutil, HTTPX, Ed25519 signing via `cryptography`, pytest. Optional: Ollama, Docker.

`opentelemetry-api` and `opentelemetry-sdk` are declared dependencies. This showcase does not emit traces.

## Testing

```bash
pytest -q
```

GitHub Actions runs that command on Python 3.10, 3.11, and 3.12 for pushes to `main` and for pull requests, then byte-compiles `edge_runtime`. There is no separate lint configuration in this repository.

## Security & privacy

This showcase uses sample and synthetic data only. Demo mode reports a simulated device, returns labelled placeholder completions, and marks evidence exports as demonstration-only. Do not load real customer data, production adapter weights, or secrets.

The HTTP API has no authentication. Bind it to localhost for local use. Adapter signing uses a locally generated Ed25519 key stored under the data directory. That is a stand-in for organisational key management.

See [SECURITY.md](SECURITY.md).

## Roadmap

Live in this repository: scheduling, adapter gating, audit trail, evidence export, operator console, MCP tools, CLI, demo mode, and the test suite.

Next, as listed on the one-pager: more model backends, hardware-backed signing, and access control before use beyond a local machine.

## One-pager

- Markdown: [docs/ONE-PAGER.md](docs/ONE-PAGER.md)
- Printable page: [docs/one-pager.html](docs/one-pager.html)
- Image: [docs/one-pager.png](docs/one-pager.png)

![Edge Agent Control Plane one-page overview](docs/one-pager.png)

## License

MIT. See [LICENSE](LICENSE).
