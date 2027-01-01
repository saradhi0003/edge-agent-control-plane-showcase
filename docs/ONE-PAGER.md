# Edge Agent Control Plane

A governance layer for AI agents on edge devices · public showcase

## What it is

Edge Agent Control Plane decides which model may run on a device, makes sure only approved and signed adapters are used, and keeps a tamper-evident record of what ran. It orchestrates existing model runtimes rather than replacing them.

## The idea

Agents are moving onto hardware nobody centrally controls. Those devices have limited memory, battery, and cooling, and the models or adapters on them can change. Operators need one layer that fits the work to the device, gates which weights may serve, and leaves an audit trail a reviewer can check.

## How it works

1. **Request.** An agent calls in over MCP, HTTP, or the CLI.
2. **Schedule.** Live CPU, memory, battery, and heat decide the model tier.
3. **Gate.** Only signed, evaluated, and promoted adapters are used.
4. **Record.** Each decision and outcome joins a hash-chained audit log.

## Key features

- Resource-aware model tiers with plain-language reasons
- Signed adapter lifecycle: register, evaluate, promote, roll back
- Tamper-evident audit log that can be verified
- Operator console, REST API, MCP tools, and CLI

## Tech stack

- Python, FastAPI, MCP, and a command-line interface
- Pluggable backends: a mock backend for demos, Ollama for local models
- Ed25519 signatures for adapter artifacts
- This repo: demo mode with a simulated device, no keys needed

Demo mode uses a synthetic device and labelled placeholder model output. Sample and synthetic data only.

## Demo

Live demo: placeholder. No hosted URL is published for this repository. Run the local demo in the [README Quickstart](../README.md#quickstart).

Printable one-pager: [one-pager.html](one-pager.html) · [one-pager.png](one-pager.png)

## What's live vs next

**Live.** Prototype control plane: scheduling, adapter gating, audit trail, console, and a full test suite.

**Next.** More model backends, hardware-backed signing, and access control before use beyond a local machine.
