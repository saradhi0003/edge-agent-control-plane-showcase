# Contributing

Thanks for looking at Edge Agent Control Plane. This repository is a public-safe showcase of the prototype.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer is required.

## Demo mode

```bash
export EDGE_RUNTIME_DEMO=1
python -m edge_runtime.cli status
python -m edge_runtime.cli serve --host 127.0.0.1 --port 8000
```

Demo mode uses a synthetic device and labelled placeholder completions. Use sample and synthetic data only. Do not add real customer data, production weights, secrets, or personal identifiers.

## Tests

```bash
pytest -q
```

GitHub Actions runs the same command on pull requests. There is no separate lint configuration.

## Pull requests

1. Open an issue first for non-trivial changes, using the bug or feature template.
2. Keep the change focused. Match existing module boundaries: orchestrator, scheduler, adapter registry, audit log, backends, API, MCP, CLI.
3. Add or update tests for behavior you change.
4. Run `pytest -q` before you open the pull request.
5. Describe what changed and how you verified it.

By contributing, you agree that your contribution is licensed under the MIT License.
