"""Edge-native orchestration runtime for autonomous AI agents.

A lightweight control plane that wraps existing local inference engines
(Ollama, llama.cpp, etc.), adds resource-aware scheduling, LoRA adapter
lifecycle management with signing and shadow-eval promotion gates, an
MCP-compatible tool surface, and a tamper-evident audit log for
compliance (EU AI Act / ISO 42001 style lineage).
"""

__version__ = "0.1.0"
