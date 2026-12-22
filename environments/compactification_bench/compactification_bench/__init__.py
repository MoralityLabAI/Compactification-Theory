"""Compactification Bench v2 — Prime Intellect Verifiers v2 environment package.

Exports `CompactificationBenchEnv` and `CompactificationBenchTaskset` via `__all__`
when Prime Intellect's `verifiers.v1` runtime is installed (Linux/WSL2/Prime Hub).
Core scoring, Draft 2020-12 schema validation, Compactification-Theory mathematics,
mechanistic operators, CLI, and offline tests remain importable everywhere in pure Python.
"""

from __future__ import annotations

try:
    from compactification_bench.adapter import CompactificationBenchEnv, CompactificationBenchTaskset

    __all__ = ["CompactificationBenchEnv", "CompactificationBenchTaskset"]
except ImportError:  # pragma: no cover - pure-Python mode without verifiers installed
    __all__ = []
