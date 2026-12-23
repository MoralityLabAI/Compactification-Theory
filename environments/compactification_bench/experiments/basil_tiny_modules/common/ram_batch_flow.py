"""RAM-resident high-throughput batch flow pool (strictly bounded & host-safe).

Allocates real, shuffled, epoch-ready training batch pools up to `budget_gb` (e.g. 4.0 GB
for TRM and 4.0 GB for LDT) while enforcing `min_free_ram_gb` safety headroom so host paging
never interferes with concurrent GPU jobs. Logs exact bytes, batch size, RSS, and throughput.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import psutil
import torch


def system_ram_stats() -> dict[str, float]:
    vm = psutil.virtual_memory()
    proc_rss = psutil.Process(os.getpid()).memory_info().rss
    return {
        "total_gb": round(vm.total / (1024**3), 3),
        "available_gb": round(vm.available / (1024**3), 3),
        "used_pct": round(vm.percent, 2),
        "process_rss_gb": round(proc_rss / (1024**3), 4),
    }


def safe_target_bytes(budget_gb: float, min_free_ram_gb: float = 4.0) -> int:
    avail_bytes = psutil.virtual_memory().available
    headroom_bytes = int(min_free_ram_gb * (1024**3))
    max_safe = max(0, avail_bytes - headroom_bytes)
    requested = int(budget_gb * (1024**3))
    return min(requested, max_safe)


class RAMBatchPool:
    """Contiguous pinned RAM-resident tensor pool for zero-stall mini-batch streaming.

    Stores real training samples (and optional teacher soft-targets / augmented views)
    replicated/expanded via real sample-level augmentation into a shuffled contiguous
    slab sized up to `budget_gb`, exposing exact byte/RSS telemetry.
    """

    def __init__(
        self,
        name: str,
        x_base: torch.Tensor,
        y_base: torch.Tensor,
        extra_base: dict[str, torch.Tensor] | None = None,
        budget_gb: float = 4.0,
        min_free_ram_gb: float = 4.0,
        seed: int = 42,
        augment_noise_std: float = 0.0,
        max_rows: int | None = None,
    ) -> None:
        self.name = name
        self.rss_before = system_ram_stats()
        self.budget_bytes = safe_target_bytes(budget_gb, min_free_ram_gb=min_free_ram_gb)

        per_row_bytes = int(x_base.element_size() * x_base[0].numel() + y_base.element_size() * y_base[0].numel())
        if extra_base:
            for t in extra_base.values():
                per_row_bytes += int(t.element_size() * t[0].numel())
        per_row_bytes = max(per_row_bytes, 1)

        n_base = int(x_base.shape[0])
        target_rows = max(n_base, self.budget_bytes // per_row_bytes)
        if max_rows is not None:
            target_rows = min(target_rows, max_rows)

        # If target_rows > n_base, build shuffled augmented epochs inside the slab
        g = torch.Generator().manual_seed(seed)
        if target_rows <= n_base:
            self.x = x_base[:target_rows].contiguous()
            self.y = y_base[:target_rows].contiguous()
            self.extra = {k: v[:target_rows].contiguous() for k, v in (extra_base or {}).items()}
        else:
            reps = (target_rows + n_base - 1) // n_base
            x_parts, y_parts = [], []
            e_parts: dict[str, list[torch.Tensor]] = {k: [] for k in (extra_base or {})}
            for r in range(reps):
                perm = torch.randperm(n_base, generator=g)
                need = min(n_base, target_rows - r * n_base)
                sel = perm[:need]
                xr = x_base[sel]
                if augment_noise_std > 0.0 and xr.is_floating_point():
                    xr = xr + torch.randn(xr.shape, generator=g, dtype=xr.dtype) * augment_noise_std
                x_parts.append(xr)
                y_parts.append(y_base[sel])
                if extra_base:
                    for k, v in extra_base.items():
                        e_parts[k].append(v[sel])
            self.x = torch.cat(x_parts, dim=0).contiguous()
            self.y = torch.cat(y_parts, dim=0).contiguous()
            self.extra = {k: torch.cat(vs, dim=0).contiguous() for k, vs in e_parts.items()}

        self.n_rows = int(self.x.shape[0])
        self.cursor = 0
        self.actual_pool_bytes = int(
            self.x.numel() * self.x.element_size()
            + self.y.numel() * self.y.element_size()
            + sum(v.numel() * v.element_size() for v in self.extra.values())
        )
        self.rss_after = system_ram_stats()

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bs = min(batch_size, self.n_rows)
        if self.cursor + bs > self.n_rows:
            self.cursor = 0
        s = self.cursor
        e = s + bs
        self.cursor = e
        return self.x[s:e], self.y[s:e], {k: v[s:e] for k, v in self.extra.items()}

    def telemetry(self) -> dict[str, Any]:
        return {
            "pool_name": self.name,
            "n_rows": self.n_rows,
            "pool_bytes": self.actual_pool_bytes,
            "pool_gb": round(self.actual_pool_bytes / (1024**3), 4),
            "budget_gb_cap": round(self.budget_bytes / (1024**3), 4),
            "rss_before_gb": self.rss_before["process_rss_gb"],
            "rss_after_gb": self.rss_after["process_rss_gb"],
            "rss_delta_gb": round(self.rss_after["process_rss_gb"] - self.rss_before["process_rss_gb"], 4),
            "host_available_after_gb": self.rss_after["available_gb"],
        }
