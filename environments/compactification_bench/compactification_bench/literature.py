"""Literature and Compactification-Theory theorem registry for Compactification Bench v2.

Loads the verified 52-paper direct-compactification bibliography synced from
`papers/direct_compactification/catalog.json` alongside the accumulated repository
mathematical theorem ledger (`CGC-01..03`, `PSS-01`, `RC-01`, `PEF-01`, `LSV-15`,
`NOR-08..10`, `EBC-01`, `SCM-15`, `SMC-12..14`, `IC-01`, `CTC-01`, `CT-02`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_PACKAGED_CATALOG = Path(__file__).parent / "data" / "direct_compactification_catalog.json"
_REPO_CATALOG = Path(__file__).resolve().parents[3] / "papers" / "direct_compactification" / "catalog.json"

THEOREM_LEDGER: dict[str, dict[str, Any]] = {
    "CGC-01": {
        "module": "research/causal_gauge_compactification/THEORY.md",
        "name": "Protected Eckart-Young Compactification & Multichannel Newton Repair",
        "formula": (
            "K = ker DP(h), A = DT(h)Q; min_{dim E=r} ||DT(h)(Pi_K - Pi_E)||_op = sigma_{r+1}; "
            "||T(h+d)-T(h+Pi_E d)|| <= rho*sigma_{r+1} + M*rho^2; s = -Q_0 J^+ e"
        ),
        "operator_hint": (
            "Use protected_svd_truncate instead of raw-weight SVD to preserve "
            "observer kernel K and downstream task spectrum."
        ),
    },
    "CGC-02": {
        "module": "research/cgc02_conditioning_locus/REPORT.md",
        "name": "Precision-Conditioning Separation near Algebraic Exceptional Loci (Lean 4.34.1)",
        "formula": "2^b >= 2M + 4 along A_M -> V(det); ||z||_2^2 = Omega(1/det^2); Cayley Det(T) = c1^2 - 4*c0*c2",
        "operator_hint": (
            "Precision goes to conditioning, not information. Allocate higher precision "
            "or 2-stage lattice codes to ill-conditioned layers near V(det)."
        ),
    },
    "PSS-01": {
        "module": "research/weight_surgery_pss01/README.md",
        "name": "Minimum-Change Protected Subspace Weight Surgery",
        "formula": (
            "Delta* = -alpha * Q Q^T W R = B A minimizes ||Delta||_F "
            "s.t. S^T Delta = 0, Delta H = 0, Q^T Delta R = -alpha Q^T W R; floor ||Q^T W H||_F"
        ),
        "operator_hint": (
            "Use protected_subspace_surgery to strip failure/redundant writes "
            "while holding protected output S and input H invariant."
        ),
    },
    "RC-01": {
        "module": "research/recurrent_circuits_v1/THEORY.md",
        "name": "Resource-Bounded Compactification of Recurrent Circuits",
        "formula": (
            "B_MDL(m) = B_weights + B_indices + B_codebooks + B_adapters + B_code^{zstd}; "
            "Pr(fit) <= min(1, K * 2^{D-N} sum_{j<=e} C(N,j))"
        ),
        "operator_hint": (
            "Bill every weight, sparse index, codebook, adapter, and zstd-19 symbolic byte; "
            "optimize both density and dual-regime serving planes."
        ),
    },
    "LSV-15": {
        "module": "research/levin_sieve_v1/pretrained_trm/GAUGE_QUOTIENT.md",
        "name": "Exact LayerNorm Gauge Quotient & Transverse Winner Certificate",
        "formula": (
            "N(y + a*1) = N(y); d_j = |gamma_j| * r/(s0-r) * (1 + |u_j|/s0); "
            "l_a - l_k > sum_j |W_{aj}-W_{kj}| d_j"
        ),
        "operator_hint": (
            "Check LayerNorm transverse margins before Chebyshev SiLU folding, "
            "MILP FFN simplification, or aggressive lattice quantization."
        ),
    },
    "PEF-01": {
        "module": "research/precision_entropy_frontier/README.md",
        "name": "Precision-Entropy-Depth Exact Suffix Fibre Theorem",
        "formula": (
            "t(k,L,B) = min(L, ceil(B/k)); P(success) = 2^{t-L}; "
            "B_min = k*(L-1) + 1 for contraction dimension D = 1/k"
        ),
        "operator_hint": (
            "Set recurrent state precision B >= k*(K_extrap - 1) + 1 "
            "to prevent catastrophic extrapolation collapse on Track C."
        ),
    },
    "NOR-10": {
        "module": "research/nor01_numerical_orbit_sketch/NOR10.md",
        "name": "Multi-Basin Terminal Code Lower Bound & Nonnormal Amplification",
        "formula": (
            "m separated basins require >= ceil(log2 m) terminal bits; "
            "tail <= ||C||_F^2 * lambda^{2H} / (1 - lambda^2) for ||A||_op = lambda < 1"
        ),
        "operator_hint": (
            "Preserve at least ceil(log2 m) basin-label bits and inspect "
            "operator norm ||A||_op rather than spectral radius alone."
        ),
    },
    "EBC-01": {
        "module": "research/expert_bank_compactification/README.md",
        "name": "Resource-Relative Expert-Bank Complete-Route Hypergraph Support",
        "formula": "max_{|S|<=K} sum_i w_i * 1[A_i subset S]; congruence controller bits >= ceil(log2 N_K)",
        "operator_hint": (
            "Use compact_expert_bank with complete-route hypergraph optimization "
            "rather than marginal frequency pruning to clear Constellation packing."
        ),
    },
    "IC-01": {
        "module": "note/intervention-preserving-compactification.md",
        "name": "Near-Fiber Obstruction & Multi-Step Rollout Drift Bound",
        "formula": (
            "2*eps >= ||pi(F_a(h))-pi(F_a(h'))|| - L*||pi(h)-pi(h')||; "
            "output_error(T) <= eta + D*eps*sum_{j=0}^{T-1} L^j"
        ),
        "operator_hint": (
            "Endpoint matching alone fails over K_extrap loops; minimize commutation "
            "error eps via recurrent_quotient_reduce or activation_patch."
        ),
    },
    "CGC-04": {
        "module": "research/causal_gauge_compactification/THEORY.md",
        "name": "Minimal Real-Linear Affine Recurrent Observable Quotient",
        "formula": "V_{n+1} = V_n + sum_a V_n A_a -> V_*; B A_a = D_a B, C = R B, z' = D_a z + B b_a",
        "operator_hint": (
            "Use recurrent_quotient_reduce to project out unobservable recurrent "
            "coordinates exactly without raising commutation error."
        ),
    },
    "SCM-15": {
        "module": "research/dimensional_atlas/SCM15_THEORY.md",
        "name": "Causal Dimensional Atlas & Visit-Conditioned Parameter Fiber",
        "formula": "sigma_j(J_v(0)) > H*r => rank >= j on disk; II_v(a,b) = (I-P_v)H_v[a,b]",
        "operator_hint": (
            "Use activation_patch to localize sensitive early visits/blocks "
            "and allocate 2-stage lattice refinement surgically."
        ),
    },
    "CTC-01": {
        "module": "research/ctc01_equilibrium/THEORY.md",
        "name": "Equilibrium Computation & Abel Resolvent Fixed-Point Residual",
        "formula": "R_z = z*(I - (1-z)*P)^{-1}; r_stat = ||p - P p||_1; ||p_z - P p_z||_1 <= 2z",
        "operator_hint": (
            "Verify stationary residuals alongside restart error when compactifying "
            "fixed-point / looped equilibrium layers."
        ),
    },
}


def load_paper_catalog() -> list[dict[str, Any]]:
    """Load the verified 52-entry direct-compactification paper catalog."""
    path = _PACKAGED_CATALOG if _PACKAGED_CATALOG.exists() else _REPO_CATALOG
    return json.loads(path.read_text(encoding="utf-8"))


def query_literature(
    *,
    topic: str | None = None,
    track: str | None = None,
    bridge: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Query the verified paper catalog and Compactification-Theory theorem ledger."""
    catalog = load_paper_catalog()
    q = (topic or "").strip().lower()
    tr = (track or "").strip()
    br = (bridge or "").strip().upper()

    matched_papers: list[dict[str, Any]] = []
    for entry in catalog:
        if tr and tr not in entry.get("env_tracks", []):
            continue
        if br and br not in [b.upper() for b in entry.get("repo_bridges", [])]:
            continue
        if q:
            hay = " ".join(
                [
                    entry["id"],
                    entry["title"],
                    entry["authors"],
                    entry["theme"],
                    entry["connection"],
                    " ".join(entry.get("repo_bridges", [])),
                ]
            ).lower()
            if not all(tok in hay for tok in q.split()):
                continue
        matched_papers.append(entry)

    matched_theorems: list[dict[str, Any]] = []
    for tid, tinfo in THEOREM_LEDGER.items():
        if br and br != tid.upper():
            continue
        if q:
            hay = f"{tid} {tinfo['name']} {tinfo['formula']} {tinfo['operator_hint']}".lower()
            if not any(tok in hay for tok in q.split()):
                continue
        matched_theorems.append({"theorem_id": tid, **tinfo})

    return {
        "total_catalog_papers": len(catalog),
        "matched_paper_count": len(matched_papers),
        "papers": [
            {
                "id": p["id"],
                "year": p["year"],
                "authors": p["authors"],
                "title": p["title"],
                "url": p["url"],
                "theme": p["theme"],
                "connection": p["connection"],
                "repo_bridges": p["repo_bridges"],
            }
            for p in matched_papers[: max(1, int(limit))]
        ],
        "theorems": matched_theorems[: max(1, int(limit))],
    }


def verify_catalog_sync() -> bool:
    """Verify packaged catalog is byte-identical to papers/direct_compactification/catalog.json."""
    if not _REPO_CATALOG.exists():
        return _PACKAGED_CATALOG.exists()
    return _PACKAGED_CATALOG.read_bytes() == _REPO_CATALOG.read_bytes()
