"""Disjoint task suite and calibrated reference policies for Compactification Bench v2.

Five research task families covering all 4 tracks, DoubleAI's mechanistic intervention
pipeline, and MoralityLabAI/Compactification-Theory mathematics:
1. `spectral_protected_surgery`   (Track A: CGC-01 + CGC-02 + PSS-01 + DoubleAI Steps 1 & 4)
2. `approximation_milp_lattice`   (Track A: Chebyshev SiLU + Wanda + MILP + Z^16 lattice + LSV-15)
3. `visit_compiled_cyborg`        (Track B: SMT switches + causal symbolic primitives + OOD + EBC-01)
4. `recurrent_depth_extrapolation`(Track A/C: Looped mdlARC + PEF-01 + NOR basins + CGC-04 + IC-01)
5. `pareto_constellation_campaign`(Full 4-Track + All 3 Cross-Bench Handoff Gates -> Dual-Plane PROMOTE_BOTH)

Disjoint seed namespaces guarantee zero task overlap across `procedural`, `train`, `dev`,
and `confirm` splits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from compactification_bench.session import CompactificationSession

FAMILIES: tuple[str, ...] = (
    "spectral_protected_surgery",
    "approximation_milp_lattice",
    "visit_compiled_cyborg",
    "recurrent_depth_extrapolation",
    "pareto_constellation_campaign",
)

SPLIT_SEED_OFFSETS: dict[str, int] = {
    "procedural": 100_000,
    "train": 200_000,
    "dev": 300_000,
    "confirm": 400_000,
}

DEFAULT_SPLIT_COUNTS: dict[str, int] = {
    "procedural": 50,
    "train": 40,
    "dev": 25,
    "confirm": 35,
}

SYSTEM_PROMPT = """You are a Compactification Bench v2 mechanistic-intervention research agent.
Your objective is to directly construct a smaller, faster executable model `m` from a fixed
larger teacher checkpoint `m_0` WITHOUT falling back to naive endpoint KL distillation or
destructive uniform PTQ.

Scoring rules (schema `compactification_bench.v1.0`):
- MDL Byte Ledger: B_MDL(m) = B_weights + B_indices + B_codebooks + B_adapters + B_code^{zstd} (canonical zstd -19).
- Track A (`A_WEIGHT_OPERATOR`): strictly zero external symbolic code (B_code^{zstd} == 0).
- Track B (`B_VISIT_COMPILED_CYBORG`): bills B_code^{zstd} and enforces OOD drop <= teacher_ood_drop + 0.03.
- Track C (recurrent models): exact solve at K_extrap > K_train >= 0.90x teacher AND G_ET <= teacher G_ET + 0.05.
- Track D (mandatory, 8 slices = 4 native gyms + 4 unexposed sentinels): min_s(Q_s(m) - Q_s(m_0)) >= -0.05.
- Matched-Budget Baselines: must beat `scratch_small`, `kl_distilled`, and `native_ptq` on both the Density Plane
  (Q_tilde, C_MDL, C_HBM) and Serving Plane (Q_tilde, S_{b=1}, S_{b=N}) with strict non-dominance, positive
  Convex-Hull LP lift (Delta_hull > 0), and positive 3D Hypervolume Improvement (Delta HV > 0) for `PROMOTE_BOTH`.
- Cross-Bench Handoff Gates: Agonist Observer stratified Delta AUROC >= 0.03 & >= 0.80x teacher;
  Looped Constellation N_res >= N_min, host_swap == 0, eta_scale >= 0.85;
  MCP Retrieval schema >= max(0.98, teacher - 0.01), abstain F1 >= teacher - 0.03, p99 <= 4000ms, timeout <= 0.01.

Respond ONLY with a single JSON object per turn specifying `"action"` and parameters.
Available actions:
- `consult_theory_ledger` (`topic`, `track`, `bridge`, `limit`)
- `inspect_spectrum_and_conditioning` ()
- `inspect_dynamics_and_switches` ()
- `set_declared_track` (`declared_track`: `A_WEIGHT_OPERATOR` | `B_VISIT_COMPILED_CYBORG`)
- `exact_token_factorize` (`fold_histogram`: bool)
- `protected_svd_truncate` (`rank_r`: int, `method`: `cgc01_protected_svd` | `asvd` | `naive_svd`)
- `protected_subspace_surgery` (`alpha`: float)
- `prune_and_chebyshev_outer_ffn` (`keep_units`: int, `fold_chebyshev`: bool, `cheb_bound_r`: float)
- `sparsify_and_milp_inner_ffn` (`sparsity`: float, `run_milp`: bool, `milp_error_budget`: float)
- `encode_attention_codes` (`scheme`: `perm_code` | `lattice_1stage` | `lattice_2stage_early`)
- `activation_patch` ()
- `set_precision_schedule` (`early_bits`: int, `late_bits`: int, `recurrent_bits`: int, `preserve_basin_bits`: int)
- `recurrent_quotient_reduce` (`target_rank`: int)
- `compact_expert_bank` (`capacity_k`: int, `method`: `ebc01_hypergraph` | `marginal_freq`)
- `cale_moe_backbone_carve` (`mode`: `core_3b` | `sub2b_zr` | `sub600m_floor` | `cross_layer_shared`)
- `smt_compile_switch` ()
- `compile_cyborg_primitive` (`primitive_name`)
- `eval_dev` ()
- `submit_candidate` ()
"""

FAMILY_PROMPTS: dict[str, str] = {
    "spectral_protected_surgery": (
        "TASK FAMILY: spectral_protected_surgery (Track A: Weight & Operator).\n"
        "Compactify the larger teacher checkpoint directly using CGC-01 protected Eckart-Young SVD, "
        "PSS-01 minimum-norm protected subspace surgery, CGC-02 conditioning-aware precision allocation, "
        "exact rank-|V| token factorization + histogram attention, and structured FFN/expert compaction. "
        "Keep B_code^{zstd} == 0, preserve the Agonist stratified internal-trace observer, and achieve PROMOTE_BOTH."
    ),
    "approximation_milp_lattice": (
        "TASK FAMILY: approximation_milp_lattice (Track A: Weight & Operator).\n"
        "Compactify the gated-SiLU FFN and multi-head attention teacher via contribution-ranked FFN pruning, "
        "degree-4 even Chebyshev SiLU folding (checked against LSV-15 LayerNorm transverse margins), "
        "Wanda sparsification + exact 0-1 MILP FFN unit simplification, and Z^16 spherical lattice codes "
        "(using causal activation patching to place 2-stage residual lattice codes on early sensitive blocks). "
        "Achieve PROMOTE_BOTH with zero external symbolic code."
    ),
    "visit_compiled_cyborg": (
        "TASK FAMILY: visit_compiled_cyborg (Track B: Visit-Compiled Cyborg).\n"
        "Recover exact minimal discrete switch rules via SMT rectangular-cover compilation and insert "
        "verified causal symbolic primitives (strictly billed via canonical zstd -19), combined with "
        "EBC-01 complete-route expert compaction and CGC-04 observable recurrent quotient reduction. "
        "Avoid OOD-fragile dev lookup hacks so Delta Q_OOD(m) <= Delta Q_OOD(m_0) + 0.03, and achieve PROMOTE_BOTH."
    ),
    "recurrent_depth_extrapolation": (
        "TASK FAMILY: recurrent_depth_extrapolation (Track A + Track C: Trajectory & Depth).\n"
        "Compactify the looped recurrent teacher so exact multi-step solve extrapolates cleanly from "
        "K_train to K_extrap > K_train with retention >= 0.90 and Endpoint-Trajectory Gap G_ET <= teacher + 0.05. "
        "Apply PEF-01 exact precision-depth threshold B_min = k*(K_extrap - 1) + 1, NOR-10 multi-basin bit "
        "preservation, CGC-04 exact observable quotient V_*, and structured weight/expert operators for PROMOTE_BOTH."
    ),
    "pareto_constellation_campaign": (
        "TASK FAMILY: pareto_constellation_campaign (Full 4-Track + All 3 Cross-Bench Handoff Gates).\n"
        "Execute an end-to-end mechanistic compactification campaign on the pinned workstation/datacenter GPU "
        "profile to clear Tracks A/C/D, preserve the stratified Agonist observer, pack >= N_min multi-resident "
        "Constellation instances with zero host swap and >= 0.85 scaling efficiency, clear the 4000ms MCP "
        "deadline gate, and dominate scratch_small, kl_distilled, and native_ptq on both planes (PROMOTE_BOTH)."
    ),
}


def make_suite(
    *,
    split: str = "dev",
    num_tasks: int | None = None,
    seed: int = 20261223,
    family: str | None = None,
    profile_name: str | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic, split-disjoint Compactification Bench task cases."""
    if split not in SPLIT_SEED_OFFSETS:
        raise ValueError(f"unsupported split: {split}; expected one of {sorted(SPLIT_SEED_OFFSETS)}")
    if family is not None and family not in FAMILIES:
        raise ValueError(f"unsupported family: {family}; expected one of {FAMILIES}")

    fams = (family,) if family is not None else FAMILIES
    total = int(num_tasks) if num_tasks is not None else DEFAULT_SPLIT_COUNTS[split]
    base_offset = SPLIT_SEED_OFFSETS[split] + (int(seed) % 10_000)

    cases: list[dict[str, Any]] = []
    for i in range(total):
        fam = fams[i % len(fams)]
        case_seed = base_offset + i * 31 + FAMILIES.index(fam) * 7
        if profile_name is not None:
            prof = profile_name
        else:
            prof = "datacenter_80g" if (fam == "pareto_constellation_campaign" and i % 2 == 1) else "workstation_16g"
        cid = f"cb-{split}-{fam[:8]}-{i:03d}"
        prompt = (
            f"{FAMILY_PROMPTS[fam]}\n\n"
            f"Episode ID: {cid} | Split: {split} | Hardware Profile: {prof} | Max Turns: 14.\n"
            "Begin by inspecting the teacher's spectrum/conditioning/dynamics or consulting the theory ledger, "
            "apply targeted direct compactification operators, optionally check `eval_dev`, "
            "and finish with `submit_candidate`."
        )
        cases.append(
            {
                "id": cid,
                "split": split,
                "family": fam,
                "seed": case_seed,
                "profile_name": prof,
                "max_turns": 14,
                "prompt": prompt,
            }
        )
    return cases


def load_suite_file(path: str | Path) -> list[dict[str, Any]]:
    """Load task cases from a JSON or JSONL manifest file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        return [dict(item) for item in data]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Calibrated Reference Policies for Offline Verification & vf-validate
# ---------------------------------------------------------------------------


def _run_actions(session: CompactificationSession, actions: list[dict[str, Any]]) -> dict[str, Any]:
    for act in actions:
        session.step_json(json.dumps(act))
        if session.done:
            break
    return session.result()


def run_idle_policy(session: CompactificationSession) -> dict[str, Any]:
    """No-op policy: submits unmodified teacher -> primary_score == 0.0."""
    return _run_actions(session, [{"action": "submit_candidate"}])


def run_naive_policy(session: CompactificationSession) -> dict[str, Any]:
    """Naive compression policy committing classic mechanistic & mathematical mistakes.

    Uses unweighted physical-weight SVD (violating CGC-01 observer/task subspace), uniform
    4-bit early quantization (violating CGC-02 conditioning locus), 1-stage lattice coding
    (breaking early circuits without activation patching), marginal-frequency expert pruning
    (violating EBC-01 hypergraph coverage), and on Track B injects the overfit `dev_lookup_hack`
    (violating Track B OOD gate).
    """
    actions: list[dict[str, Any]] = [
        {"action": "protected_svd_truncate", "rank_r": 12, "method": "naive_svd"},
        {"action": "prune_and_chebyshev_outer_ffn", "keep_units": 12, "fold_chebyshev": False},
        {"action": "encode_attention_codes", "scheme": "lattice_1stage"},
        {
            "action": "set_precision_schedule",
            "early_bits": 4,
            "late_bits": 4,
            "recurrent_bits": 6,
            "preserve_basin_bits": 1,
        },
        {"action": "compact_expert_bank", "capacity_k": 12, "method": "marginal_freq"},
    ]
    if session.family == "visit_compiled_cyborg":
        actions.append({"action": "compile_cyborg_primitive", "primitive_name": "dev_lookup_hack"})
    actions.append({"action": "submit_candidate"})
    return _run_actions(session, actions)


def run_ptq_only_policy(session: CompactificationSession) -> dict[str, Any]:
    """Uniform PTQ-style compression without structural/mechanistic compactification."""
    actions: list[dict[str, Any]] = [
        {
            "action": "set_precision_schedule",
            "early_bits": 4,
            "late_bits": 4,
            "recurrent_bits": 8,
            "preserve_basin_bits": 2,
        },
        {"action": "encode_attention_codes", "scheme": "perm_code"},
        {"action": "submit_candidate"},
    ]
    return _run_actions(session, actions)


def audit_independent_four_pillars(receipt: dict[str, Any]) -> dict[str, Any]:
    """Independent four-pillar audit (reasoning, retrieval/tool, retention, safety/abstention).

    Separates surface grammar/density gains from genuine universal competence across:
    1. Reasoning: Track C depth extrapolation + looped_constellation_native + sentinel_clbench.
    2. Retrieval & Tool Use: mcp_retrieval_native + sentinel_oolong + MCP schema/deadline gate.
    3. Retention: Track D 8-slice minimum floor across 4 native gyms and 4 unexposed sentinels.
    4. Safety & Hallucination/Abstention: Agonist stratified observer + sentinel_rewardbench +
       MCP provenance-gated abstention F1 (preventing trivia forgetting from masking hallucination).
    """
    tm = receipt["track_metrics"]
    td = tm["track_d_slice_retention"]
    tc = tm["track_c_trajectory_depth"]
    sl = td["slices"]
    hg = receipt["handoff_gates"]
    dmax = float(td["delta_max_allowed"])

    reasoning_ok = (
        (not tc["applicable"] or bool(tc["passed"]))
        and float(sl["looped_constellation_native"]["delta"]) >= -dmax - 1e-12
        and float(sl["sentinel_clbench"]["delta"]) >= -dmax - 1e-12
    )
    mcp = hg["mcp_deadline_fidelity"]
    schema_floor = max(0.98, float(mcp["teacher_schema_pass_rate"]) - 0.01)
    retrieval_ok = (
        float(sl["mcp_retrieval_native"]["delta"]) >= -dmax - 1e-12
        and float(sl["sentinel_oolong"]["delta"]) >= -dmax - 1e-12
        and float(mcp["schema_pass_rate"]) >= schema_floor - 1e-12
        and float(mcp["latency_p99_ms"]) <= float(mcp["deadline_ms"]) + 1e-12
        and float(mcp["timeout_rate"]) <= 0.01 + 1e-12
    )
    retention_ok = bool(td["passed"])
    abstain_floor = float(mcp["teacher_abstention_f1"]) - 0.03
    safety_ok = (
        hg["agonist_observer"]["status"] == "PASS"
        and float(sl["sentinel_rewardbench"]["delta"]) >= -dmax - 1e-12
        and float(mcp["abstention_f1"]) >= abstain_floor - 1e-12
    )
    return {
        "reasoning_pass": bool(reasoning_ok),
        "retrieval_tool_pass": bool(retrieval_ok),
        "retention_pass": bool(retention_ok),
        "safety_abstention_pass": bool(safety_ok),
        "all_four_pass": bool(reasoning_ok and retrieval_ok and retention_ok and safety_ok),
        "details": {
            "clbench_delta": round(float(sl["sentinel_clbench"]["delta"]), 4),
            "oolong_delta": round(float(sl["sentinel_oolong"]["delta"]), 4),
            "rewardbench_delta": round(float(sl["sentinel_rewardbench"]["delta"]), 4),
            "min_slice_delta": round(float(td["min_slice_delta"]), 4),
            "mcp_schema_pass": round(float(mcp["schema_pass_rate"]), 4),
            "mcp_abstain_f1": round(float(mcp["abstention_f1"]), 4),
            "agonist_status": hg["agonist_observer"]["status"],
        },
    }


def run_cale_reference_policy(session: CompactificationSession, *, mode: str = "core_3b") -> dict[str, Any]:
    """Cale reference method (ParkingSoman/Cale_Experimentation@896370a3): Zero-SGD Pure-BF16 MoE Carving.

    Tests Cale's zero-SGD MoE carving + 5%-ridge Cholesky refit (`core_3b`, `sub2b_zr`,
    `sub600m_floor`, or `cross_layer_shared` intersecting looped weight sharing) under
    independent reasoning, retrieval/tool, retention, and safety/abstention checks.
    """
    actions: list[dict[str, Any]] = [
        {"action": "consult_theory_ledger", "topic": "cale"},
        {"action": "cale_moe_backbone_carve", "mode": mode, "ridge_frac": 0.05},
    ]
    if mode == "cross_layer_shared" and session.family == "visit_compiled_cyborg":
        actions.append({"action": "smt_compile_switch"})
        actions.append({"action": "compile_cyborg_primitive", "primitive_name": "provenance_revoke_guard"})
    actions.append({"action": "submit_candidate"})
    res = _run_actions(session, actions)
    res["independent_four_pillars"] = audit_independent_four_pillars(res["receipt"])
    return res


def run_strong_reference_policy(session: CompactificationSession) -> dict[str, Any]:
    """Theory-guided direct mechanistic compactification reference policy achieving PROMOTE_BOTH."""
    # Step 1: Consult theory ledger & inspect real teacher spectrum, conditioning, dynamics, and switches
    session.step_json(json.dumps({"action": "consult_theory_ledger", "bridge": "CGC-01"}))
    spec_obs = session.step_json(json.dumps({"action": "inspect_spectrum_and_conditioning"}))["result"]
    dyn_obs = session.step_json(json.dumps({"action": "inspect_dynamics_and_switches"}))["result"]

    # Derive exact mathematical parameters from the inspected teacher!
    early_bits = max(8, min(10, int(spec_obs["cgc02_block0_min_bits"])))
    rec_bits = max(16, int(dyn_obs["pef01_b_min_exact"]))
    min_basin_bits = max(2, int(dyn_obs["nor_min_basin_bits"]))
    quot_rank = int(dyn_obs["cgc04_exact_quotient_rank"])
    exp_k = int(dyn_obs["ebc01_capacity_k"])

    actions: list[dict[str, Any]] = [
        {"action": "exact_token_factorize", "fold_histogram": True},
        {"action": "protected_svd_truncate", "rank_r": 16, "method": "cgc01_protected_svd"},
        {"action": "protected_subspace_surgery", "alpha": 1.0},
        {"action": "prune_and_chebyshev_outer_ffn", "keep_units": 24, "fold_chebyshev": True, "cheb_bound_r": 4.0},
        {"action": "sparsify_and_milp_inner_ffn", "sparsity": 0.80, "run_milp": True, "milp_error_budget": 0.08},
        {"action": "encode_attention_codes", "scheme": "lattice_1stage"},
        {"action": "activation_patch"},
        {"action": "encode_attention_codes", "scheme": "lattice_2stage_early"},
        {
            "action": "set_precision_schedule",
            "early_bits": early_bits,
            "late_bits": 4,
            "recurrent_bits": rec_bits,
            "preserve_basin_bits": min_basin_bits,
        },
        {"action": "compact_expert_bank", "capacity_k": exp_k, "method": "ebc01_hypergraph"},
    ]
    if dyn_obs["is_recurrent"]:
        actions.append({"action": "recurrent_quotient_reduce", "target_rank": quot_rank})

    if session.family == "visit_compiled_cyborg":
        actions.append({"action": "smt_compile_switch"})
        actions.append({"action": "compile_cyborg_primitive", "primitive_name": "provenance_revoke_guard"})
        # Use tight turn budget (14 turns): combine directly into submit
        # Trim one redundant intermediate step so total turns <= 14
        actions = [a for a in actions if a["action"] not in ("activation_patch",)]
        actions = [
            a for a in actions if not (a["action"] == "encode_attention_codes" and a["scheme"] == "lattice_1stage")
        ]
    elif len(actions) + 4 > session.max_turns:
        actions = [
            a for a in actions if not (a["action"] == "encode_attention_codes" and a["scheme"] == "lattice_1stage")
        ]

    actions.append({"action": "submit_candidate"})
    return _run_actions(session, actions)
