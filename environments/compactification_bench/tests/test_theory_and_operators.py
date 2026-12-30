"""Unit tests verifying accumulated Compactification-Theory mathematics & DoubleAI Steps 1-11."""

from __future__ import annotations

import numpy as np
import pytest

from compactification_bench.operators import (
    build_teacher_bundle,
    exact_minimal_rectangle_cover,
    fit_chebyshev_silu_deg4,
    lattice_quantize_z16,
    make_initial_candidate,
    milp_ffn_simplify,
    op_exact_token_factorize,
    permutation_code_quantize,
)
from compactification_bench.theory_math import (
    bf16_round,
    cgc01_finite_radius_certificate,
    cgc01_multichannel_newton_repair,
    cgc01_protected_eckart_young,
    cgc02_cayley_hyperdeterminant,
    cgc02_conditioning_bits_floor,
    cgc04_minimal_affine_quotient,
    cgc05_distinguishable_future_bits,
    ctc01_abel_resolvent_audit,
    ebc01_complete_route_support,
    ic01_rollout_and_obstruction,
    lsv15_layernorm_certificate,
    nor_basin_and_nonnormal_audit,
    pef01_precision_depth_frontier,
    pss01_protected_subspace_surgery,
)


def test_cgc01_protected_eckart_young_and_counterexample() -> None:
    # CGC-01 counterexample: protected observer P(h)=h_0, task T(h)=h_2 while W=diag(10, 1)
    dp = np.array([[1.0, 0.0, 0.0]])
    dt = np.array([[0.0, 0.0, 1.0]])
    res = cgc01_protected_eckart_young(dp, dt, rank_r=1)
    assert res["kernel_dim"] == 2
    assert res["safe_task_rank"] == 1
    assert abs(abs(float(res["basis_physical"][2, 0])) - 1.0) < 1e-12
    assert res["omitted_op_norm"] < 1e-12

    cert = cgc01_finite_radius_certificate(
        sigma_r_plus_1=0.05, radius_rho=0.1, hessian_bound_m=2.0, error_budget_eps=0.03
    )
    assert cert["upper_bound"] == pytest.approx(0.025)
    assert cert["certified"] is True


def test_cgc01_newton_repair_quadratic_negative_control() -> None:
    # Analytic negative control from CGC-01 Section 4: P_U(h) = h_0 + h_1^2, M_U = 2,
    # d = (0, 0.2, 0) -> e = 0.04, J = [0.4, 0] on K_0 = span(e_1, e_2) -> s = (0, -0.1, 0), quad bound = 0.01
    q0 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    dp_u = np.array([[1.0, 0.4, 0.0]])
    res = cgc01_multichannel_newton_repair(q0, dp_u, np.array([0.04]), hessian_bound_mu=2.0)
    assert res["full_row_rank"] is True
    assert res["repair_step"][1] == pytest.approx(-0.1)
    assert res["quadratic_residual_bound"] == pytest.approx(0.01)


def test_cgc02_conditioning_bits_and_cayley_hyperdeterminant() -> None:
    # Lean 4.34.1 CGC-02 theorem: 2^b >= 2M + 4
    assert cgc02_conditioning_bits_floor(6) == 4  # 2*6 + 4 = 16 = 2^4
    assert cgc02_conditioning_bits_floor(7) == 5  # 2*7 + 4 = 18 -> 2^5 = 32
    assert cgc05_distinguishable_future_bits(961) == 10

    # W-state 2x2x2 tensor has hyperdeterminant 0 (border rank 2, true rank 3)
    w_tensor = np.zeros((2, 2, 2))
    w_tensor[0, 0, 1] = 1.0
    w_tensor[0, 1, 0] = 1.0
    w_tensor[1, 0, 0] = 1.0
    assert cgc02_cayley_hyperdeterminant(w_tensor)["hyperdeterminant"] == pytest.approx(0.0)

    # GHZ tensor |000> + |111> has hyperdeterminant 1 (rank 2)
    ghz = np.zeros((2, 2, 2))
    ghz[0, 0, 0] = 1.0
    ghz[1, 1, 1] = 1.0
    assert cgc02_cayley_hyperdeterminant(ghz)["hyperdeterminant"] == pytest.approx(1.0)


def test_cgc04_minimal_affine_quotient() -> None:
    bundle = build_teacher_bundle(task_id="q-test", family="recurrent_depth_extrapolation", seed=42)
    quot = cgc04_minimal_affine_quotient([bundle.rec_a], bundle.rec_c)
    assert quot["ambient_dim"] == 12
    assert quot["quotient_rank"] == bundle.rec_quotient_true_rank == 4
    assert quot["closure_error"] < 1e-11


def test_pss01_protected_subspace_surgery_and_bf16() -> None:
    rng = np.random.default_rng(7)
    w = rng.standard_normal((12, 10))
    q_all, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    s_prot = q_all[:, :3]
    d_fail = q_all[:, 3:5] + 0.5 * q_all[:, :2]  # partially overlaps S
    h_in, _ = np.linalg.qr(rng.standard_normal((10, 3)))

    res = pss01_protected_subspace_surgery(w, d_fail, protected_out_s=s_prot, protected_in_h=h_in, alpha=1.0)
    assert res["rank"] == 2
    assert res["protected_out_err"] < 1e-12
    assert res["protected_in_err"] < 1e-12
    # Check BF16 round-trip exactness on powers of 2
    assert np.allclose(bf16_round(np.array([1.0, -2.5, 0.25])), np.array([1.0, -2.5, 0.25]))


def test_lsv15_layernorm_unbounded_shift_and_transverse_certificate() -> None:
    y = np.array([1.8, -0.9, 0.4, -1.3, 0.2, -0.2])
    gamma = np.ones(6)
    beta = np.zeros(6)
    head_w = np.array([[2.0, -1.0, 0.5, -0.5, 0.1, -0.1], [-1.5, 1.8, -0.2, 0.4, -0.1, 0.2]])
    head_b = np.zeros(2)

    c1 = lsv15_layernorm_certificate(y, gamma, beta, head_w, head_b, transverse_radius_r=0.05)
    c2 = lsv15_layernorm_certificate(y + 1000.0, gamma, beta, head_w, head_b, transverse_radius_r=0.05)
    assert c1["certified_winner_preserved"] is True
    assert c1["winner"] == c2["winner"]
    assert abs(c1["clean_margin"] - c2["clean_margin"]) < 1e-9


def test_pef01_nor_ebc01_ic01_ctc01_exact_identities() -> None:
    # PEF-01 exact numbers from research/precision_entropy_frontier/README.md
    p1 = pef01_precision_depth_frontier(contraction_k=2, depth_l=8, precision_bits_b=8)
    assert p1["recovered_suffix_bits_t"] == 4
    assert p1["bayes_exact_recovery_prob"] == pytest.approx(1.0 / 16.0)
    assert p1["b_min_exact_recovery"] == 15
    assert p1["exact_recovery_achieved"] is False
    p2 = pef01_precision_depth_frontier(contraction_k=2, depth_l=8, precision_bits_b=15)
    assert p2["exact_recovery_achieved"] is True

    # NOR / CGC-01 nonnormal example A = [[0.5, 3], [0, 0.5]]
    nor = nor_basin_and_nonnormal_audit(np.array([[0.5, 3.0], [0.0, 0.5]]), np.eye(2), horizon_h=4, num_basins=4)
    assert nor["spectral_radius"] == pytest.approx(0.5)
    assert nor["operator_norm"] > 3.0
    assert nor["nonnormal_amplification_risk"] is True
    assert nor["min_terminal_basin_bits"] == 2

    # EBC-01 complete-route hypergraph beats marginal frequency
    bundle = build_teacher_bundle(task_id="ebc-test", family="pareto_constellation_campaign", seed=19)
    ebc = ebc01_complete_route_support(bundle.expert_routes, bundle.expert_route_weights, bundle.expert_capacity_k)
    assert ebc["hypergraph_coverage_frac"] > ebc["marginal_coverage_frac"] + 0.15

    # IC-01 rollout bound & CTC-01 Abel resolvent ceiling <= 2z
    ic = ic01_rollout_and_obstruction(
        np.array([0.0]),
        np.array([0.1]),
        np.array([0.0]),
        np.array([0.5]),
        lipschitz_l=2.0,
        readout_lipschitz_d=1.0,
        readout_error_eta=0.01,
        commutation_eps=0.1,
        horizon_t=3,
    )
    assert ic["near_fiber_eps_lower_bound"] == pytest.approx(0.15)
    assert ic["rollout_error_upper_bound"] == pytest.approx(0.01 + 0.1 * 7.0)

    p_st = np.array([[0.7, 0.2], [0.3, 0.8]])
    ctc = ctc01_abel_resolvent_audit(p_st, np.array([1.0, 0.0]), restart_z=0.05)
    assert ctc["r_stat_l1"] <= ctc["theoretical_r_stat_ceiling"] + 1e-12


def test_doubleai_steps_chebyshev_exact_rank14_smt_lattice_milp() -> None:
    # Step 2: Chebyshev degree-4 even fit to SiLU on [-4, 4] has max error < 0.05
    fit = fit_chebyshev_silu_deg4(bound_r=4.0)
    assert fit["max_fit_error"] < 0.05

    # Step 4: Exact rank-14 token factorization has ~0 error
    bundle = build_teacher_bundle(task_id="dai-test", family="approximation_milp_lattice", seed=11)
    cand = make_initial_candidate(bundle)
    f_res = op_exact_token_factorize(bundle, cand, fold_histogram=True)
    assert f_res["rank"] == 14
    assert f_res["max_token_repro_error"] < 1e-12

    # Step 8: Exact minimal rectangular cover proves 3 rules exact on 13x6 binary switch table
    smt = exact_minimal_rectangle_cover(bundle.switch_table)
    assert smt["exact_match"] is True
    assert smt["proved_minimal"] is True
    assert smt["min_rules"] == 3

    # Steps 6, 9, 11: Z^16 2-stage residual lattice significantly beats 1-stage error
    m = bundle.inner_attn_mats[0]
    q1, s1 = lattice_quantize_z16(m, stages=1)
    q2, s2 = lattice_quantize_z16(m, stages=2, residual_scale=0.125)
    err1 = float(np.linalg.norm(m - q1)) / float(np.linalg.norm(m))
    err2 = float(np.linalg.norm(m - q2)) / float(np.linalg.norm(m))
    assert err2 < 0.35 * err1
    assert s2["weights_bytes"] > s1["weights_bytes"]
    _qp, sp = permutation_code_quantize(m, num_templates=16)
    assert sp["codebooks_bytes"] > 0 and sp["indices_bytes"] > 0

    # Step 10: MILP FFN simplification stays strictly within error budget and saves parameters
    x_dev = np.mean(bundle.embed_e[:, bundle.dev_tokens], axis=2).T
    milp = milp_ffn_simplify(
        bundle.inner_ffn_gate, bundle.inner_ffn_val, bundle.inner_ffn_down, x_dev, error_budget=0.08
    )
    assert milp["simplified_units"] >= 20
    assert milp["params_saved"] > 0
    assert milp["total_error_used"] <= 0.08 + 1e-9
