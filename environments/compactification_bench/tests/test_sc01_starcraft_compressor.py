"""Tests for COMPACT-SC-01 ("The Pluto Challenge") StarCraft Compressor in Compactification Bench."""

from __future__ import annotations

from compactification_bench.sc01_models import (
    PARAMETER_DIVISIONS,
    PLUTO_REFERENCE_SPEC,
    PREFERRED_10M_BLUEPRINT,
    TOURNAMENT_ARMS,
    build_sc01_model,
    classify_division,
    count_parameters,
)
from compactification_bench.sc01_openbw_harness import (
    ALL_NINE_MATCHUPS,
    FROZEN_BOT_POOL,
    HELDOUT_MAPS,
    TRAIN_MAPS,
    OpenBWHeadlessRTS,
    detect_openbw_environment,
    generate_openbw_bwapi_bridge_cpp,
    generate_openbw_headless_build_script,
)
from compactification_bench.sc01_pluto_challenge import (
    build_sc01_receipt,
    compute_compactification_rate,
    evaluate_pluto_certification_gate,
    evaluate_sc01_policy,
    train_sc01_policy_cpu,
    validate_sc01_receipt,
    wilson_ci95,
)


def test_sc01_spec_and_divisions() -> None:
    assert PLUTO_REFERENCE_SPEC["parameters"] == 315_000_000
    assert PLUTO_REFERENCE_SPEC["decision_hz"] == 4.0
    assert PLUTO_REFERENCE_SPEC["action_latency_frames"] == 4
    assert len(PARAMETER_DIVISIONS) == 8
    assert len(TOURNAMENT_ARMS) == 10
    assert sum(PREFERRED_10M_BLUEPRINT["components"].values()) == 10_000_000

    assert classify_division(0) == "Heuristic"
    assert classify_division(85_000) == "Nano"
    assert classify_division(950_000) == "Micro"
    assert classify_division(2_900_000) == "Featherweight"
    assert classify_division(9_800_000) == "Lightweight"
    assert classify_division(31_500_000) == "Middleweight"
    assert classify_division(99_000_000) == "Heavyweight"
    assert classify_division(315_000_000) == "Reference"


def test_openbw_bridge_and_headless_rts_fog_of_war() -> None:
    env_info = detect_openbw_environment()
    assert "openbw_commit" in env_info
    assert "bwapi_commit" in env_info

    build_sh = generate_openbw_headless_build_script()
    assert "DOPENBW_ENABLE_UI=OFF" in build_sh
    cpp_bridge = generate_openbw_bwapi_bridge_cpp()
    assert "frame % 6 != 0" in cpp_bridge
    assert "setGUI(false)" in cpp_bridge

    # Verify deterministic replay and strict fog-of-war masking on initial frame
    env_a = OpenBWHeadlessRTS("T", "Z", TRAIN_MAPS[0], max_steps=20, seed=42)
    env_b = OpenBWHeadlessRTS("T", "Z", TRAIN_MAPS[0], max_steps=20, seed=42)
    obs_a0, obs_a1 = env_a.reset()
    env_b.reset()
    # Enemy main (zone 6) is NOT visible at t=0 under strict fog-of-war
    assert obs_a0["entities"][8 + 6, 7] == 0.0
    assert obs_a0["entities"][8 + 6, 6] == 0.0

    for step in range(20):
        act0 = FROZEN_BOT_POOL[0].act(obs_a0, step)
        act1 = FROZEN_BOT_POOL[1].act(obs_a1, step)
        (obs_a0, obs_a1), _, done_a, _ = env_a.step(act0, act1)
        _, _, done_b, _ = env_b.step(act0, act1)
        assert done_a == done_b
        if done_a:
            break
    assert env_a.replay_digest() == env_b.replay_digest()
    assert len(HELDOUT_MAPS) >= 2


def test_all_runnable_arms_and_nano_budgets() -> None:
    for arm in ("A", "B", "C", "D", "F", "G"):
        model = build_sc01_model(arm, scale="nano")
        n_params = count_parameters(model)
        if arm == "F":
            assert n_params == 0
            assert model.code_zstd19_bytes() > 0
        else:
            assert 0 < n_params <= 100_000, f"Arm {arm} nano exceeded 100K: {n_params}"
            if arm == "G":
                assert model.code_zstd19_bytes() > 0
            else:
                assert model.code_zstd19_bytes() == 0


def test_cpu_train_eval_and_sealed_receipt_schema() -> None:
    policy = build_sc01_model("D", scale="nano")
    train_stats = train_sc01_policy_cpu(policy, num_episodes=4, max_steps=30, seed=123, cpu_threads=1)
    assert train_stats["episodes_completed"] == 4
    assert train_stats["peak_rss_mb"] < 2048.0

    eval_stats = evaluate_sc01_policy(policy, games_per_matchup=1, direct_ref_games=9, max_steps=30, seed=123)
    assert set(eval_stats["matchup_coverage"]) == set(ALL_NINE_MATCHUPS)
    receipt = build_sc01_receipt(policy, train_stats, eval_stats, run_id="test-sc01-arm-d", seed=123)
    errors, sha_ok = validate_sc01_receipt(receipt)
    assert errors == [], f"Schema errors: {errors}"
    assert sha_ok is True
    # Dev run without 10K native OpenBW games must never falsely claim CERTIFIED_PARITY
    assert receipt["certification_gate"]["certified_parity"] is False
    assert receipt["certification_gate"]["verdict"] != "CERTIFIED_PARITY"


def test_compactification_rate_kappa_and_certification_gate() -> None:
    events = [
        {"expenditure_t": 1.0, "learned_parameters": 32_000_000, "pool_elo": 1465.0, "model_name": "m32"},
        {"expenditure_t": 2.0, "learned_parameters": 8_000_000, "pool_elo": 1470.0, "model_name": "m8"},
        {"expenditure_t": 3.0, "learned_parameters": 2_000_000, "pool_elo": 1455.0, "model_name": "m2"},
    ]
    res = compute_compactification_rate(events, reference_elo=1500.0, elo_margin=50.0)
    assert res["final_p_star"] == 2_000_000
    # 32M -> 2M is 4 halvings over dt=2.0 => kappa = 2.0 halvings per unit expenditure
    assert abs(res["overall_kappa_halvings_per_unit_t"] - 2.0) < 1e-3

    lo, hi = wilson_ci95(5000, 10000)
    assert lo > 0.48 and hi < 0.52

    gate = evaluate_pluto_certification_gate(
        {
            "matchup_coverage": list(ALL_NINE_MATCHUPS),
            "held_out_maps": [m.name for m in HELDOUT_MAPS],
            "direct_reference_wilson_ci95_low": 0.49,
            "elo_delta_vs_reference": -12.0,
            "fog_of_war_equivalent": True,
            "decision_hz": 4.0,
            "action_latency_frames": 4,
            "games_played": 10_000,
        },
        {"mpq_assets_present": True, "native_openbw_binary_present": True},
    )
    assert gate["certified_parity"] is True
    assert gate["verdict"] == "CERTIFIED_PARITY"
