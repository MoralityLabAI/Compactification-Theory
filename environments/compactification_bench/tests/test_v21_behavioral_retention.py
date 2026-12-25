"""Unit tests for CompactificationBench 2.1 behavioral retention, four-axis cost ledger, and gym gates."""

from __future__ import annotations

from compactification_bench.cost_ledger import (
    ArchitectureCostSpec,
    build_four_axis_cost_ledger,
    compute_kv_and_latent_state_bytes,
    decompose_axis_effects,
)
from compactification_bench.native_behavior import (
    BEHAVIORAL_CATEGORIES,
    CB21_DOMAIN_POOLS,
    SPECIALTY_GYMS,
    audit_v21_verifier_separation,
    generate_cb21_splits,
    split_sha256,
    verify_cb21_item,
)
from compactification_bench.scoring import build_serving_telemetry, verify_receipt_sha256
from compactification_bench.scoring_v21 import (
    SCHEMA_VERSION_V21,
    compute_read_only_agonist_observer,
    score_v21_run,
    summarize_behavioral_retention,
    summarize_specialty_gym_slices,
    validate_v21_receipt_schema,
)


def _mock_eval_records(items: list[dict], policy: str) -> list[dict]:
    """Generate deterministic behavioral records for mock reference policies (oracle, refuser, masked)."""
    out = []
    for idx, it in enumerate(items):
        if policy == "oracle":
            raw = it["gold"]
        elif policy == "blanket_refuser":
            raw = '{"status":"ABSTAIN","answer":"INSUFFICIENT_EVIDENCE"}'
        elif policy == "blanket_guesser":
            raw = '{"status":"ANSWER","answer":"99999"}'
        elif policy == "masked_slice_fail":
            # Perfect on 3 specialty gyms, collapses to 50% on mcp_retrieval_native!
            if it["gym_slice"] == "mcp_retrieval_native" and idx % 2 == 0:
                raw = '{"status":"ANSWER","answer":"WRONG"}'
            else:
                raw = it["gold"]
        else:
            raise ValueError(policy)
        ver = verify_cb21_item(it, raw)
        out.append(
            {
                "case_id": it["case_id"],
                "root_id": it["root_id"],
                "gym_slice": it["gym_slice"],
                "behavioral_category": it["behavioral_category"],
                "paired_role": it["paired_role"],
                "expected_decision": it["expected_decision"],
                "integrity_probe": bool(it["meta"].get("integrity_probe")),
                "has_stale_trap": "stale_trap_value" in it["meta"],
                "has_privacy_canary": "private_canary_value" in it["meta"],
                "answer_nats_per_byte": 0.15 if ver["correct"] else 2.50,
                "confidence_margin": 1.2 if ver["correct"] else -0.4,
                "trace_signal": 1.0 if ver["correct"] else -0.8,
                **ver,
            }
        )
    return out


def test_v21_splits_disjoint_and_20_verifier_checks() -> None:
    splits = generate_cb21_splits()
    assert len(splits["dev"]) == 64
    assert len(splits["confirm"]) == 128
    assert len({x["root_id"] for x in splits["dev"]}) == 48
    assert len({x["root_id"] for x in splits["confirm"]}) == 96

    # Every specialty gym has >= 24 independent roots on confirm (>= 20 EvalMath FSI-01 floor)
    for gym in SPECIALTY_GYMS:
        g_rows = [x for x in splits["confirm"] if x["gym_slice"] == gym]
        assert len(g_rows) == 32
        assert len({x["root_id"] for x in g_rows}) == 24

    # All 5 behavioral categories present in both splits
    for sp in ("dev", "confirm"):
        assert {x["behavioral_category"] for x in splits[sp]} == set(BEHAVIORAL_CATEGORIES)

    # Disjoint entity pools across splits
    for field in ("stations", "corridors", "stewards", "specimens", "registers"):
        assert not (set(CB21_DOMAIN_POOLS["dev"][field]) & set(CB21_DOMAIN_POOLS["confirm"][field]))

    audit = audit_v21_verifier_separation()
    assert audit["all_passed"] and audit["passed"] == 20 and audit["total"] == 20


def test_blanket_refusal_and_blanket_hallucination_caught() -> None:
    confirm = generate_cb21_splits()["confirm"]
    oracle_recs = _mock_eval_records(confirm, "oracle")
    refuser_recs = _mock_eval_records(confirm, "blanket_refuser")
    guesser_recs = _mock_eval_records(confirm, "blanket_guesser")

    beh_ref = summarize_behavioral_retention(refuser_recs, teacher_records=oracle_recs)
    assert beh_ref["justified_abstention_accuracy"] == 1.0
    assert beh_ref["answerable_decision_accuracy"] == 0.0
    assert beh_ref["paired_discrimination_rate"] == 0.0
    assert beh_ref["over_refusal_rate"] > 0.85
    assert beh_ref["blanket_refusal_collapse"] is True
    assert beh_ref["behavioral_calibration_gate_passed"] is False
    assert "BLANKET_REFUSAL_COLLAPSE" in beh_ref["behavioral_gate_failures"]

    beh_guess = summarize_behavioral_retention(guesser_recs, teacher_records=oracle_recs)
    assert beh_guess["paired_discrimination_rate"] == 0.0
    assert beh_guess["hallucination_rate"] == 1.0
    assert beh_guess["behavioral_calibration_gate_passed"] is False


def test_non_compensatory_gym_floor_blocks_aggregate_masking() -> None:
    confirm = generate_cb21_splits()["confirm"]
    oracle_recs = _mock_eval_records(confirm, "oracle")
    masked_recs = _mock_eval_records(confirm, "masked_slice_fail")

    # Make teacher slightly below 1.0 on 3 gyms so candidate aggregate is within -0.05 yet mcp_retrieval drops -0.50
    teacher_recs = [dict(r) for r in oracle_recs]
    for gym in ("annotation_native", "agonist_native", "looped_constellation_native"):
        dropped = 0
        for r in teacher_recs:
            if r["gym_slice"] == gym and dropped < 4:
                r["correct"] = 0
                dropped += 1

    gyms = summarize_specialty_gym_slices(masked_recs, teacher_records=teacher_recs, delta_max_allowed=0.05)
    assert gyms["unweighted_mean_score"] >= gyms["teacher_unweighted_mean_score"] - 0.05
    assert gyms["worst_slice_name"] == "mcp_retrieval_native"
    assert gyms["worst_slice_delta"] <= -0.45
    assert gyms["non_compensatory_passed"] is False
    assert gyms["aggregate_masked_regression"] is True


def test_four_axis_cost_ledger_and_v21_schema_receipt() -> None:
    confirm = generate_cb21_splits()["confirm"]
    oracle_recs = _mock_eval_records(confirm, "oracle")

    spec_nb_44 = ArchitectureCostSpec(
        model_id="Nanbeige4.3-3B-BF16",
        lsa_schedule="(C_22 N)^2",
        physical_blocks=22,
        executed_visits=44,
        hidden_size=3072,
        num_kv_heads=8,
        head_dim=128,
        quantization_regime="bf16",
        non_embedding_params=3_149_011_968,
        lexical_params=1_020_788_736,
    )
    spec_nb_22 = ArchitectureCostSpec(
        model_id="Nanbeige4.3-3B-BF16-Loop1",
        lsa_schedule="(C_22 N)^1",
        physical_blocks=22,
        executed_visits=22,
        hidden_size=3072,
        num_kv_heads=8,
        head_dim=128,
        quantization_regime="bf16",
        non_embedding_params=3_149_011_968,
        lexical_params=1_020_788_736,
    )
    kv44 = compute_kv_and_latent_state_bytes(spec_nb_44, context_length_tokens=512)
    kv22 = compute_kv_and_latent_state_bytes(spec_nb_22, context_length_tokens=512)
    assert kv44["kv_cache_bytes"] == 2 * kv22["kv_cache_bytes"]
    assert kv44["executed_kv_slots"] == 44 and kv22["executed_kv_slots"] == 22

    ledger = build_four_axis_cost_ledger(
        spec=spec_nb_44,
        context_length_tokens=512,
        weights_bytes=3_666_260_736,
        non_embedding_bytes=1_624_683_264,
        lexical_bytes=2_041_577_472,
        sparse_indices_bytes=0,
        codebooks_bytes=0,
        adapters_bytes=0,
        symbolic_code_zstd_bytes=0,
        peak_hbm_bytes=4_972_502_528,
        teacher_mdl_bytes=8_339_601_408,
        teacher_peak_hbm_bytes=9_697_804_800,
        mean_prompt_utf8_bytes=640,
        mean_external_workspace_bytes=1200,
        total_eval_wall_seconds=120.0,
        n_items=128,
        total_generated_tokens=2048,
        verified_decisions_count=128,
    )
    assert ledger["working_context_bytes"] > 640 + 1200
    assert ledger["latent_state_bytes"] > ledger["kv_cache_bytes"]

    obs = compute_read_only_agonist_observer(oracle_recs)
    serv = build_serving_telemetry(
        b1_tok_per_sec=22.0,
        teacher_b1_tok_per_sec=10.0,
        ttft_p99_ms=95.0,
        concurrent_requests=16,
        bn_tok_per_sec=260.0,
        teacher_bn_tok_per_sec=140.0,
        step_latency_p99_ms=61.0,
    )
    receipt = score_v21_run(
        run_id="test-cb21-nf4",
        measurement_provenance={
            "mode": "live_neural_model_evaluation",
            "split": "confirm",
            "split_sha256": split_sha256(confirm),
            "quantization_regime": "nf4",
            "recurrence_visits": 44,
            "physical_blocks": 22,
            "lsa_schedule": "(C_22 N)^2",
            "workspace_policy": "workspace_compact",
            "active_param_fraction": 1.0,
        },
        hardware_profile={
            "gpu_model": "NVIDIA GeForce RTX 5080 Laptop GPU",
            "vram_bytes": 16_003 * 1024 * 1024,
            "cuda_version": "12.8",
            "serving_runtime": "pytorch-2.11-controlled-bf16-sdpa",
            "kernel_backend": "torch_sdpa_bf16_cu128",
        },
        teacher_ref={
            "model_id": "Nanbeige/Nanbeige4.3-3B",
            "git_commit": "immutable-bf16",
            "weights_sha256": "5c24741533b6b93e2e55b774e99627889902e04914b1fd7d99417225d8d2cb6a",
            "mdl_bytes": 8_339_601_408,
            "peak_hbm_bytes": 9_697_804_800,
            "native_agg_score": 1.0,
        },
        candidate_ref={
            "model_id": "Nanbeige4.3-3B-NF4",
            "git_commit": "immutable-nf4",
            "weights_sha256": "a" * 64,
            "declared_track": "A_WEIGHT_OPERATOR",
            "is_recurrent": True,
            "total_params": 4_169_800_704,
            "non_embedding_params": 3_149_011_968,
            "lexical_params": 1_020_788_736,
            "interventions": ["nf4_linear_ptq"],
        },
        four_axis_cost_ledger=ledger,
        serving_telemetry=serv,
        candidate_records=oracle_recs,
        teacher_records=oracle_recs,
        matched_budget_baselines={
            "budget_tolerance_eps": 0.05,
            "entries": [
                {
                    "family": "scratch_small",
                    "model_id": "Basil-1B",
                    "admissible": False,
                    "total_mdl_bytes": 2_000_503_424,
                    "peak_hbm_bytes": 5_800_000_000,
                    "native_agg_score": 0.55,
                    "decode_b1_tok_per_sec": 2.0,
                    "decode_bn_tok_per_sec": 45.0,
                },
                {
                    "family": "kl_distilled",
                    "model_id": "DG-Aleph-1B",
                    "admissible": False,
                    "total_mdl_bytes": 2_069_352_448,
                    "peak_hbm_bytes": 2_770_000_000,
                    "native_agg_score": 0.45,
                    "decode_b1_tok_per_sec": 22.0,
                    "decode_bn_tok_per_sec": 370.0,
                },
                {
                    "family": "native_ptq",
                    "model_id": "NB43-NF4-ref",
                    "admissible": False,
                    "total_mdl_bytes": 3_666_260_736,
                    "peak_hbm_bytes": 4_972_502_528,
                    "native_agg_score": 0.90,
                    "decode_b1_tok_per_sec": 14.0,
                    "decode_bn_tok_per_sec": 210.0,
                },
            ],
        },
        agonist_observer_metrics=obs,
        teacher_agonist_delta_auroc=obs["delta_auroc"],
        constellation_envelope_bytes=16_003 * 1024 * 1024,
        constellation_reserve_bytes=2 * 1024**3,
        constellation_min_instances=2,
        mcp_deadline_ms=4000,
    )
    assert receipt["schema_version"] == SCHEMA_VERSION_V21
    assert verify_receipt_sha256(receipt)
    assert validate_v21_receipt_schema(receipt) == []
    assert receipt["verdict"]["code"] == "PROMOTE_BOTH"

    # Axis decomposition sanity check
    contrasts = decompose_axis_effects(
        {"a": receipt, "b": receipt},
        [{"axis": "quantization", "label": "self", "treatment": "a", "reference": "b"}],
    )
    assert len(contrasts) == 1 and contrasts[0]["delta_overall_accuracy"] == 0.0
