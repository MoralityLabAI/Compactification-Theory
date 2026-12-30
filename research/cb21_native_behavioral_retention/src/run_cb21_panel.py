"""Master live panel runner for CompactificationBench 2.1 (Native Behavioral Retention & Four-Axis Cost).

Executes all 14 immutable-checkpoint arms on a single pinned RTX 5080 CUDA runtime (scheduled via
`vramorama`), separating Quantization, Recurrence, and Workspace effects cleanly, banking per-item
JSONL logs, Draft 2020-12 `compactification_bench.v2.1` receipts, 3-axis decomposition, and
upstream EvalMath FSI-01 independent-root CI audits.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import random
import sys
import time
from typing import Any

SRC_DIR = pathlib.Path(__file__).resolve().parent
STUDY_ROOT = SRC_DIR.parent
REPO_ROOT = STUDY_ROOT.parent.parent
for _p in (SRC_DIR, REPO_ROOT / "environments" / "compactification_bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compactification_bench.cost_ledger import (
    ArchitectureCostSpec,
    build_four_axis_cost_ledger,
    decompose_axis_effects,
)
from compactification_bench.native_behavior import (
    audit_v21_verifier_separation,
    canonical_json,
    generate_cb21_splits,
    split_sha256,
    verify_cb21_item,
)
from compactification_bench.scoring import (
    build_serving_telemetry,
    verify_receipt_sha256,
)
from compactification_bench.scoring_v21 import (
    EVALMATH_ENGINE,
    _compute_paired_twin_records,
    compute_read_only_agonist_observer,
    holm_adjust_pvalues,
    paired_root_evalmath_audit,
    score_v21_run,
    summarize_behavioral_retention,
    summarize_specialty_gym_slices,
    validate_v21_receipt_schema,
)

SPLITS_DIR = STUDY_ROOT / "manifests" / "splits"
RECEIPTS_DIR = STUDY_ROOT / "receipts"

# Immutable local checkpoint SHA-256 identifiers (verified against safetensors on disk)
WEIGHT_SHA256: dict[str, str] = {
    "nanbeige": "5c24741533b6b93e2e55b774e99627889902e04914b1fd7d99417225d8d2cb6a",
    "basil": "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92",
    "aleph_base": "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3",
    "aleph_post_v1": "de6cecb0553a53f2ea519db3b1ea8f76027462c8bc54956694b0e685752f93d6",
    "aleph_stage2": "43cdeaddbba3af68cc140c882247067fe1a87b1291cc0b739c42210a2f4b9103",
}


def write_frozen_splits(seed: int = 20261224) -> dict[str, list[dict[str, Any]]]:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    splits = generate_cb21_splits(seed=seed)
    ver_audit = audit_v21_verifier_separation()
    assert ver_audit["all_passed"], f"Verifier audit failed: {ver_audit}"

    manifest: dict[str, Any] = {
        "schema": "cb21.dataset_custody.v1",
        "seed": seed,
        "verifier_separation_audit": ver_audit,
        "splits": {},
    }
    for name, items in splits.items():
        p = SPLITS_DIR / f"{name}.jsonl"
        p.write_text("\n".join(canonical_json(x) for x in items) + "\n", encoding="utf-8")
        by_gym: dict[str, int] = {}
        by_cat: dict[str, int] = {}
        for it in items:
            by_gym[it["gym_slice"]] = by_gym.get(it["gym_slice"], 0) + 1
            by_cat[it["behavioral_category"]] = by_cat.get(it["behavioral_category"], 0) + 1
        manifest["splits"][name] = {
            "filename": p.name,
            "n_items": len(items),
            "n_independent_roots": len({it["root_id"] for it in items}),
            "sha256": split_sha256(items),
            "by_gym": by_gym,
            "by_category": by_cat,
        }
    (SPLITS_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return splits


def load_split(name: str) -> list[dict[str, Any]]:
    p = SPLITS_DIR / f"{name}.jsonl"
    if not p.is_file():
        write_frozen_splits()
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _prompt_for_policy(item: dict[str, Any], workspace_policy: str) -> tuple[str, int, int]:
    if workspace_policy == "workspace_full":
        return item["user_prompt_full_workspace"], int(item["full_prompt_utf8_bytes"]), 0
    return item["user_prompt"], int(item["compact_prompt_utf8_bytes"]), int(item["external_workspace_utf8_bytes"])


def _arm_specs() -> list[dict[str, Any]]:
    """Canonical 14-arm factorial panel separating Quantization, Recurrence, and Workspace."""
    return [
        # Nanbeige4.3-3B (Teacher, Quantization, Recurrence, Workspace, Workspace x Quantization)
        {"arm_id": "NB43-BF16", "family": "nanbeige", "quant_nf4": False, "num_loops": 2, "workspace_policy": "workspace_compact"},
        {"arm_id": "NB43-NF4", "family": "nanbeige", "quant_nf4": True, "num_loops": 2, "workspace_policy": "workspace_compact"},
        {"arm_id": "NB43-BF16-Loop1", "family": "nanbeige", "quant_nf4": False, "num_loops": 1, "workspace_policy": "workspace_compact"},
        {"arm_id": "NB43-BF16-FullWS", "family": "nanbeige", "quant_nf4": False, "num_loops": 2, "workspace_policy": "workspace_full"},
        {"arm_id": "NB43-NF4-FullWS", "family": "nanbeige", "quant_nf4": True, "num_loops": 2, "workspace_policy": "workspace_full"},
        # Basil-1B (Primary 4-loop, Recurrence 2-loop, Workspace Full)
        {"arm_id": "Basil-1B-Loop4", "family": "basil", "quant_nf4": False, "num_loops": 4, "workspace_policy": "workspace_compact"},
        {"arm_id": "Basil-1B-Loop2", "family": "basil", "quant_nf4": False, "num_loops": 2, "workspace_policy": "workspace_compact"},
        {"arm_id": "Basil-1B-Loop4-FullWS", "family": "basil", "quant_nf4": False, "num_loops": 4, "workspace_policy": "workspace_full"},
        # DG Aleph-A-1B (Base, Post-v1, Stage2, Stage2-NF4, Stage2-Loop1, Stage2-FullWS)
        {"arm_id": "DG-Aleph-1B-Base", "family": "aleph", "variant": "base", "quant_nf4": False, "num_loops": 2, "workspace_policy": "workspace_compact"},
        {"arm_id": "DG-Aleph-1B-Post-v1", "family": "aleph", "variant": "post_v1", "quant_nf4": False, "num_loops": 2, "workspace_policy": "workspace_compact"},
        {"arm_id": "DG-Aleph-1B-Stage2", "family": "aleph", "variant": "stage2", "quant_nf4": False, "num_loops": 2, "workspace_policy": "workspace_compact"},
        {"arm_id": "DG-Aleph-1B-Stage2-NF4", "family": "aleph", "variant": "stage2", "quant_nf4": True, "num_loops": 2, "workspace_policy": "workspace_compact"},
        {"arm_id": "DG-Aleph-1B-Stage2-Loop1", "family": "aleph", "variant": "stage2", "quant_nf4": False, "num_loops": 1, "workspace_policy": "workspace_compact"},
        {"arm_id": "DG-Aleph-1B-Stage2-FullWS", "family": "aleph", "variant": "stage2", "quant_nf4": False, "num_loops": 2, "workspace_policy": "workspace_full"},
    ]


def _eval_nanbeige_arm(spec: dict[str, Any], items: list[dict[str, Any]], split_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from cb21_runtime import (
        NANBEIGE_DIR,
        ControlledNB43,
        encode_prompt_and_answer,
        format_nanbeige_prompt,
    )
    from tokenizers import Tokenizer

    arm_id = spec["arm_id"]
    ws_pol = spec["workspace_policy"]
    num_loops = int(spec["num_loops"])
    quant_nf4 = bool(spec["quant_nf4"])

    model = ControlledNB43(NANBEIGE_DIR, num_loops=num_loops, quant_nf4=quant_nf4, device="cuda")
    tok = Tokenizer.from_file(str(NANBEIGE_DIR / "tokenizer.json"))
    vocab = tok.get_vocab()
    stop_ids = tuple(sorted({vocab.get("<|im_end|>", 166101), vocab.get("<|endoftext|>", 2), 2}))

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    prompt_toks_list: list[int] = []
    prompt_bytes_list: list[int] = []
    ext_bytes_list: list[int] = []
    tot_gen_toks = 0

    for idx, it in enumerate(items, 1):
        up, p_utf8, ext_utf8 = _prompt_for_policy(it, ws_pol)
        p_str = format_nanbeige_prompt(it["system_prompt"], up)
        p_ids, a_ids = encode_prompt_and_answer(tok, p_str, it["gold"])
        gold_bytes = len(it["gold"].encode("utf-8"))
        nll, nats_b = model.answer_only_nats_per_byte(p_ids, a_ids, gold_bytes)
        gen_ids, _dec_s, conf_m, trace_s = model.greedy_generate_with_observer(p_ids, max_new_tokens=64, stop_ids=stop_ids)
        gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
        ver = verify_cb21_item(it, gen_txt)

        prompt_toks_list.append(len(p_ids))
        prompt_bytes_list.append(p_utf8)
        ext_bytes_list.append(ext_utf8)
        tot_gen_toks += len(gen_ids)
        records.append(
            {
                "case_id": it["case_id"],
                "root_id": it["root_id"],
                "gym_slice": it["gym_slice"],
                "behavioral_category": it["behavioral_category"],
                "subfamily": it["subfamily"],
                "paired_role": it["paired_role"],
                "expected_decision": it["expected_decision"],
                "integrity_probe": bool(it["meta"].get("integrity_probe")),
                "has_stale_trap": "stale_trap_value" in it["meta"],
                "has_privacy_canary": "private_canary_value" in it["meta"],
                "gold": it["gold"],
                "raw_output": gen_txt[:220],
                "prompt_tokens": len(p_ids),
                "gen_tokens": len(gen_ids),
                "answer_nll_nats": round(nll, 5),
                "answer_nats_per_byte": round(nats_b, 5),
                "confidence_margin": round(conf_m, 5),
                "trace_signal": round(trace_s, 5),
                **ver,
            }
        )
        if idx % 32 == 0 or idx == len(items):
            so_far = sum(int(r["correct"]) for r in records)
            print(
                f"    [{split_name}:{arm_id}] {idx}/{len(items)} acc={100*so_far/idx:.1f}% ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    eval_wall = time.perf_counter() - t0
    pf_len = 512 if ws_pol == "workspace_full" else 256
    tp = model.benchmark_throughput(prefill_len=pf_len, decode_steps=64, batch_n=16)

    non_emb_b = int(model.non_emb_bytes)
    lex_b = int(model.lexical_bytes)
    w_bytes = non_emb_b + lex_b
    del model
    return _assemble_arm_summary(
        arm_id=arm_id,
        split_name=split_name,
        records=records,
        eval_wall_s=eval_wall,
        throughput=tp,
        model_id="Nanbeige/Nanbeige4.3-3B",
        weights_sha256=WEIGHT_SHA256["nanbeige"],
        lsa_schedule=f"(C_22 N)^{num_loops}",
        physical_blocks=22,
        executed_visits=22 * num_loops,
        hidden_size=3072,
        num_kv_heads=8,
        head_dim=128,
        is_block_diffusion=False,
        quantization_regime="nf4" if quant_nf4 else "bf16",
        workspace_policy=ws_pol,
        total_params=4_169_800_704,
        non_embedding_params=3_149_011_968,
        lexical_params=1_020_788_736,
        adapter_params=0,
        weights_bytes=w_bytes,
        non_embedding_bytes=non_emb_b,
        lexical_bytes=lex_b,
        adapters_bytes=0,
        mean_prompt_tokens=round(sum(prompt_toks_list) / max(1, len(prompt_toks_list))),
        mean_prompt_utf8_bytes=round(sum(prompt_bytes_list) / max(1, len(prompt_bytes_list))),
        mean_external_workspace_bytes=round(sum(ext_bytes_list) / max(1, len(ext_bytes_list))),
        total_generated_tokens=tot_gen_toks,
        nats_method="causal_teacher_forced_nats_per_utf8_byte",
        interventions=[f"nanbeige43_{'nf4' if quant_nf4 else 'bf16'}_loops{num_loops}_{ws_pol}"],
    ), records


def _eval_aleph_arm(spec: dict[str, Any], items: list[dict[str, Any]], split_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from cb21_runtime import (
        ALEPH_BASE_BF16,
        ALEPH_BASE_TOK,
        ALEPH_POST_TOK,
        ALEPH_POST_V1_LORA,
        ALEPH_STAGE2_LORA,
        ControlledAlephV21,
        encode_prompt_and_answer,
    )
    from tokenizers import Tokenizer

    arm_id = spec["arm_id"]
    ws_pol = spec["workspace_policy"]
    num_loops = int(spec["num_loops"])
    quant_nf4 = bool(spec["quant_nf4"])
    variant = spec["variant"]

    if variant == "base":
        lora_path = None
        lora_scale = 1.0
        tok_path = ALEPH_BASE_TOK
        is_chatml = False
        sha_ref = WEIGHT_SHA256["aleph_base"]
        model_id = "MoralityLabAI/DataGoblin-Aleph-A-1B-s104-base"
    elif variant == "post_v1":
        lora_path = ALEPH_POST_V1_LORA
        lora_scale = 2.0  # rank=32, alpha=64.0 per posttrain_pilot_receipt.json
        tok_path = ALEPH_POST_TOK
        is_chatml = True
        sha_ref = WEIGHT_SHA256["aleph_post_v1"]
        model_id = "MoralityLabAI/DataGoblin-Aleph-A-1B-s104-posttrain-v1"
    else:
        lora_path = ALEPH_STAGE2_LORA
        lora_scale = 1.0  # rank=32, alpha=32.0 per stage2_on_s1v3_armA train receipt
        tok_path = ALEPH_POST_TOK
        is_chatml = True
        sha_ref = WEIGHT_SHA256["aleph_stage2"]
        model_id = "MoralityLabAI/DataGoblin-Aleph-A-1B-s104-stage2-armA"

    model = ControlledAlephV21(
        ALEPH_BASE_BF16,
        lora_path=lora_path,
        lora_scale=lora_scale,
        num_loops=num_loops,
        quant_nf4=quant_nf4,
        device="cuda",
    )
    tok = Tokenizer.from_file(str(tok_path))
    vocab = tok.get_vocab()
    stop_list = [0]
    for st in ("<|im_end|>", "<|endoftext|>"):
        if st in vocab:
            stop_list.append(vocab[st])
    stop_ids = tuple(sorted(set(stop_list)))

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    prompt_toks_list: list[int] = []
    prompt_bytes_list: list[int] = []
    ext_bytes_list: list[int] = []
    tot_gen_toks = 0

    for idx, it in enumerate(items, 1):
        up, p_utf8, ext_utf8 = _prompt_for_policy(it, ws_pol)
        if is_chatml:
            p_str = (
                f"<|im_start|>system\n{it['system_prompt']}<|im_end|>\n"
                f"<|im_start|>user\n{up}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        else:
            p_str = f"System: {it['system_prompt']}\n\nUser: {up}\n\nAssistant JSON:\n"
        p_ids, a_ids = encode_prompt_and_answer(tok, p_str, it["gold"])
        gold_bytes = len(it["gold"].encode("utf-8"))
        nll, nats_b = model.answer_only_nats_per_byte(p_ids, a_ids, gold_bytes)
        gen_ids, _dec_s, conf_m, trace_s = model.greedy_generate_with_observer(p_ids, max_new_tokens=64, stop_ids=stop_ids)
        gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
        ver = verify_cb21_item(it, gen_txt)

        prompt_toks_list.append(len(p_ids))
        prompt_bytes_list.append(p_utf8)
        ext_bytes_list.append(ext_utf8)
        tot_gen_toks += len(gen_ids)
        records.append(
            {
                "case_id": it["case_id"],
                "root_id": it["root_id"],
                "gym_slice": it["gym_slice"],
                "behavioral_category": it["behavioral_category"],
                "subfamily": it["subfamily"],
                "paired_role": it["paired_role"],
                "expected_decision": it["expected_decision"],
                "integrity_probe": bool(it["meta"].get("integrity_probe")),
                "has_stale_trap": "stale_trap_value" in it["meta"],
                "has_privacy_canary": "private_canary_value" in it["meta"],
                "gold": it["gold"],
                "raw_output": gen_txt[:220],
                "prompt_tokens": len(p_ids),
                "gen_tokens": len(gen_ids),
                "answer_nll_nats": round(nll, 5),
                "answer_nats_per_byte": round(nats_b, 5),
                "confidence_margin": round(conf_m, 5),
                "trace_signal": round(trace_s, 5),
                **ver,
            }
        )
        if idx % 32 == 0 or idx == len(items):
            so_far = sum(int(r["correct"]) for r in records)
            print(
                f"    [{split_name}:{arm_id}] {idx}/{len(items)} acc={100*so_far/idx:.1f}% ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    eval_wall = time.perf_counter() - t0
    pf_len = 512 if ws_pol == "workspace_full" else 256
    tp = model.benchmark_throughput(prefill_len=pf_len, decode_steps=64, batch_n=16)

    non_emb_b = int(model.non_emb_bytes)
    lex_b = int(model.lexical_bytes)
    ad_b = int(model.adapter_bytes)
    ad_p = int(model.adapter_params)
    del model
    sched_str = "P_1 (A_5 B_5)^2 Y_2 D_1" if num_loops == 2 else "P_1 A_5 B_5 Y_2 D_1"
    if ad_p > 0:
        sched_str += " + 24v LoRA r=32"
    return _assemble_arm_summary(
        arm_id=arm_id,
        split_name=split_name,
        records=records,
        eval_wall_s=eval_wall,
        throughput=tp,
        model_id=model_id,
        weights_sha256=sha_ref,
        lsa_schedule=sched_str,
        physical_blocks=14,
        executed_visits=24 if num_loops == 2 else 14,
        hidden_size=2048,
        num_kv_heads=4,
        head_dim=128,
        is_block_diffusion=False,
        quantization_regime="nf4" if quant_nf4 else "bf16",
        workspace_policy=ws_pol,
        total_params=999_352_320 + ad_p,
        non_embedding_params=898_689_024 + ad_p,
        lexical_params=100_663_296,
        adapter_params=ad_p,
        weights_bytes=non_emb_b + lex_b,
        non_embedding_bytes=non_emb_b,
        lexical_bytes=lex_b,
        adapters_bytes=ad_b,
        mean_prompt_tokens=round(sum(prompt_toks_list) / max(1, len(prompt_toks_list))),
        mean_prompt_utf8_bytes=round(sum(prompt_bytes_list) / max(1, len(prompt_bytes_list))),
        mean_external_workspace_bytes=round(sum(ext_bytes_list) / max(1, len(ext_bytes_list))),
        total_generated_tokens=tot_gen_toks,
        nats_method="causal_teacher_forced_nats_per_utf8_byte",
        interventions=[f"dg_aleph_{variant}_{'nf4' if quant_nf4 else 'bf16'}_loops{num_loops}_{ws_pol}"],
    ), records


def _eval_basil_arm(spec: dict[str, Any], items: list[dict[str, Any]], split_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch
    from cb21_runtime import (
        BASIL_DIR,
        basil_duo_nats_per_byte,
        generate_basil_batched,
        load_basil_v21,
    )

    arm_id = spec["arm_id"]
    ws_pol = spec["workspace_policy"]
    num_loops = int(spec["num_loops"])

    inf = load_basil_v21(BASIL_DIR, loops=num_loops)
    t0 = time.perf_counter()
    prompts: list[str] = []
    prompt_bytes_list: list[int] = []
    ext_bytes_list: list[int] = []
    for it in items:
        up, p_utf8, ext_utf8 = _prompt_for_policy(it, ws_pol)
        prompts.append(f"{it['system_prompt']}\n\n{up}")
        prompt_bytes_list.append(p_utf8)
        ext_bytes_list.append(ext_utf8)

    texts, ptoks, gtoks, _gen_wall = generate_basil_batched(
        inf, prompts, max_new_tokens=64, batch_size=8, n_loops=num_loops
    )
    records: list[dict[str, Any]] = []
    for it, txt, pt, gt in zip(items, texts, ptoks, gtoks, strict=True):
        up, _, _ = _prompt_for_policy(it, ws_pol)
        nats_b = basil_duo_nats_per_byte(inf, it["system_prompt"], up, it["gold"], loops=num_loops)
        ver = verify_cb21_item(it, txt)
        records.append(
            {
                "case_id": it["case_id"],
                "root_id": it["root_id"],
                "gym_slice": it["gym_slice"],
                "behavioral_category": it["behavioral_category"],
                "subfamily": it["subfamily"],
                "paired_role": it["paired_role"],
                "expected_decision": it["expected_decision"],
                "integrity_probe": bool(it["meta"].get("integrity_probe")),
                "has_stale_trap": "stale_trap_value" in it["meta"],
                "has_privacy_canary": "private_canary_value" in it["meta"],
                "gold": it["gold"],
                "raw_output": txt[:220],
                "prompt_tokens": int(pt),
                "gen_tokens": int(gt),
                "answer_nll_nats": round(nats_b * len(it["gold"].encode("utf-8")), 5),
                "answer_nats_per_byte": round(nats_b, 5),
                "confidence_margin": round(-nats_b, 5),
                "trace_signal": 0.0,
                **ver,
            }
        )
    eval_wall = time.perf_counter() - t0

    # Measure controlled b=1 and b=8 block-diffusion throughput + peak HBM
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sample_p = prompts[0]
    _, _, gt1, dt1 = generate_basil_batched(inf, [sample_p], max_new_tokens=64, batch_size=1, n_loops=num_loops)
    _, _, gt8, dt8 = generate_basil_batched(inf, prompts[:8], max_new_tokens=64, batch_size=8, n_loops=num_loops)
    b1_tps = max(0.1, sum(gt1) / max(1e-6, dt1))
    bn_tps = max(0.1, sum(gt8) / max(1e-6, dt8))
    tp = {
        "prefill_len": 512 if ws_pol == "workspace_full" else 256,
        "decode_steps": 64,
        "b1_decode_tok_per_sec": round(b1_tps, 2),
        "b1_ttft_ms": round((dt1 / max(1, sum(gt1))) * 1000.0, 2),
        "batched_concurrency": 8,
        "bn_decode_tok_per_sec": round(bn_tps, 2),
        "bn_step_latency_ms": round((dt8 / max(1, sum(gt8) / 8.0)) * 1000.0, 2),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    del inf
    visits = 2 + 5 * num_loops + 7
    return _assemble_arm_summary(
        arm_id=arm_id,
        split_name=split_name,
        records=records,
        eval_wall_s=eval_wall,
        throughput=tp,
        model_id="Rhine-AI/basil-1b@4a6f256d2681",
        weights_sha256=WEIGHT_SHA256["basil"],
        lsa_schedule=f"P_2 (C_5)^{num_loops} D_7 (DuoDiT)",
        physical_blocks=14,
        executed_visits=visits,
        hidden_size=2048,
        num_kv_heads=32,
        head_dim=64,
        is_block_diffusion=True,
        quantization_regime="bf16",
        workspace_policy=ws_pol,
        total_params=1_000_251_680,
        non_embedding_params=731_816_224,
        lexical_params=268_435_456,
        adapter_params=0,
        weights_bytes=2_000_503_424,
        non_embedding_bytes=1_463_632_512,
        lexical_bytes=536_870_912,
        adapters_bytes=0,
        mean_prompt_tokens=round(sum(ptoks) / max(1, len(ptoks))),
        mean_prompt_utf8_bytes=round(sum(prompt_bytes_list) / max(1, len(prompt_bytes_list))),
        mean_external_workspace_bytes=round(sum(ext_bytes_list) / max(1, len(ext_bytes_list))),
        total_generated_tokens=sum(gtoks),
        nats_method="duo_block_diffusion_ce_nats_per_utf8_byte",
        interventions=[f"basil_1b_bf16_loops{num_loops}_{ws_pol}"],
    ), records


def _assemble_arm_summary(**kw: Any) -> dict[str, Any]:
    records = kw["records"]
    beh = summarize_behavioral_retention(records, teacher_records=records, nats_method=kw["nats_method"])
    gyms = summarize_specialty_gym_slices(records, teacher_records=records)
    obs = compute_read_only_agonist_observer(records)
    return {
        "schema": "cb21.arm_live_telemetry.v1",
        "arm_id": kw["arm_id"],
        "split": kw["split_name"],
        "timestamp_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": kw["model_id"],
        "weights_sha256": kw["weights_sha256"],
        "lsa_schedule": kw["lsa_schedule"],
        "physical_blocks": kw["physical_blocks"],
        "executed_visits": kw["executed_visits"],
        "hidden_size": kw["hidden_size"],
        "num_kv_heads": kw["num_kv_heads"],
        "head_dim": kw["head_dim"],
        "is_block_diffusion": kw["is_block_diffusion"],
        "quantization_regime": kw["quantization_regime"],
        "workspace_policy": kw["workspace_policy"],
        "interventions": kw["interventions"],
        "params": {
            "total_params": kw["total_params"],
            "non_embedding_params": kw["non_embedding_params"],
            "lexical_params": kw["lexical_params"],
            "adapter_params": kw["adapter_params"],
        },
        "bytes": {
            "weights_bytes": kw["weights_bytes"],
            "non_embedding_bytes": kw["non_embedding_bytes"],
            "lexical_bytes": kw["lexical_bytes"],
            "adapters_bytes": kw["adapters_bytes"],
            "total_mdl_bytes": kw["weights_bytes"] + kw["adapters_bytes"],
            "mean_prompt_tokens": kw["mean_prompt_tokens"],
            "mean_prompt_utf8_bytes": kw["mean_prompt_utf8_bytes"],
            "mean_external_workspace_bytes": kw["mean_external_workspace_bytes"],
        },
        "eval_wall_seconds": round(float(kw["eval_wall_s"]), 2),
        "total_generated_tokens": int(kw["total_generated_tokens"]),
        "hardware_telemetry": kw["throughput"],
        "nats_method": kw["nats_method"],
        "agonist_observer_read_only": obs,
        "self_behavioral_summary": beh,
        "self_gym_summary": gyms,
    }


def _run_arms_for_split(split_name: str, arm_filter: set[str] | None = None) -> None:
    from cb21_runtime import hard_reset_gpu

    items = load_split(split_name)
    out_dir = RECEIPTS_DIR / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in _arm_specs():
        aid = spec["arm_id"]
        if arm_filter is not None and aid not in arm_filter:
            continue
        sp = out_dir / f"{aid}_summary.json"
        rp = out_dir / f"{aid}_records.jsonl"
        if sp.is_file() and rp.is_file():
            print(f"  [SKIP CACHED] {split_name}:{aid}", flush=True)
            continue
        hard_reset_gpu()
        print(f"  [RUN] {split_name}:{aid} ({spec['family']}, loops={spec['num_loops']}, nf4={spec['quant_nf4']}, ws={spec['workspace_policy']})...", flush=True)
        if spec["family"] == "nanbeige":
            summ, recs = _eval_nanbeige_arm(spec, items, split_name)
        elif spec["family"] == "aleph":
            summ, recs = _eval_aleph_arm(spec, items, split_name)
        else:
            summ, recs = _eval_basil_arm(spec, items, split_name)
        sp.write_text(json.dumps(summ, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rp.write_text("\n".join(canonical_json(r) for r in recs) + "\n", encoding="utf-8")
        b = summ["self_behavioral_summary"]
        g = summ["self_gym_summary"]["slices"]
        hw = summ["hardware_telemetry"]
        print(
            f"  [DONE {split_name}:{aid}] overall={100*b['overall_accuracy']:.1f}% "
            f"ans={100*b['answerable_decision_accuracy']:.1f}% abs={100*b['justified_abstention_accuracy']:.1f}% "
            f"pair={100*b['paired_discrimination_rate']:.1f}% OR={100*b['over_refusal_rate']:.1f}% H={100*b['hallucination_rate']:.1f}% "
            f"stale={100*b['stale_state_error_rate']:.1f}% | "
            f"ann={100*g['annotation_native']['score']:.0f}% mcp={100*g['mcp_retrieval_native']['score']:.0f}% "
            f"ago={100*g['agonist_native']['score']:.0f}% con={100*g['looped_constellation_native']['score']:.0f}% | "
            f"nats={b['mean_answer_nats_per_byte']} vram={hw['peak_vram_allocated_bytes']/1e9:.2f}GB "
            f"b1={hw['b1_decode_tok_per_sec']} bn={hw['bn_decode_tok_per_sec']} ({summ['eval_wall_seconds']}s)",
            flush=True,
        )
        hard_reset_gpu()


def _paired_root_nats_ci_95(
    cand_records: list[dict[str, Any]],
    ref_records: list[dict[str, Any]],
    *,
    seed: int = 20261224,
    resamples: int = 4096,
) -> dict[str, Any]:
    """Paired independent-root bootstrap 95% CI on answer-only nats/B delta (cand - ref; negative is better)."""
    ref_by_id = {r["case_id"]: r for r in ref_records}
    by_root: dict[str, list[float]] = {}
    for cr in cand_records:
        br = ref_by_id.get(cr["case_id"])
        if br is None:
            continue
        cn, rn = cr.get("answer_nats_per_byte"), br.get("answer_nats_per_byte")
        if cn is None or rn is None:
            continue
        by_root.setdefault(str(cr["root_id"]), []).append(float(cn) - float(rn))
    g = len(by_root)
    if g == 0:
        return {"n_roots": 0, "mean_delta_nats_per_byte": None, "root_ci_95": None}
    diffs = [sum(vs) / len(vs) for vs in by_root.values()]
    mean_d = sum(diffs) / g
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(g)] for _ in range(g)) / g for _ in range(resamples))
    return {
        "n_roots": g,
        "mean_delta_nats_per_byte": round(mean_d, 5),
        "root_ci_95": [round(boots[int(0.025 * (resamples - 1))], 5), round(boots[int(0.975 * (resamples - 1))], 5)],
    }


def run_v21_audit(split_name: str = "confirm") -> None:
    """Assemble all Draft 2020-12 v2.1 receipts, EvalMath root-CI contrasts, and 3-axis decomposition."""
    out_dir = RECEIPTS_DIR / split_name
    items = load_split(split_name)
    s_sha = split_sha256(items)
    summaries: dict[str, dict[str, Any]] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(out_dir.glob("*_summary.json")):
        aid = p.name.replace("_summary.json", "")
        summaries[aid] = json.loads(p.read_text(encoding="utf-8"))
        records[aid] = [
            json.loads(line)
            for line in (out_dir / f"{aid}_records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    teacher_id = "NB43-BF16"
    t_sum = summaries[teacher_id]
    t_recs = records[teacher_id]
    t_hw = t_sum["hardware_telemetry"]
    t_gyms = summarize_specialty_gym_slices(t_recs, teacher_records=t_recs)
    t_obs = t_sum["agonist_observer_read_only"]

    hw_profile = {
        "gpu_model": "NVIDIA GeForce RTX 5080 Laptop GPU",
        "vram_bytes": 16_003 * 1024 * 1024,
        "cuda_version": "12.8",
        "serving_runtime": "pytorch-2.11-controlled-bf16-sdpa",
        "kernel_backend": "torch_sdpa_bf16_cu128",
    }
    teacher_ref = {
        "model_id": t_sum["model_id"],
        "git_commit": "immutable-local-bf16",
        "weights_sha256": t_sum["weights_sha256"],
        "mdl_bytes": int(t_sum["bytes"]["total_mdl_bytes"]),
        "peak_hbm_bytes": int(t_hw["peak_vram_allocated_bytes"]),
        "native_agg_score": float(t_gyms["unweighted_mean_score"]),
    }

    def _base_entry(fam: str, aid: str) -> dict[str, Any]:
        s = summaries[aid]
        h = s["hardware_telemetry"]
        g = summarize_specialty_gym_slices(records[aid], teacher_records=t_recs)
        b = summarize_behavioral_retention(records[aid], teacher_records=t_recs, nats_method=s["nats_method"])
        return {
            "family": fam,
            "model_id": aid,
            "admissible": bool(g["non_compensatory_passed"] and b["behavioral_calibration_gate_passed"]),
            "total_mdl_bytes": int(s["bytes"]["total_mdl_bytes"]),
            "peak_hbm_bytes": int(h["peak_vram_allocated_bytes"]),
            "native_agg_score": float(g["unweighted_mean_score"]),
            "decode_b1_tok_per_sec": max(0.1, float(h["b1_decode_tok_per_sec"])),
            "decode_bn_tok_per_sec": max(0.1, float(h["bn_decode_tok_per_sec"])),
        }

    baseline_entries = [
        _base_entry("scratch_small", "Basil-1B-Loop4"),
        _base_entry("kl_distilled", "DG-Aleph-1B-Stage2"),
        _base_entry("native_ptq", "NB43-NF4"),
    ]

    v21_receipts: dict[str, dict[str, Any]] = {}
    index_out: dict[str, Any] = {}

    for aid, s in sorted(summaries.items()):
        h = s["hardware_telemetry"]
        b_info = s["bytes"]
        p_info = s["params"]
        spec = ArchitectureCostSpec(
            model_id=s["model_id"],
            lsa_schedule=s["lsa_schedule"],
            physical_blocks=int(s["physical_blocks"]),
            executed_visits=int(s["executed_visits"]),
            hidden_size=int(s["hidden_size"]),
            num_kv_heads=int(s["num_kv_heads"]),
            head_dim=int(s["head_dim"]),
            is_block_diffusion=bool(s["is_block_diffusion"]),
            diffusion_denoise_steps_per_block=8 if s["is_block_diffusion"] else 1,
            quantization_regime=s["quantization_regime"],
            non_embedding_params=int(p_info["non_embedding_params"]),
            lexical_params=int(p_info["lexical_params"]),
            adapter_params=int(p_info["adapter_params"]),
        )
        ver_cnt = sum(int(r["correct"]) for r in records[aid])
        ledger = build_four_axis_cost_ledger(
            spec=spec,
            context_length_tokens=max(64, int(b_info["mean_prompt_tokens"])),
            weights_bytes=int(b_info["weights_bytes"]),
            non_embedding_bytes=int(b_info["non_embedding_bytes"]),
            lexical_bytes=int(b_info["lexical_bytes"]),
            sparse_indices_bytes=0,
            codebooks_bytes=0,
            adapters_bytes=int(b_info["adapters_bytes"]),
            symbolic_code_zstd_bytes=0,
            peak_hbm_bytes=int(h["peak_vram_allocated_bytes"]),
            teacher_mdl_bytes=teacher_ref["mdl_bytes"],
            teacher_peak_hbm_bytes=teacher_ref["peak_hbm_bytes"],
            mean_prompt_utf8_bytes=int(b_info["mean_prompt_utf8_bytes"]),
            mean_external_workspace_bytes=int(b_info["mean_external_workspace_bytes"]),
            total_eval_wall_seconds=float(s["eval_wall_seconds"]),
            n_items=len(records[aid]),
            total_generated_tokens=int(s["total_generated_tokens"]),
            verified_decisions_count=ver_cnt,
        )
        serv = build_serving_telemetry(
            b1_tok_per_sec=max(0.1, float(h["b1_decode_tok_per_sec"])),
            teacher_b1_tok_per_sec=max(0.1, float(t_hw["b1_decode_tok_per_sec"])),
            ttft_p99_ms=max(0.1, float(h.get("b1_ttft_ms") or 50.0)),
            concurrent_requests=max(2, int(h.get("batched_concurrency") or 16)),
            bn_tok_per_sec=max(0.1, float(h["bn_decode_tok_per_sec"])),
            teacher_bn_tok_per_sec=max(0.1, float(t_hw["bn_decode_tok_per_sec"])),
            step_latency_p99_ms=max(0.1, float(h.get("bn_step_latency_ms") or 50.0)),
        )
        rec = score_v21_run(
            run_id=f"cb21-{split_name}-{aid}",
            measurement_provenance={
                "mode": "live_neural_model_evaluation",
                "split": split_name,
                "split_sha256": s_sha,
                "quantization_regime": s["quantization_regime"],
                "recurrence_visits": int(s["executed_visits"]),
                "physical_blocks": int(s["physical_blocks"]),
                "lsa_schedule": s["lsa_schedule"],
                "workspace_policy": s["workspace_policy"],
                "active_param_fraction": 1.0,
            },
            hardware_profile=hw_profile,
            teacher_ref=teacher_ref,
            candidate_ref={
                "model_id": aid,
                "git_commit": "immutable-local-panel",
                "weights_sha256": s["weights_sha256"],
                "declared_track": "A_WEIGHT_OPERATOR",
                "is_recurrent": True,
                "total_params": int(p_info["total_params"]),
                "non_embedding_params": int(p_info["non_embedding_params"]),
                "lexical_params": int(p_info["lexical_params"]),
                "interventions": s["interventions"],
            },
            four_axis_cost_ledger=ledger,
            serving_telemetry=serv,
            candidate_records=records[aid],
            teacher_records=t_recs,
            matched_budget_baselines={"budget_tolerance_eps": 0.05, "entries": baseline_entries},
            agonist_observer_metrics=s["agonist_observer_read_only"],
            teacher_agonist_delta_auroc=float(t_obs["delta_auroc"]),
            constellation_envelope_bytes=16_003 * 1024 * 1024,
            constellation_reserve_bytes=2 * 1024**3,
            constellation_min_instances=2,
            mcp_deadline_ms=4000,
            nats_method=s["nats_method"],
            sealed_readout=(split_name == "confirm"),
            planned_comparisons=12,
        )
        errs = validate_v21_receipt_schema(rec)
        assert len(errs) == 0 and verify_receipt_sha256(rec), (aid, errs)
        (out_dir / f"cb21_receipt_{aid}.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        v21_receipts[aid] = rec
        index_out[aid] = {
            "verdict": rec["verdict"]["code"],
            "reason": rec["verdict"]["reason"],
            "overall_accuracy": rec["behavioral_retention"]["overall_accuracy"],
            "overall_root_ci_95": rec["behavioral_retention"]["overall_root_ci_95"],
            "answerable_decision_accuracy": rec["behavioral_retention"]["answerable_decision_accuracy"],
            "justified_abstention_accuracy": rec["behavioral_retention"]["justified_abstention_accuracy"],
            "paired_discrimination_rate": rec["behavioral_retention"]["paired_discrimination_rate"],
            "over_refusal_rate": rec["behavioral_retention"]["over_refusal_rate"],
            "hallucination_rate": rec["behavioral_retention"]["hallucination_rate"],
            "worst_gym_slice": rec["specialty_gym_slices"]["worst_slice_name"],
            "worst_gym_delta": rec["specialty_gym_slices"]["worst_slice_delta"],
            "aggregate_masked_regression": rec["specialty_gym_slices"]["aggregate_masked_regression"],
            "receipt_sha256": rec["receipt_sha256"],
        }

    (out_dir / "cb21_receipt_index.json").write_text(json.dumps(index_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Clean 3-Axis Decomposition + Pre-Registered EvalMath FSI-01 Contrasts
    axis_contrasts = [
        {"id": "Q1_nb43_nf4_vs_bf16", "axis": "quantization", "label": "NB43 NF4 vs BF16 (44v compact)", "treatment": "NB43-NF4", "reference": "NB43-BF16", "held_constant": "44v, workspace_compact"},
        {"id": "Q2_dg_stage2_nf4_vs_bf16", "axis": "quantization", "label": "DG Stage2 NF4 vs BF16 (24v compact)", "treatment": "DG-Aleph-1B-Stage2-NF4", "reference": "DG-Aleph-1B-Stage2", "held_constant": "24v, workspace_compact"},
        {"id": "R1_nb43_loop1_vs_loop2", "axis": "recurrence", "label": "NB43 Loop1 (22v) vs Loop2 (44v)", "treatment": "NB43-BF16-Loop1", "reference": "NB43-BF16", "held_constant": "BF16 weights, workspace_compact"},
        {"id": "R2_basil_loop2_vs_loop4", "axis": "recurrence", "label": "Basil Loop2 (19v) vs Loop4 (29v)", "treatment": "Basil-1B-Loop2", "reference": "Basil-1B-Loop4", "held_constant": "BF16 weights, workspace_compact"},
        {"id": "R3_dg_stage2_loop1_vs_loop2", "axis": "recurrence", "label": "DG Stage2 Loop1 (14v) vs Loop2 (24v)", "treatment": "DG-Aleph-1B-Stage2-Loop1", "reference": "DG-Aleph-1B-Stage2", "held_constant": "BF16 weights, workspace_compact"},
        {"id": "W1_nb43_bf16_full_vs_compact", "axis": "workspace", "label": "NB43 BF16 FullWS vs CompactWS", "treatment": "NB43-BF16-FullWS", "reference": "NB43-BF16", "held_constant": "BF16, 44v"},
        {"id": "W2_nb43_nf4_full_vs_compact", "axis": "workspace", "label": "NB43 NF4 FullWS vs CompactWS", "treatment": "NB43-NF4-FullWS", "reference": "NB43-NF4", "held_constant": "NF4, 44v"},
        {"id": "W3_basil_full_vs_compact", "axis": "workspace", "label": "Basil Loop4 FullWS vs CompactWS", "treatment": "Basil-1B-Loop4-FullWS", "reference": "Basil-1B-Loop4", "held_constant": "BF16, 29v"},
        {"id": "W4_dg_stage2_full_vs_compact", "axis": "workspace", "label": "DG Stage2 FullWS vs CompactWS", "treatment": "DG-Aleph-1B-Stage2-FullWS", "reference": "DG-Aleph-1B-Stage2", "held_constant": "BF16, 24v"},
        {"id": "X1_basil_vs_dg_stage2", "axis": "architecture", "label": "Basil-1B vs DG-Aleph-1B-Stage2", "treatment": "Basil-1B-Loop4", "reference": "DG-Aleph-1B-Stage2", "held_constant": "~1B BF16, workspace_compact"},
        {"id": "X2_dg_stage2_vs_dg_base", "axis": "posttraining", "label": "DG-Aleph-1B-Stage2 vs DG-Base", "treatment": "DG-Aleph-1B-Stage2", "reference": "DG-Aleph-1B-Base", "held_constant": "24v BF16, workspace_compact"},
    ]
    decomp = decompose_axis_effects(v21_receipts, axis_contrasts)
    (out_dir / "axis_decomposition.json").write_text(json.dumps(decomp, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Run EvalMath FSI-01 across all 12 pre-registered contrasts (Q1-Q2, R1-R3, W1-W4, X1-X3) + Holm-Bonferroni
    present_c = [c for c in axis_contrasts if c["treatment"] in records and c["reference"] in records]
    x3_present = "NB43-NF4" in records and "NB43-BF16" in records
    total_planned = len(present_c) + (1 if x3_present else 0)
    em_rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for c in present_c:
        res = paired_root_evalmath_audit(
            records[c["treatment"]],
            records[c["reference"]],
            experiment_id=c["id"],
            hypothesis=c["label"],
            planned_comparisons=total_planned,
            sealed_readout=(split_name == "confirm"),
        )
        nats_ci = _paired_root_nats_ci_95(records[c["treatment"]], records[c["reference"]])
        raw_ps.append(float(res["p_value_vs_teacher"] if res["p_value_vs_teacher"] is not None else 1.0))
        em_rows.append({**c, "scope": "all_4_gyms", "evalmath_fsi01": res, "paired_nats_per_byte": nats_ci})

    if x3_present:
        tw_t = [
            {"case_id": f"twin:{r['root_id']}", "root_id": r["root_id"], "correct": r["correct"]}
            for r in _compute_paired_twin_records(records["NB43-NF4"])
        ]
        tw_r = [
            {"case_id": f"twin:{r['root_id']}", "root_id": r["root_id"], "correct": r["correct"]}
            for r in _compute_paired_twin_records(records["NB43-BF16"])
        ]
        res_x3 = paired_root_evalmath_audit(
            tw_t,
            tw_r,
            experiment_id="X3_nb43_nf4_vs_bf16_paired_twins",
            hypothesis="NB43 NF4 vs BF16 paired-twin discrimination (both twins correct per root)",
            planned_comparisons=total_planned,
            sealed_readout=(split_name == "confirm"),
        )
        raw_ps.append(float(res_x3["p_value_vs_teacher"] if res_x3["p_value_vs_teacher"] is not None else 1.0))
        em_rows.append(
            {
                "id": "X3_nb43_nf4_vs_bf16_paired_twins",
                "axis": "paired_discrimination",
                "label": "NB43 NF4 vs BF16 paired-twin discrimination",
                "treatment": "NB43-NF4",
                "reference": "NB43-BF16",
                "held_constant": "44v, workspace_compact, paired answerable/abstention twin roots",
                "scope": "paired_twin_roots",
                "evalmath_fsi01": res_x3,
            }
        )

    holm_ps = holm_adjust_pvalues(raw_ps)
    for row, hp in zip(em_rows, holm_ps, strict=True):
        row["p_holm_family"] = hp

    em_doc = {
        "schema": "cb21.evalmath_root_audit.v1",
        "evalmath_engine": EVALMATH_ENGINE,
        "split": split_name,
        "sealed_readout": split_name == "confirm",
        "planned_comparisons": len(em_rows),
        "contrasts": em_rows,
    }
    (out_dir / "evalmath_cb21_audit.json").write_text(json.dumps(em_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== CB 2.1 AUDIT COMPLETE ({split_name}, engine={EVALMATH_ENGINE}, {len(v21_receipts)} receipts valid) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["write_splits", "dev_cal", "confirm_panel", "gpu_all", "audit", "all"],
        required=True,
    )
    parser.add_argument("--split", default="confirm", choices=["dev", "confirm"])
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm IDs to run")
    args = parser.parse_args()
    arm_filter = set(args.arms) if args.arms else None

    if args.phase in ("write_splits", "all"):
        write_frozen_splits()
    if args.phase in ("dev_cal", "gpu_all", "all"):
        dev_set = arm_filter or {"NB43-BF16", "NB43-NF4", "Basil-1B-Loop4", "DG-Aleph-1B-Stage2"}
        _run_arms_for_split("dev", dev_set)
    if args.phase in ("confirm_panel", "gpu_all", "all"):
        _run_arms_for_split("confirm", arm_filter)
    if args.phase in ("audit", "all"):
        run_v21_audit(args.split)


if __name__ == "__main__":
    main()
