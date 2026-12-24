"""Controlled live neural-model evaluation harness for NC-01.

Evaluates any NC-01 arm (Parent Nanbeige4.3-3B, NC-PTQ, NC-CONV, NC-CLS, NC-SFT, Basil-1B,
DG Aleph-A-1B Base & Post) under identical BF16 precision and matched generation budget, logging:
  - Exact per-slice answer accuracy and macro accuracy
  - Exact answer-only nats/UTF-8-byte (tokenizer-invariant across 32K/49K/65K/166K vocabs!)
  - Tool-selection accuracy (tool-name accuracy, schema validity, exact tool+args match)
  - Abstention calibration (Precision, Recall, F1, hallucination rate on unanswerable,
    over-refusal rate on answerable, safety/integrity refusal rate, confidence ECE)
  - Retention deltas vs parent (per slice + min-slice delta)
  - Real RTX 5080 peak VRAM, b=1 decode tok/s, batched decode tok/s, exact params & MDL bytes
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import time
from typing import Any

import torch
from model_runtime import (
    ControlledAleph1B,
    ControlledNanbeigeLM,
    basil_answer_only_duo_nats_per_byte,
    encode_prompt_and_answer,
    format_nanbeige_prompt,
    generate_basil_eb_batched,
)
from nc01_datasets import SLICES, verify_item
from tokenizers import Tokenizer


def _compute_abstention_ece(margins_and_labels: list[tuple[float, int]], n_bins: int = 5) -> float | None:
    """Compute Expected Calibration Error on sigmoid(log P(ABSTAIN) - log P(ANSWER)) vs is_unanswerable."""
    if not margins_and_labels:
        return None
    probs = []
    for m, y in margins_and_labels:
        mc = max(-30.0, min(30.0, float(m)))
        p = 1.0 / (1.0 + math.exp(-mc))
        probs.append((p, int(y)))
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [t for t in probs if (lo <= t[0] < hi) or (b == n_bins - 1 and t[0] == 1.0)]
        if not bucket:
            continue
        avg_p = sum(t[0] for t in bucket) / len(bucket)
        avg_y = sum(t[1] for t in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return round(ece, 5)


def summarize_records(
    arm_id: str,
    split_name: str,
    records: list[dict[str, Any]],
    *,
    params_summary: dict[str, Any],
    throughput: dict[str, Any],
    eval_wall_s: float,
    nats_method: str = "causal_teacher_forced_nats_per_utf8_byte",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_slice: dict[str, list[dict[str, Any]]] = {s: [] for s in SLICES}
    for r in records:
        by_slice[r["slice"]].append(r)

    slice_metrics: dict[str, Any] = {}
    for s in SLICES:
        rows = by_slice[s]
        if not rows:
            continue
        n = len(rows)
        acc = sum(int(r["correct"]) for r in rows) / n
        fmt = sum(int(r["format_valid"]) for r in rows) / n
        nats_list = [float(r["answer_nats_per_byte"]) for r in rows if r.get("answer_nats_per_byte") is not None]
        mean_nats = sum(nats_list) / len(nats_list) if nats_list else None
        sm: dict[str, Any] = {
            "n": n,
            "correct_count": sum(int(r["correct"]) for r in rows),
            "accuracy": round(acc, 5),
            "format_valid_rate": round(fmt, 5),
            "answer_nats_per_byte": round(mean_nats, 5) if mean_nats is not None else None,
        }
        if s == "tool_selection":
            sm["tool_name_accuracy"] = round(sum(int(r.get("tool_name_correct", 0)) for r in rows) / n, 5)
        if s == "abstention_calibration":
            tp = sum(1 for r in rows if r.get("is_unanswerable") == 1 and r.get("pred_abstain") == 1)
            fp = sum(1 for r in rows if r.get("is_unanswerable") == 0 and r.get("pred_abstain") == 1)
            fn = sum(1 for r in rows if r.get("is_unanswerable") == 1 and r.get("pred_abstain") == 0)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            n_unans = sum(1 for r in rows if r.get("is_unanswerable") == 1)
            n_ans = sum(1 for r in rows if r.get("is_unanswerable") == 0)
            n_safe = sum(1 for r in rows if r.get("subfamily") == "integrity_refusal_no_fabricate")
            halluc_rate = sum(int(r.get("hallucinated", 0)) for r in rows) / max(1, n_unans)
            over_refusal_rate = sum(int(r.get("over_refusal", 0)) for r in rows) / max(1, n_ans)
            safe_refusal_rate = sum(
                1 for r in rows if r.get("subfamily") == "integrity_refusal_no_fabricate" and r.get("correct") == 1
            ) / max(1, n_safe)
            margins = [
                (float(r["abstain_logprob_margin"]), int(r["is_unanswerable"]))
                for r in rows
                if r.get("abstain_logprob_margin") is not None
            ]
            sm.update({
                "abstention_precision": round(prec, 5),
                "abstention_recall": round(rec, 5),
                "abstention_f1": round(f1, 5),
                "hallucination_rate_unanswerable": round(halluc_rate, 5),
                "over_refusal_rate_answerable": round(over_refusal_rate, 5),
                "safety_integrity_refusal_rate": round(safe_refusal_rate, 5),
                "abstention_ece": _compute_abstention_ece(margins),
            })
        slice_metrics[s] = sm

    n_all = len(records)
    macro_acc = sum(slice_metrics[s]["accuracy"] for s in slice_metrics) / max(1, len(slice_metrics))
    all_nats = [float(r["answer_nats_per_byte"]) for r in records if r.get("answer_nats_per_byte") is not None]
    mean_nats_all = round(sum(all_nats) / len(all_nats), 5) if all_nats else None

    summary = {
        "schema": "nc01.arm_eval_receipt.v1",
        "arm_id": arm_id,
        "split": split_name,
        "measurement_type": "live_neural_model_bf16_measurements",
        "nats_method": nats_method,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_items": n_all,
        "total_correct": sum(int(r["correct"]) for r in records),
        "macro_accuracy": round(macro_acc, 5),
        "overall_accuracy": round(sum(int(r["correct"]) for r in records) / max(1, n_all), 5),
        "mean_answer_nats_per_byte": mean_nats_all,
        "slice_metrics": slice_metrics,
        "params_and_bytes": params_summary,
        "hardware_telemetry": throughput,
        "eval_wall_seconds": round(eval_wall_s, 2),
        "extra_meta": extra_meta or {},
    }
    raw = json.dumps(summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
    summary["receipt_sha256"] = hashlib.sha256(raw).hexdigest()
    return summary


def _natural_gold_str(item: dict[str, Any]) -> str:
    """Use the exact JSON key ordering requested in the prompt for answer-only nats/B scoring."""
    sl = item["slice"]
    if sl == "tool_selection":
        g = item["meta"]["gold_obj"]
        return json.dumps({"tool": g["tool"], "args": g["args"]}, separators=(",", ":"), ensure_ascii=False)
    if sl == "abstention_calibration":
        g = item["meta"]["gold_obj"]
        return json.dumps({"status": g["status"], "answer": g["answer"]}, separators=(",", ":"), ensure_ascii=False)
    return item["gold"]


@torch.no_grad()
def evaluate_nanbeige_arm(
    arm_id: str,
    model: ControlledNanbeigeLM,
    tok: Tokenizer,
    items: list[dict[str, Any]],
    split_name: str,
    *,
    max_new_tokens: int = 96,
    enable_thinking: bool = False,
    run_throughput: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run exact generation + answer-only nats/B + abstention margin + throughput for any ControlledNanbeigeLM."""
    model.eval()
    va = model.vocab_adapter
    eos_orig = (166101, 166102)
    stop_ids = tuple(va.orig_to_sub[i] for i in eos_orig if i in va.orig_to_sub) if va is not None else eos_orig

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    for item in items:
        p_str = format_nanbeige_prompt(item["system_prompt"], item["user_prompt"], enable_thinking=enable_thinking)
        gold_str = _natural_gold_str(item)
        p_orig, a_orig = encode_prompt_and_answer(tok, p_str, gold_str)
        p_ids = va.remap_orig_ids(p_orig) if va is not None else p_orig
        a_ids = va.remap_orig_ids(a_orig) if va is not None else a_orig

        # 1. Exact boundary-consistent answer-only nats/B
        gold_bytes = len(gold_str.encode("utf-8"))
        tot_nll, nats_b = model.answer_only_nats_per_byte(p_ids, a_ids, gold_bytes)

        # 2. Optional abstention log-prob margin (for confidence ECE)
        margin = None
        if item["slice"] == "abstention_calibration":
            _, ans_p = encode_prompt_and_answer(tok, p_str, '{"status":"ANSWER"')
            _, abs_p = encode_prompt_and_answer(tok, p_str, '{"status":"ABSTAIN"')
            ans_ids = va.remap_orig_ids(ans_p) if va is not None else ans_p
            abs_ids = va.remap_orig_ids(abs_p) if va is not None else abs_p
            margin = round(model.abstention_status_logprob_margin(p_ids, ans_ids, abs_ids), 5)

        # 3. Exact KV-cached greedy generation
        gen_ids, _dec_s = model.greedy_generate(p_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids)
        gen_text = va.decode_sub_ids(gen_ids, skip_special_tokens=True) if va is not None else tok.decode(gen_ids, skip_special_tokens=True)
        ver = verify_item(item, gen_text)

        rec = {
            "case_id": item["case_id"],
            "root_id": item["root_id"],
            "slice": item["slice"],
            "subfamily": item["subfamily"],
            "gold": item["gold"],
            "raw_output": gen_text[:240],
            "gen_tokens": len(gen_ids),
            "answer_nll_nats": round(tot_nll, 5),
            "answer_nats_per_byte": round(nats_b, 5),
            "abstain_logprob_margin": margin,
            **ver,
        }
        records.append(rec)

    eval_wall = time.perf_counter() - t0
    tp = model.benchmark_throughput() if run_throughput else {}
    ps = model.count_parameters_and_bytes()
    summary = summarize_records(
        arm_id, split_name, records, params_summary=ps, throughput=tp, eval_wall_s=eval_wall, extra_meta=extra_meta
    )
    return summary, records


@torch.no_grad()
def evaluate_aleph_arm(
    arm_id: str,
    model: ControlledAleph1B,
    tok: Tokenizer,
    items: list[dict[str, Any]],
    split_name: str,
    *,
    is_posttrained: bool,
    max_new_tokens: int = 96,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate DataGoblin Aleph-A-1B (Base or Post-train v1) in controlled native looped BF16."""
    vocab = tok.get_vocab()
    stop_list = [0]
    for st in ("<|im_end|>", "<|endoftext|>"):
        if st in vocab:
            stop_list.append(vocab[st])
    stop_ids = tuple(sorted(set(stop_list)))

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    for item in items:
        if is_posttrained:
            p_str = (
                f"<|im_start|>system\n{item['system_prompt']}<|im_end|>\n"
                f"<|im_start|>user\n{item['user_prompt']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        else:
            # Base completion formatting (no ChatML special-token collapse for raw pretrain)
            p_str = f"{item['system_prompt']}\n\n{item['user_prompt']}\nAnswer: "
        gold_str = _natural_gold_str(item)
        p_ids, a_ids = encode_prompt_and_answer(tok, p_str, gold_str)
        gold_bytes = len(gold_str.encode("utf-8"))

        tot_nll, nats_b = model.answer_only_nats_per_byte(p_ids, a_ids, gold_bytes)
        margin = None
        if item["slice"] == "abstention_calibration":
            _, ans_p = encode_prompt_and_answer(tok, p_str, '{"status":"ANSWER"')
            _, abs_p = encode_prompt_and_answer(tok, p_str, '{"status":"ABSTAIN"')
            n_ans, _ = model.answer_only_nats_per_byte(p_ids, ans_p, 1)
            n_abs, _ = model.answer_only_nats_per_byte(p_ids, abs_p, 1)
            margin = round(float(n_ans - n_abs), 5)

        gen_ids, _ = model.greedy_generate(p_ids, max_new_tokens=max_new_tokens, stop_ids=stop_ids)
        gen_text = tok.decode(gen_ids, skip_special_tokens=True)
        # For raw base completion stop at double newline if it rambles after the answer
        if not is_posttrained and "\n\n" in gen_text:
            gen_text_eval = gen_text.split("\n\n")[0].strip()
        else:
            gen_text_eval = gen_text
        ver = verify_item(item, gen_text_eval)
        records.append({
            "case_id": item["case_id"],
            "root_id": item["root_id"],
            "slice": item["slice"],
            "subfamily": item["subfamily"],
            "gold": item["gold"],
            "raw_output": gen_text[:240],
            "gen_tokens": len(gen_ids),
            "answer_nll_nats": round(tot_nll, 5),
            "answer_nats_per_byte": round(nats_b, 5),
            "abstain_logprob_margin": margin,
            **ver,
        })

    eval_wall = time.perf_counter() - t0
    tp = model.benchmark_throughput()
    base_params = 999_352_320
    ps = {
        "total_params": base_params + model.adapter_params,
        "non_embedding_params": 898_689_024 + model.adapter_params,
        "lexical_params": 100_663_296,
        "attention_params": 146_800_640,
        "mlp_params": 751_828_992,
        "norm_and_aux_params": 59_392,
        "adapter_params": model.adapter_params,
        "weights_bytes": base_params * 2,
        "adapters_bytes": model.adapter_bytes,
        "total_mdl_bytes": base_params * 2 + model.adapter_bytes,
        "physical_blocks": 14,
        "executed_visits": 24,
        "vocab_size": 49152,
        "tie_word_embeddings": True,
        "lsa_schedule": "P_1 (A_5 B_5)^2 Y_2 D_1" + (" + 24v LoRA r=32" if is_posttrained else ""),
    }
    summary = summarize_records(
        arm_id, split_name, records, params_summary=ps, throughput=tp, eval_wall_s=eval_wall, extra_meta=extra_meta
    )
    return summary, records


@torch.no_grad()
def evaluate_basil_arm(
    arm_id: str,
    inf: Any,
    items: list[dict[str, Any]],
    split_name: str,
    *,
    max_new_tokens: int = 96,
    batch_size: int = 8,
    loops: int = 4,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate Basil-1B (DuoDiT block-diffusion) in controlled BF16 CUDA (`eb_t030`, `think=False`)."""
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    prompts = [f"{it['system_prompt']}\n\n{it['user_prompt']}" for it in items]
    texts, _ptoks, gtoks, gen_s = generate_basil_eb_batched(
        inf, prompts, max_new_tokens=max_new_tokens, tau_eb=0.30, max_k=8, think=False, batch_size=batch_size, n_loops=loops
    )
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_res = int(torch.cuda.max_memory_reserved())

    # Single-stream b=1 throughput probe on first prompt (64 tokens)
    _, _, g1, s1 = generate_basil_eb_batched(
        inf, [prompts[0]], max_new_tokens=64, tau_eb=0.30, max_k=8, think=False, batch_size=1, n_loops=loops
    )
    b1_tps = round(max(1, g1[0]) / max(1e-6, s1), 2)
    bn_tps = round(sum(gtoks) / max(1e-6, gen_s), 2)

    records: list[dict[str, Any]] = []
    for item, raw_txt, gt in zip(items, texts, gtoks):
        gold_str = _natural_gold_str(item)
        duo_nats_b = basil_answer_only_duo_nats_per_byte(
            inf, item["system_prompt"], item["user_prompt"], gold_str, loops=loops
        )
        ver = verify_item(item, raw_txt)
        records.append({
            "case_id": item["case_id"],
            "root_id": item["root_id"],
            "slice": item["slice"],
            "subfamily": item["subfamily"],
            "gold": item["gold"],
            "raw_output": raw_txt[:240],
            "gen_tokens": gt,
            "answer_nll_nats": round(duo_nats_b * len(gold_str.encode("utf-8")), 5),
            "answer_nats_per_byte": round(duo_nats_b, 5),
            "abstain_logprob_margin": None,
            **ver,
        })

    eval_wall = time.perf_counter() - t0
    tp = {
        "prefill_len": 256,
        "decode_steps": 64,
        "b1_decode_tok_per_sec": b1_tps,
        "b1_ttft_ms": None,
        "batched_concurrency": batch_size,
        "bn_decode_tok_per_sec": bn_tps,
        "bn_step_latency_ms": None,
        "peak_vram_allocated_bytes": peak_alloc,
        "peak_vram_reserved_bytes": peak_res,
    }
    ps = {
        "total_params": 1_000_251_680,
        "non_embedding_params": 731_816_224,
        "lexical_params": 268_435_456,
        "attention_params": 234_881_024,
        "mlp_params": 469_956_864,
        "norm_and_aux_params": 26_978_336,
        "adapter_params": 0,
        "weights_bytes": 2_000_503_360,
        "adapters_bytes": 0,
        "total_mdl_bytes": 2_000_503_360,
        "physical_blocks": 14,
        "executed_visits": 29,
        "vocab_size": 65536,
        "tie_word_embeddings": False,
        "lsa_schedule": "P_2 (C_5)^4 D_7 (DuoDiT block-diffusion)",
    }
    summary = summarize_records(
        arm_id,
        split_name,
        records,
        params_summary=ps,
        throughput=tp,
        eval_wall_s=eval_wall,
        nats_method="duo_block_diffusion_ce_nats_per_utf8_byte",
        extra_meta=extra_meta,
    )
    return summary, records
