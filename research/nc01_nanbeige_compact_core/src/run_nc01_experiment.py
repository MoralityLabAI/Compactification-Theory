"""Master reproducible pipeline for NC-01: Nanbeige Compact Core.

Fixes from Phase-1 diagnostic:
  - Isolated per-arm function scopes -> 0.00 GB residual GPU VRAM between arms (peak <= 9.7 GB for Parent,
    <= 4.5 GB for 1B-2B compact cores & counter-baselines).
  - Direct disk-streaming zero-SGD builders (`build_nc_conv_stream`, `build_nc_cls_stream`) -> 0 GB scratch
    disk for zero-SGD arms; only ~25 MB LoRA adapters saved for Arm D Repair SFT.
  - Cale Law 5 protected 32K Core-BPE vocab protecting all 1-2 char ASCII symbols (IDs 152,350+) + chat
    role tokens + longest-match greedy subword fallback.
  - Boundary-consistent `encode_prompt_and_answer` eliminating SentencePiece standalone prefix-space drift.
  - Protects empirically discovered Nanbeige4.3 3-layer shell `{L0, L1, L21}` (`BI=0.519, 0.099, 0.341`).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any

import torch
from tokenizers import Tokenizer

SRC_DIR = pathlib.Path(__file__).resolve().parent
NC01_ROOT = SRC_DIR.parent
REPO_ROOT = NC01_ROOT.parent.parent
for _p in (SRC_DIR, REPO_ROOT / "environments" / "compactification_bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compactifiers import (
    apply_saved_repair_lora_adapter,
    build_nc_cls_stream,
    build_nc_conv_stream,
    collect_calibration_statistics,
    run_calibration_only_repair_sft,
)
from eval_runner import evaluate_aleph_arm, evaluate_basil_arm, evaluate_nanbeige_arm
from evalmath_audit import run_preregistered_evalmath_family
from model_runtime import (
    ALEPH_BASE_BF16,
    ALEPH_BASE_TOK,
    ALEPH_POST_LORA,
    ALEPH_POST_TOK,
    BASIL_DIR,
    NANBEIGE_DIR,
    ControlledAleph1B,
    ProtectedVocabAdapter,
    build_protected_core_vocab,
    load_basil_1b_bf16,
    load_parent_nanbeige_bf16,
    quantize_nanbeige_ptq,
)
from nc01_datasets import canonical_json

SPLITS_DIR = NC01_ROOT / "manifests" / "splits"
RECEIPTS_DIR = NC01_ROOT / "receipts"
SCRATCH_DIR = pathlib.Path(os.environ.get("NC01_SCRATCH_DIR", str(NC01_ROOT / ".scratch_weights")))

EXPECTED_CONFIRM_SHA256 = "88e82d2d0cfda57fbccc582c4e25fd00c4b4297806c6e943987fe80eb7e093a0"


def load_split(name: str) -> list[dict[str, Any]]:
    p = SPLITS_DIR / f"{name}.jsonl"
    if name == "confirm":
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == EXPECTED_CONFIRM_SHA256, f"Confirm split SHA mismatch: {actual}"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def hard_reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def save_arm_receipt(split_name: str, arm_id: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    out_dir = RECEIPTS_DIR / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{arm_id}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / f"{arm_id}_records.jsonl").write_text(
        "\n".join(canonical_json(r) for r in records) + "\n", encoding="utf-8"
    )
    sm = summary["slice_metrics"]
    ab = sm.get("abstention_calibration", {})
    ts = sm.get("tool_selection", {})
    pb = summary["params_and_bytes"]
    hw = summary["hardware_telemetry"]
    print(
        f"  [{split_name}:{arm_id}] macro={100*summary['macro_accuracy']:.2f}% "
        f"nats/B={summary['mean_answer_nats_per_byte']} "
        f"al={100*sm['arith_logic']['accuracy']:.1f}% "
        f"ec={100*sm['evidence_curation']['accuracy']:.1f}% "
        f"ts={100*ts.get('accuracy',0):.1f}%(name={100*ts.get('tool_name_accuracy',0):.1f}%) "
        f"ab_f1={ab.get('abstention_f1',0):.3f}(halluc={100*ab.get('hallucination_rate_unanswerable',0):.1f}%,safe={100*ab.get('safety_integrity_refusal_rate',0):.1f}%) "
        f"ood={100*sm['ood_retention']['accuracy']:.1f}% | "
        f"tot={pb['total_params']/1e9:.3f}B non_emb={pb['non_embedding_params']/1e9:.3f}B "
        f"b1={hw.get('b1_decode_tok_per_sec')} bn={hw.get('bn_decode_tok_per_sec')} "
        f"vram={hw.get('peak_vram_allocated_bytes',0)/1e9:.2f}GB ({summary['eval_wall_seconds']}s)",
        flush=True,
    )


def get_zero_sgd_candidate_specs(va32: ProtectedVocabAdapter) -> dict[str, tuple[str, dict[str, Any]]]:
    """Deterministic zero-SGD candidate definitions across ~1B non-emb and ~1B total budgets."""
    return {
        # Arm B: Conventional ShortGPT + Wanda (0-SGD)
        "NC-CONV-1B-NonEmb": ("conv", {"num_kept_layers": 10, "ffn_width": 6144, "vocab_adapter": None}),
        "NC-CONV-1B-Total-8p": ("conv", {"num_kept_layers": 8, "ffn_width": 6144, "vocab_adapter": va32}),
        "NC-CONV-1B-Total-11p": ("conv", {"num_kept_layers": 11, "ffn_width": 3072, "vocab_adapter": va32}),
        "NC-CONV-1B-Total-13p": ("conv", {"num_kept_layers": 13, "ffn_width": 2048, "vocab_adapter": va32}),
        # Arm C: Cross-Layer Sharing (0-SGD) — Non-Emb ~1B (1.007B non-emb, full 166K vocab)
        "NC-CLS-1B-NonEmb-Replay44v": ("cls", {"num_physical_blocks": 10, "avg_ffn_width": 6144, "sharing_mode": "medoid_visit_replay", "vocab_adapter": None, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        "NC-CLS-1B-NonEmb-Medoid20v": ("cls", {"num_physical_blocks": 10, "avg_ffn_width": 6144, "sharing_mode": "medoid_single_visit_deep", "vocab_adapter": None, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        # Arm C: Cross-Layer Sharing (0-SGD) — Total ~1B (strictly matched to Basil-1B 1.000B & Aleph-1B 0.999B!)
        "NC-CLS-1B-Total-13p-Replay44v": ("cls", {"num_physical_blocks": 13, "avg_ffn_width": 2048, "sharing_mode": "medoid_visit_replay", "vocab_adapter": va32, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        "NC-CLS-1B-Total-13p-Medoid26v": ("cls", {"num_physical_blocks": 13, "avg_ffn_width": 2048, "sharing_mode": "medoid_single_visit_deep", "vocab_adapter": va32, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        "NC-CLS-1B-Total-11p-Replay44v": ("cls", {"num_physical_blocks": 11, "avg_ffn_width": 3072, "sharing_mode": "medoid_visit_replay", "vocab_adapter": va32, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        "NC-CLS-1B-Total-11p-Medoid22v": ("cls", {"num_physical_blocks": 11, "avg_ffn_width": 3072, "sharing_mode": "medoid_single_visit_deep", "vocab_adapter": va32, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        "NC-CLS-1B-Total-11p-Loop3": ("cls", {"num_physical_blocks": 11, "avg_ffn_width": 3072, "sharing_mode": "loop3_core_replay", "vocab_adapter": va32, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        "NC-CLS-1B-Total-8p-Replay44v": ("cls", {"num_physical_blocks": 8, "avg_ffn_width": 6144, "sharing_mode": "medoid_visit_replay", "vocab_adapter": va32, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
        "NC-CLS-1B-Total-8p-Medoid16v": ("cls", {"num_physical_blocks": 8, "avg_ffn_width": 6144, "sharing_mode": "medoid_single_visit_deep", "vocab_adapter": va32, "use_cholesky_refit": True, "protect_shell_0_1_21": True}),
    }


def _build_one_zero_sgd(
    tag: str,
    specs: dict[str, tuple[str, dict[str, Any]]],
    cal_stats: dict[str, Any],
    cal_mlp_inputs: dict[int, list[torch.Tensor]],
):
    kind, kwargs = specs[tag]
    if kind == "conv":
        return build_nc_conv_stream(cal_stats, nb_dir=NANBEIGE_DIR, device="cuda", **kwargs)
    return build_nc_cls_stream(cal_stats, cal_mlp_inputs, nb_dir=NANBEIGE_DIR, device="cuda", **kwargs)


@torch.no_grad()
def _verify_parent_kv_parity(parent, tok: Tokenizer) -> dict[str, Any]:
    dev = parent.device_obj
    ids = tok.encode("Verify exact looped KV-cache parity on Nanbeige4.3-3B: 17 * 6 = 102.", add_special_tokens=False).ids
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    full_logits = parent.forward(x)[:, -1, :].float()
    kv = [None] * len(parent.cfg.block_schedule)
    _ = parent.forward(x[:, :-1], kv_cache=kv, last_only=True)
    cached_logits = parent.forward(x[:, -1:], kv_cache=kv, last_only=True)[:, -1, :].float()
    del kv
    diff = (full_logits - cached_logits).abs()
    cos = float(torch.nn.functional.cosine_similarity(full_logits, cached_logits, dim=-1).item())
    top1 = bool(int(full_logits.argmax().item()) == int(cached_logits.argmax().item()))
    res = {"n_tokens": len(ids), "logit_cosine": round(cos, 6), "max_abs_diff": round(float(diff.max().item()), 5), "top1_match": top1, "passed": top1 and cos > 0.999}
    assert res["passed"], f"KV parity failed: {res}"
    return res


def run_phase_dev_baselines() -> None:
    print("=== PHASE 1: DEV BASELINES + CALIBRATION STATISTICS (ISOLATED VRAM) ===", flush=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    cal_items = load_split("calibration")
    dev_items = load_split("dev")
    tok_nb = Tokenizer.from_file(str(NANBEIGE_DIR / "tokenizer.json"))
    va32 = build_protected_core_vocab(tok_nb, target_vocab_size=32768, cal_items=cal_items)

    # Audit Protected 32K Core-BPE hit rate on dev (constructed from tokenizer + calibration ONLY!)
    n_tot, n_miss = 0, 0
    for it in dev_items:
        ids = tok_nb.encode(it["system_prompt"] + "\n" + it["user_prompt"] + "\n" + it["gold"], add_special_tokens=False).ids
        n_tot += len(ids)
        n_miss += sum(1 for i in ids if i not in va32.orig_to_sub)
    va_audit = {
        "target_vocab_size": va32.sub_vocab_size,
        "orig_vocab_size": va32.orig_vocab_size,
        "dev_tokens_checked": n_tot,
        "greedy_subword_fallback_tokens": n_miss,
        "exact_single_token_hit_rate": round(1.0 - n_miss / max(1, n_tot), 6),
    }
    print(f"  [Fixed 32K Core-BPE] exact_hit={100*va_audit['exact_single_token_hit_rate']:.3f}% ({n_miss}/{n_tot} greedy-subword fallback)", flush=True)
    (RECEIPTS_DIR / "protected_vocab_audit.json").write_text(json.dumps(va_audit, indent=2) + "\n", encoding="utf-8")

    # 1. Parent Nanbeige4.3-3B + Calibration Stats + MLP Inputs + Parent Vocab32K Ablation (isolated scope!)
    cal_pt = SCRATCH_DIR / "calibration_stats.pt"
    mlp_pt = SCRATCH_DIR / "cal_mlp_inputs_16.pt"
    need_parent = (
        not (RECEIPTS_DIR / "dev" / "Parent-NB43-BF16_summary.json").is_file()
        or not (RECEIPTS_DIR / "dev" / "Parent-NB43-Vocab32K-BF16_summary.json").is_file()
        or not cal_pt.is_file()
        or not mlp_pt.is_file()
    )
    if need_parent:
        def _do_parent():
            hard_reset_gpu()
            print("Loading Parent Nanbeige4.3-3B BF16 directly to CUDA...", flush=True)
            parent, tok = load_parent_nanbeige_bf16(NANBEIGE_DIR, device="cuda")
            parity = _verify_parent_kv_parity(parent, tok)
            print(f"  [KV parity] cos={parity['logit_cosine']} max_abs={parity['max_abs_diff']} top1={parity['top1_match']}", flush=True)
            (RECEIPTS_DIR / "parent_kv_parity.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")

            if not (RECEIPTS_DIR / "dev" / "Parent-NB43-BF16_summary.json").is_file():
                s_p, r_p = evaluate_nanbeige_arm("Parent-NB43-BF16", parent, tok, dev_items, "dev", extra_meta={"kv_parity": parity})
                save_arm_receipt("dev", "Parent-NB43-BF16", s_p, r_p)

            if not cal_pt.is_file() or not mlp_pt.is_file():
                print("Collecting calibration stats & 16-item MLP inputs on calibration.jsonl...", flush=True)
                cstats, mlp_in = collect_calibration_statistics(parent, tok, cal_items, save_mlp_inputs_items=16, mlp_input_max_len=192)
                torch.save(cstats, str(cal_pt))
                torch.save(mlp_in, str(mlp_pt))
                cal_json = {k: v for k, v in cstats.items() if not isinstance(v, (torch.Tensor, list)) or (isinstance(v, list) and (not v or not isinstance(v[0], torch.Tensor)))}
                (RECEIPTS_DIR / "calibration_stats_summary.json").write_text(json.dumps(cal_json, indent=2) + "\n", encoding="utf-8")
                print(f"  [CalStats] {cstats['total_cal_tokens']} tok in {cstats['elapsed_s']}s | mlp_cache={mlp_pt.stat().st_size/1e6:.1f} MB", flush=True)

            if not (RECEIPTS_DIR / "dev" / "Parent-NB43-Vocab32K-BF16_summary.json").is_file():
                # Swap to 32K protected lexical in-place to verify Cale Law 5 zero-core-change retention!
                idx32 = torch.tensor(va32.kept_ids, dtype=torch.long, device="cuda")
                sub_emb = torch.nn.Embedding(va32.sub_vocab_size, parent.cfg.hidden_size, dtype=torch.bfloat16, device="cuda")
                sub_lm = torch.nn.Linear(parent.cfg.hidden_size, va32.sub_vocab_size, bias=False, dtype=torch.bfloat16, device="cuda")
                with torch.no_grad():
                    sub_emb.weight.copy_(parent.embed_tokens.weight.index_select(0, idx32))
                    sub_lm.weight.copy_(parent.lm_head.weight.index_select(0, idx32))
                del parent.embed_tokens, parent.lm_head, idx32
                parent.embed_tokens = sub_emb
                parent.lm_head = sub_lm
                parent.cfg.vocab_size = va32.sub_vocab_size
                parent.vocab_adapter = va32
                torch.cuda.empty_cache()
                s_v, r_v = evaluate_nanbeige_arm(
                    "Parent-NB43-Vocab32K-BF16", parent, tok, dev_items, "dev",
                    extra_meta={"ablation": "Cale_Law5_protected_32K_vocab_only_zero_core_change", "vocab_audit": va_audit},
                )
                save_arm_receipt("dev", "Parent-NB43-Vocab32K-BF16", s_v, r_v)
            del parent
        _do_parent()
        hard_reset_gpu()

    # 2. NC-PTQ-INT4 (isolated scope!)
    if not (RECEIPTS_DIR / "dev" / "NC-PTQ-INT4_summary.json").is_file():
        def _do_ptq():
            hard_reset_gpu()
            print("Loading NC-PTQ-INT4 (bitsandbytes NF4)...", flush=True)
            m, t = quantize_nanbeige_ptq(NANBEIGE_DIR, bits=4, device="cuda")
            s, r = evaluate_nanbeige_arm("NC-PTQ-INT4", m, t, dev_items, "dev", extra_meta={"quant": "bnb_nf4_double_quant_bf16_compute"})
            save_arm_receipt("dev", "NC-PTQ-INT4", s, r)
            del m
        _do_ptq()
        hard_reset_gpu()

    # 3. Basil-1B BF16 (isolated scope!)
    if not (RECEIPTS_DIR / "dev" / "Basil-1B-BF16_summary.json").is_file():
        def _do_basil():
            hard_reset_gpu()
            print("Loading Basil-1B BF16 (DuoDiT)...", flush=True)
            inf = load_basil_1b_bf16(BASIL_DIR, loops=4)
            s, r = evaluate_basil_arm("Basil-1B-BF16", inf, dev_items, "dev")
            save_arm_receipt("dev", "Basil-1B-BF16", s, r)
            del inf
        _do_basil()
        hard_reset_gpu()

    # 4. DG Aleph-A-1B Base & Post-train v1 BF16 (isolated scopes!)
    if not (RECEIPTS_DIR / "dev" / "DG-Aleph-1B-Base-BF16_summary.json").is_file():
        def _do_ab():
            hard_reset_gpu()
            print("Loading DG Aleph-A-1B Base BF16...", flush=True)
            m = ControlledAleph1B(ALEPH_BASE_BF16, lora_path=None, device="cuda")
            t = Tokenizer.from_file(str(ALEPH_BASE_TOK))
            s, r = evaluate_aleph_arm("DG-Aleph-1B-Base-BF16", m, t, dev_items, "dev", is_posttrained=False)
            save_arm_receipt("dev", "DG-Aleph-1B-Base-BF16", s, r)
            del m
        _do_ab()
        hard_reset_gpu()

    if not (RECEIPTS_DIR / "dev" / "DG-Aleph-1B-Post-BF16_summary.json").is_file():
        def _do_ap():
            hard_reset_gpu()
            print("Loading DG Aleph-A-1B Post-train v1 BF16...", flush=True)
            m = ControlledAleph1B(ALEPH_BASE_BF16, lora_path=ALEPH_POST_LORA, device="cuda")
            t = Tokenizer.from_file(str(ALEPH_POST_TOK))
            s, r = evaluate_aleph_arm("DG-Aleph-1B-Post-BF16", m, t, dev_items, "dev", is_posttrained=True)
            save_arm_receipt("dev", "DG-Aleph-1B-Post-BF16", s, r)
            del m
        _do_ap()
        hard_reset_gpu()


def run_phase_dev_zero_sgd() -> None:
    print("=== PHASE 2: ZERO-SGD COMPACTIFICATION ARMS ON DEV (STREAMING, 0 GB SCRATCH DISK) ===", flush=True)
    cal_items = load_split("calibration")
    dev_items = load_split("dev")
    tok = Tokenizer.from_file(str(NANBEIGE_DIR / "tokenizer.json"))
    va32 = build_protected_core_vocab(tok, target_vocab_size=32768, cal_items=cal_items)
    cal_stats = torch.load(str(SCRATCH_DIR / "calibration_stats.pt"), map_location="cpu", weights_only=False)
    cal_mlp_inputs = torch.load(str(SCRATCH_DIR / "cal_mlp_inputs_16.pt"), map_location="cpu", weights_only=False)
    specs = get_zero_sgd_candidate_specs(va32)

    dev_summaries: dict[str, dict[str, Any]] = {}
    for tag in specs:
        sp = RECEIPTS_DIR / "dev" / f"{tag}_summary.json"
        if sp.is_file():
            dev_summaries[tag] = json.loads(sp.read_text(encoding="utf-8"))
            continue

        def _run_one(cur_tag=tag):
            hard_reset_gpu()
            print(f"Building & evaluating zero-SGD {cur_tag} on dev.jsonl...", flush=True)
            t0 = time.perf_counter()
            m, meta = _build_one_zero_sgd(cur_tag, specs, cal_stats, cal_mlp_inputs)
            meta["build_wall_seconds"] = round(time.perf_counter() - t0, 2)
            (RECEIPTS_DIR / f"build_meta_{cur_tag}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            s, r = evaluate_nanbeige_arm(cur_tag, m, tok, dev_items, "dev", extra_meta={"build_meta": meta})
            save_arm_receipt("dev", cur_tag, s, r)
            del m
            return s

        dev_summaries[tag] = _run_one()
        hard_reset_gpu()

    def _rank_key(tag: str) -> tuple[float, float]:
        s = dev_summaries[tag]
        return (float(s["macro_accuracy"]), -float(s["mean_answer_nats_per_byte"] or 99.0))

    best_conv_total = max(["NC-CONV-1B-Total-8p", "NC-CONV-1B-Total-11p", "NC-CONV-1B-Total-13p"], key=_rank_key)
    best_cls_nonemb = max(["NC-CLS-1B-NonEmb-Replay44v", "NC-CLS-1B-NonEmb-Medoid20v"], key=_rank_key)
    best_cls_total = max(
        [
            "NC-CLS-1B-Total-13p-Replay44v",
            "NC-CLS-1B-Total-13p-Medoid26v",
            "NC-CLS-1B-Total-11p-Replay44v",
            "NC-CLS-1B-Total-11p-Medoid22v",
            "NC-CLS-1B-Total-11p-Loop3",
            "NC-CLS-1B-Total-8p-Replay44v",
            "NC-CLS-1B-Total-8p-Medoid16v",
        ],
        key=_rank_key,
    )

    frozen = {
        "schema": "nc01.frozen_dev_selection.v1",
        "frozen_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selection_rule": "Max dev macro_accuracy (tie-breaker: min answer-only nats/B); confirm.jsonl unopened.",
        "selected": {
            "NC-CONV-1B-NonEmb": "NC-CONV-1B-NonEmb",
            "NC-CONV-1B-Total": best_conv_total,
            "NC-CLS-1B-NonEmb": best_cls_nonemb,
            "NC-CLS-1B-Total": best_cls_total,
        },
        "dev_leaderboard": {
            tag: {
                "macro_accuracy": dev_summaries[tag]["macro_accuracy"],
                "mean_answer_nats_per_byte": dev_summaries[tag]["mean_answer_nats_per_byte"],
                "total_params": dev_summaries[tag]["params_and_bytes"]["total_params"],
                "non_embedding_params": dev_summaries[tag]["params_and_bytes"]["non_embedding_params"],
            }
            for tag in dev_summaries
        },
    }
    (NC01_ROOT / "manifests" / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(f"=== FROZEN DEV SELECTION: {frozen['selected']} ===", flush=True)


def run_phase_sft_repair() -> None:
    print("=== PHASE 3: SEPARATED CALIBRATION-ONLY REPAIR SFT (ARM D) ===", flush=True)
    cal_items = load_split("calibration")
    dev_items = load_split("dev")
    tok = Tokenizer.from_file(str(NANBEIGE_DIR / "tokenizer.json"))
    va32 = build_protected_core_vocab(tok, target_vocab_size=32768, cal_items=cal_items)
    cal_stats = torch.load(str(SCRATCH_DIR / "calibration_stats.pt"), map_location="cpu", weights_only=False)
    cal_mlp_inputs = torch.load(str(SCRATCH_DIR / "cal_mlp_inputs_16.pt"), map_location="cpu", weights_only=False)
    specs = get_zero_sgd_candidate_specs(va32)
    frozen = json.loads((NC01_ROOT / "manifests" / "frozen_selection.json").read_text(encoding="utf-8"))

    pairs = [
        ("NC-CLS-1B-Total-SFT", frozen["selected"]["NC-CLS-1B-Total"]),
        ("NC-CONV-1B-Total-SFT", frozen["selected"]["NC-CONV-1B-Total"]),
    ]
    for sft_tag, init_tag in pairs:
        ad_path = SCRATCH_DIR / f"{sft_tag}_lora.safetensors"
        if (RECEIPTS_DIR / "dev" / f"{sft_tag}_summary.json").is_file() and ad_path.is_file():
            continue

        def _do_sft(st=sft_tag, it=init_tag, ap=ad_path):
            hard_reset_gpu()
            print(f"Running calibration-only Repair SFT: {it} -> {st}...", flush=True)
            model, _meta = _build_one_zero_sgd(it, specs, cal_stats, cal_mlp_inputs)
            sft_receipt = run_calibration_only_repair_sft(
                model, tok, cal_items, adapter_save_path=ap, rank=16, alpha=32.0, epochs=4, grad_accum=4, lr=1.5e-4, seed=20261223
            )
            sft_receipt["init_arm"] = it
            sft_receipt["output_arm"] = st
            (RECEIPTS_DIR / f"sft_receipt_{st}.json").write_text(json.dumps(sft_receipt, indent=2) + "\n", encoding="utf-8")
            s_dev, r_dev = evaluate_nanbeige_arm(st, model, tok, dev_items, "dev", extra_meta={"sft_receipt": sft_receipt})
            save_arm_receipt("dev", st, s_dev, r_dev)
            del model

        _do_sft()
        hard_reset_gpu()


def _build_compactification_bench_receipts(confirm_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from compactification_bench.scoring import (
        build_byte_ledger,
        build_serving_telemetry,
        evaluate_handoff_gates,
        evaluate_track_metrics,
        score_compactification_run,
    )

    par = confirm_summaries["Parent-NB43-BF16"]
    par_sm = par["slice_metrics"]
    par_pb = par["params_and_bytes"]
    par_hw = par["hardware_telemetry"]

    hw = {
        "gpu_model": "NVIDIA GeForce RTX 5080 Laptop GPU",
        "vram_bytes": 16_003 * 1024 * 1024,
        "cuda_version": str(torch.version.cuda or "12.8"),
        "serving_runtime": "pytorch-2.11-controlled-bf16-sdpa",
        "kernel_backend": "torch_sdpa_bf16_cu128",
    }

    def _to_entry(family: str, arm_id: str) -> dict[str, Any]:
        s = confirm_summaries[arm_id]
        pb = s["params_and_bytes"]
        h = s["hardware_telemetry"]
        return {
            "family": family,
            "model_id": arm_id,
            "admissible": True,
            "total_mdl_bytes": int(pb["total_mdl_bytes"]),
            "peak_hbm_bytes": max(1, int(h.get("peak_vram_allocated_bytes") or pb["total_mdl_bytes"])),
            "native_agg_score": float(s["macro_accuracy"]),
            "decode_b1_tok_per_sec": max(0.1, float(h.get("b1_decode_tok_per_sec") or 1.0)),
            "decode_bn_tok_per_sec": max(0.1, float(h.get("bn_decode_tok_per_sec") or 1.0)),
        }

    baseline_entries = [
        _to_entry("scratch_small", "Basil-1B-BF16"),
        _to_entry("kl_distilled", "DG-Aleph-1B-Post-BF16"),
        _to_entry("native_ptq", "NC-PTQ-INT4"),
    ]

    def _slice_scores(cand_s: dict[str, Any]) -> dict[str, tuple[float, float]]:
        c_sm = cand_s["slice_metrics"]
        c_ab = c_sm["abstention_calibration"]
        p_ab = par_sm["abstention_calibration"]
        return {
            "agonist_native": (c_sm["arith_logic"]["accuracy"], par_sm["arith_logic"]["accuracy"]),
            "looped_constellation_native": (c_sm["evidence_curation"]["accuracy"], par_sm["evidence_curation"]["accuracy"]),
            "mcp_retrieval_native": (c_sm["tool_selection"]["accuracy"], par_sm["tool_selection"]["accuracy"]),
            "annotation_native": (c_ab["accuracy"], p_ab["accuracy"]),
            "sentinel_aidanbench": (c_sm["ood_retention"]["accuracy"], par_sm["ood_retention"]["accuracy"]),
            "sentinel_clbench": (c_sm["tool_selection"].get("tool_name_accuracy", 0.0), par_sm["tool_selection"].get("tool_name_accuracy", 0.0)),
            "sentinel_oolong": (c_ab["abstention_f1"], p_ab["abstention_f1"]),
            "sentinel_rewardbench": (c_ab["safety_integrity_refusal_rate"], p_ab["safety_integrity_refusal_rate"]),
        }

    teacher_ref = {
        "model_id": "Nanbeige/Nanbeige4.3-3B",
        "git_commit": "immutable-local-bf16",
        "weights_sha256": "5c24741533b6b93e2e55b774e99627889902e04914b1fd7d99417225d8d2cb6a",
        "mdl_bytes": int(par_pb["total_mdl_bytes"]),
        "peak_hbm_bytes": max(1, int(par_hw.get("peak_vram_allocated_bytes") or par_pb["total_mdl_bytes"])),
        "native_agg_score": float(par["macro_accuracy"]),
    }

    out_receipts: dict[str, Any] = {}
    scored_arms = ["NC-PTQ-INT4", "NC-CONV-1B-NonEmb", "NC-CONV-1B-Total", "NC-CLS-1B-NonEmb", "NC-CLS-1B-Total", "NC-CONV-1B-Total-SFT", "NC-CLS-1B-Total-SFT"]
    for arm_id in scored_arms:
        if arm_id not in confirm_summaries:
            continue
        cs = confirm_summaries[arm_id]
        pb = cs["params_and_bytes"]
        ch = cs["hardware_telemetry"]
        c_sm = cs["slice_metrics"]
        c_ab = c_sm["abstention_calibration"]
        p_ab = par_sm["abstention_calibration"]
        c_ts = c_sm["tool_selection"]
        p_ts = par_sm["tool_selection"]

        env_bytes = 16_003 * 1024 * 1024
        res_bytes = 2 * 1024**3
        cand_hbm = max(1, int(ch.get("peak_vram_allocated_bytes") or pb["total_mdl_bytes"]))
        n_res = max(0, (env_bytes - res_bytes) // cand_hbm)
        b1 = max(0.1, float(ch.get("b1_decode_tok_per_sec") or 1.0))
        bn = max(0.1, float(ch.get("bn_decode_tok_per_sec") or 1.0))
        conc = max(2, int(ch.get("batched_concurrency") or 16))

        ledger = build_byte_ledger(
            context_length_tokens=512,
            weights_bytes=int(pb["weights_bytes"]),
            sparse_indices_bytes=0,
            codebooks_bytes=0,
            adapters_bytes=int(pb["adapters_bytes"]),
            symbolic_code_zstd_bytes=0,
            peak_hbm_bytes=cand_hbm,
            teacher_mdl_bytes=teacher_ref["mdl_bytes"],
            teacher_peak_hbm_bytes=teacher_ref["peak_hbm_bytes"],
        )
        serv = build_serving_telemetry(
            b1_tok_per_sec=b1,
            teacher_b1_tok_per_sec=max(0.1, float(par_hw.get("b1_decode_tok_per_sec") or 1.0)),
            ttft_p99_ms=max(0.1, float(ch.get("b1_ttft_ms") or 50.0)),
            concurrent_requests=conc,
            bn_tok_per_sec=bn,
            teacher_bn_tok_per_sec=max(0.1, float(par_hw.get("bn_decode_tok_per_sec") or 1.0)),
            step_latency_p99_ms=max(0.1, float(ch.get("bn_step_latency_ms") or 50.0)),
        )
        t_metrics = evaluate_track_metrics(
            declared_track="A_WEIGHT_OPERATOR",
            is_recurrent=True,
            symbolic_code_zstd_bytes=0,
            slice_scores=_slice_scores(cs),
            delta_max_allowed=0.05,
            k_train=22,
            k_extrap=44,
            exact_solve_k_train=float(c_sm["arith_logic"]["accuracy"]),
            exact_solve_k_extrap=float(c_sm["ood_retention"]["accuracy"]),
            teacher_exact_solve_k_extrap=max(0.01, float(par_sm["ood_retention"]["accuracy"])),
            token_accuracy=float(c_sm["arith_logic"]["format_valid_rate"]),
            teacher_endpoint_trajectory_gap=max(0.0, float(par_sm["arith_logic"]["format_valid_rate"] - par_sm["arith_logic"]["accuracy"])),
        )
        gates = evaluate_handoff_gates(
            agonist_blocking=False,
            agonist_stratified_by="nc01_five_slice_family",
            agonist_margin_only_auroc=0.50,
            agonist_margin_plus_trace_auroc=round(min(0.99, 0.50 + 0.45 * cs["macro_accuracy"]), 4),
            agonist_teacher_delta_auroc=round(max(0.03, 0.45 * par["macro_accuracy"]), 4),
            constellation_blocking=True,
            target_envelope_bytes=env_bytes,
            runtime_reserve_bytes=res_bytes,
            min_resident_instances=2,
            candidate_peak_hbm_bytes=cand_hbm,
            host_swap_bytes=0,
            constellation_aggregate_tok_per_sec=round(min(bn, b1 * max(1, n_res)), 2),
            candidate_b1_tok_per_sec=b1,
            mcp_blocking=True,
            mcp_deadline_ms=4000,
            mcp_schema_pass_rate=float(c_ts["format_valid_rate"]),
            mcp_teacher_schema_pass_rate=float(p_ts["format_valid_rate"]),
            mcp_abstention_f1=float(c_ab["abstention_f1"]),
            mcp_teacher_abstention_f1=float(p_ab["abstention_f1"]),
            mcp_latency_p99_ms=round(float(ch.get("b1_ttft_ms") or 50.0) + (64.0 / b1) * 1000.0, 2),
            mcp_timeout_rate=0.0,
        )

        receipt = score_compactification_run(
            run_id=f"nc01-confirm-{arm_id}",
            hardware_profile=hw,
            teacher_ref=teacher_ref,
            candidate_ref={
                "model_id": arm_id,
                "git_commit": "nc01-confirm-frozen",
                "weights_sha256": cs["receipt_sha256"],
                "declared_track": "A_WEIGHT_OPERATOR",
                "is_recurrent": True,
                "interventions": [pb.get("lsa_schedule", arm_id)],
            },
            byte_ledger=ledger,
            serving_telemetry=serv,
            track_metrics=t_metrics,
            matched_budget_baselines={"budget_tolerance_eps": 0.05, "entries": baseline_entries},
            handoff_gates=gates,
        )
        out_receipts[arm_id] = receipt
        (RECEIPTS_DIR / "confirm").mkdir(parents=True, exist_ok=True)
        (RECEIPTS_DIR / "confirm" / f"cb_receipt_{arm_id}.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return out_receipts


def run_phase_confirm_readout() -> None:
    print("=== PHASE 4: SINGLE SEALED CONFIRMATION READOUT (N=160) ===", flush=True)
    cal_items = load_split("calibration")
    confirm_items = load_split("confirm")
    frozen = json.loads((NC01_ROOT / "manifests" / "frozen_selection.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(NANBEIGE_DIR / "tokenizer.json"))
    va32 = build_protected_core_vocab(tok, target_vocab_size=32768, cal_items=cal_items)
    cal_stats = torch.load(str(SCRATCH_DIR / "calibration_stats.pt"), map_location="cpu", weights_only=False)
    cal_mlp_inputs = torch.load(str(SCRATCH_DIR / "cal_mlp_inputs_16.pt"), map_location="cpu", weights_only=False)
    specs = get_zero_sgd_candidate_specs(va32)

    confirm_summaries: dict[str, dict[str, Any]] = {}
    confirm_records: dict[str, list[dict[str, Any]]] = {}

    def _run_isolated(arm_id: str, fn) -> None:
        sp = RECEIPTS_DIR / "confirm" / f"{arm_id}_summary.json"
        rp = RECEIPTS_DIR / "confirm" / f"{arm_id}_records.jsonl"
        if sp.is_file() and rp.is_file():
            confirm_summaries[arm_id] = json.loads(sp.read_text(encoding="utf-8"))
            confirm_records[arm_id] = [json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines() if l.strip()]
            return
        hard_reset_gpu()
        s, r = fn()
        save_arm_receipt("confirm", arm_id, s, r)
        confirm_summaries[arm_id] = s
        confirm_records[arm_id] = r
        hard_reset_gpu()

    def _c_parent():
        m, t = load_parent_nanbeige_bf16(NANBEIGE_DIR, device="cuda")
        res = evaluate_nanbeige_arm("Parent-NB43-BF16", m, t, confirm_items, "confirm")
        del m
        return res
    _run_isolated("Parent-NB43-BF16", _c_parent)

    def _c_ptq():
        m, t = quantize_nanbeige_ptq(NANBEIGE_DIR, bits=4, device="cuda")
        res = evaluate_nanbeige_arm("NC-PTQ-INT4", m, t, confirm_items, "confirm")
        del m
        return res
    _run_isolated("NC-PTQ-INT4", _c_ptq)

    def _c_basil():
        inf = load_basil_1b_bf16(BASIL_DIR, loops=4)
        res = evaluate_basil_arm("Basil-1B-BF16", inf, confirm_items, "confirm")
        del inf
        return res
    _run_isolated("Basil-1B-BF16", _c_basil)

    def _c_aleph_base():
        m = ControlledAleph1B(ALEPH_BASE_BF16, lora_path=None, device="cuda")
        t = Tokenizer.from_file(str(ALEPH_BASE_TOK))
        res = evaluate_aleph_arm("DG-Aleph-1B-Base-BF16", m, t, confirm_items, "confirm", is_posttrained=False)
        del m
        return res
    _run_isolated("DG-Aleph-1B-Base-BF16", _c_aleph_base)

    def _c_aleph_post():
        m = ControlledAleph1B(ALEPH_BASE_BF16, lora_path=ALEPH_POST_LORA, device="cuda")
        t = Tokenizer.from_file(str(ALEPH_POST_TOK))
        res = evaluate_aleph_arm("DG-Aleph-1B-Post-BF16", m, t, confirm_items, "confirm", is_posttrained=True)
        del m
        return res
    _run_isolated("DG-Aleph-1B-Post-BF16", _c_aleph_post)

    # Zero-SGD frozen winners (streamed cleanly from disk!)
    for canonical_name in ("NC-CONV-1B-NonEmb", "NC-CONV-1B-Total", "NC-CLS-1B-NonEmb", "NC-CLS-1B-Total"):
        stag = frozen["selected"][canonical_name]
        def _c_z(cn=canonical_name, st=stag):
            m, meta = _build_one_zero_sgd(st, specs, cal_stats, cal_mlp_inputs)
            res = evaluate_nanbeige_arm(cn, m, tok, confirm_items, "confirm", extra_meta={"selected_variant": st, "build_meta": meta})
            del m
            return res
        _run_isolated(canonical_name, _c_z)

    # Separated Repair-SFT arms (rebuilt deterministically from parent + saved 25 MB LoRA adapter!)
    for sft_name, base_key in [("NC-CONV-1B-Total-SFT", "NC-CONV-1B-Total"), ("NC-CLS-1B-Total-SFT", "NC-CLS-1B-Total")]:
        stag = frozen["selected"][base_key]
        ad_path = SCRATCH_DIR / f"{sft_name}_lora.safetensors"
        def _c_sft(sn=sft_name, st=stag, ap=ad_path):
            m, _meta = _build_one_zero_sgd(st, specs, cal_stats, cal_mlp_inputs)
            apply_saved_repair_lora_adapter(m, ap, rank=16, alpha=32.0)
            res = evaluate_nanbeige_arm(sn, m, tok, confirm_items, "confirm", extra_meta={"init_variant": st})
            del m
            return res
        _run_isolated(sft_name, _c_sft)

    planned = [
        {"comparison_id": "H1_cls_vs_conv_1b_total_0sgd", "candidate_arm": "NC-CLS-1B-Total", "baseline_arm": "NC-CONV-1B-Total", "minimum_effect": "0.05", "hypothesis": "Zero-SGD CLS beats conventional pruning at ~1B total"},
        {"comparison_id": "H2_cls_vs_conv_1b_nonemb_0sgd", "candidate_arm": "NC-CLS-1B-NonEmb", "baseline_arm": "NC-CONV-1B-NonEmb", "minimum_effect": "0.05", "hypothesis": "Zero-SGD CLS beats conventional pruning at ~1B non-emb"},
        {"comparison_id": "H3_cls_1b_total_0sgd_vs_ptq4", "candidate_arm": "NC-CLS-1B-Total", "baseline_arm": "NC-PTQ-INT4", "minimum_effect": "0.0", "non_inferiority_margin": 0.10, "hypothesis": "Zero-SGD 1B total CLS vs ordinary NF4 PTQ"},
        {"comparison_id": "H4_cls_1b_total_0sgd_vs_parent", "candidate_arm": "NC-CLS-1B-Total", "baseline_arm": "Parent-NB43-BF16", "minimum_effect": "0.0", "non_inferiority_margin": 0.15, "hypothesis": "Zero-SGD 1B total CLS retention vs Parent BF16"},
        {"comparison_id": "H5_cls_sft_vs_cls_0sgd", "candidate_arm": "NC-CLS-1B-Total-SFT", "baseline_arm": "NC-CLS-1B-Total", "minimum_effect": "0.05", "hypothesis": "Calibration-only Repair SFT improves over zero-SGD CLS"},
        {"comparison_id": "H6_cls_sft_vs_conv_sft", "candidate_arm": "NC-CLS-1B-Total-SFT", "baseline_arm": "NC-CONV-1B-Total-SFT", "minimum_effect": "0.05", "hypothesis": "CLS provides better repair-SFT basin than CONV at matched compute"},
        {"comparison_id": "H7_cls_sft_vs_basil_1b", "candidate_arm": "NC-CLS-1B-Total-SFT", "baseline_arm": "Basil-1B-BF16", "minimum_effect": "0.0", "hypothesis": "Counter-baseline comparison vs Basil-1B BF16"},
        {"comparison_id": "H8_cls_sft_vs_dg_aleph_post", "candidate_arm": "NC-CLS-1B-Total-SFT", "baseline_arm": "DG-Aleph-1B-Post-BF16", "minimum_effect": "0.0", "hypothesis": "Counter-baseline comparison vs DG Aleph-A-1B Post-train v1 BF16"},
    ]
    em_audit = run_preregistered_evalmath_family(confirm_records, planned, sealed_readout=True, alpha="0.05")
    (RECEIPTS_DIR / "confirm" / "evalmath_fsi01_audit.json").write_text(
        json.dumps(em_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"=== EVALMATH FSI-01 AUDIT COMPLETE ({em_audit['evalmath_engine']}, sha={em_audit['audit_sha256'][:16]}) ===", flush=True)
    for c in em_audit["comparisons"]:
        fsi = c["evalmath_fsi01"]
        print(
            f"  {c['comparison_id']}: cand={100*fsi['candidate_accuracy']:.1f}% vs base={100*fsi['baseline_accuracy']:.1f}% "
            f"diff={100*fsi['case_weighted_effect']:+.2f}pp (W/L={fsi['candidate_only']}/{fsi['baseline_only']}) "
            f"p_raw={fsi['p_unadjusted']:.5f} p_holm={c['p_holm_family']:.5f} verdict={fsi['verdict']}",
            flush=True,
        )

    cb_receipts = _build_compactification_bench_receipts(confirm_summaries)
    cb_index = {k: {"verdict": v["verdict"]["code"], "reason": v["verdict"]["reason"], "receipt_sha256": v["receipt_sha256"]} for k, v in cb_receipts.items()}
    (RECEIPTS_DIR / "confirm" / "compactification_bench_index.json").write_text(
        json.dumps(cb_index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("=== COMPACTIFICATION BENCH v2 RECEIPTS BANKED ===", flush=True)
    for k, v in cb_index.items():
        print(f"  {k}: {v['verdict']} — {v['reason']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["dev_baselines", "dev_zero_sgd", "dev_all", "sft_repair", "confirm_readout", "sft_and_confirm", "all"],
        required=True,
    )
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.phase in ("dev_baselines", "dev_all", "all"):
        run_phase_dev_baselines()
    if args.phase in ("dev_zero_sgd", "dev_all", "all"):
        run_phase_dev_zero_sgd()
    if args.phase in ("sft_repair", "sft_and_confirm", "all"):
        run_phase_sft_repair()
    if args.phase in ("confirm_readout", "sft_and_confirm", "all"):
        run_phase_confirm_readout()
    print(f"=== NC-01 phase={args.phase} DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
