"""Calibration-custody compactification operators for NC-01 (streaming low-VRAM & zero-disk).

Streams ONLY the selected parent layers directly from immutable `NANBEIGE_DIR` safetensors shards
onto GPU so building any ~1B or ~2B zero-SGD arm uses ~2.5-4.5 GB peak VRAM and 0 GB scratch disk.
"""
from __future__ import annotations

import gc
import json
import math
import pathlib
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from model_runtime import (
    NANBEIGE_DIR,
    ControlledNanbeigeBlock,
    ControlledNanbeigeConfig,
    ControlledNanbeigeLM,
    LoRALinearWrap,
    ProtectedVocabAdapter,
    apply_rope_halfsplit,
    encode_prompt_and_answer,
    format_nanbeige_prompt,
    rms_norm,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer


def _load_parent_tensors_dict(nb_dir: pathlib.Path, keys: list[str], device: str = "cuda") -> dict[str, torch.Tensor]:
    """Stream exact subset of tensors directly from immutable parent safetensors to target device."""
    idx_data = json.loads((nb_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k in keys:
        by_shard.setdefault(wmap[k], []).append(k)
    out: dict[str, torch.Tensor] = {}
    for sf, klist in by_shard.items():
        with safe_open(str(nb_dir / sf), framework="pt", device="cpu") as f:
            for k in klist:
                out[k] = f.get_tensor(k).to(device=device, dtype=torch.bfloat16)
    return out


def _load_lexical_from_disk(
    nb_dir: pathlib.Path,
    dst: ControlledNanbeigeLM,
    vocab_adapter: ProtectedVocabAdapter | None,
    device: str = "cuda",
) -> None:
    idx_data = json.loads((nb_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]
    with torch.no_grad():
        with safe_open(str(nb_dir / wmap["model.norm.weight"]), framework="pt", device="cpu") as f:
            dst.norm.copy_(f.get_tensor("model.norm.weight").to(device=device, dtype=torch.bfloat16))
        if vocab_adapter is None:
            for k, target in [("model.embed_tokens.weight", dst.embed_tokens.weight), ("lm_head.weight", dst.lm_head.weight)]:
                with safe_open(str(nb_dir / wmap[k]), framework="pt", device="cpu") as f:
                    target.copy_(f.get_tensor(k).to(device=device, dtype=torch.bfloat16))
            dst.vocab_adapter = None
        else:
            idx_cpu = torch.tensor(vocab_adapter.kept_ids, dtype=torch.long)
            for k, target in [("model.embed_tokens.weight", dst.embed_tokens.weight), ("lm_head.weight", dst.lm_head.weight)]:
                # Stream slice via CPU index_select (keeps GPU peak tiny!) then copy compact 32K tensor to GPU
                with safe_open(str(nb_dir / wmap[k]), framework="pt", device="cpu") as f:
                    full = f.get_tensor(k)
                    sub = full.index_select(0, idx_cpu).to(device=device, dtype=torch.bfloat16)
                    target.copy_(sub)
                    del full, sub
            dst.vocab_adapter = vocab_adapter


@torch.no_grad()
def collect_calibration_statistics(
    parent: ControlledNanbeigeLM,
    tok: Tokenizer,
    cal_items: list[dict[str, Any]],
    *,
    max_seq_len: int = 384,
    save_mlp_inputs_items: int = 16,
    mlp_input_max_len: int = 192,
) -> tuple[dict[str, Any], dict[int, list[torch.Tensor]]]:
    """Single-pass calibration collector on `calibration.jsonl` ONLY (zero dev/confirm leakage!)."""
    dev = parent.device_obj
    n_phys = len(parent.blocks)
    d = parent.cfg.hidden_size
    inter = parent.cfg.block_intermediate_sizes[0]

    bi_loop1 = torch.zeros(n_phys, dtype=torch.float64)
    bi_loop2 = torch.zeros(n_phys, dtype=torch.float64)
    tok_count = 0

    swiglu_abs_sum = torch.zeros((n_phys, inter), dtype=torch.float64, device=dev)
    swiglu_sq_sum = torch.zeros((n_phys, inter), dtype=torch.float64, device=dev)
    attn_in_sq = torch.zeros((n_phys, d), dtype=torch.float64, device=dev)
    mlp_in_sq = torch.zeros((n_phys, d), dtype=torch.float64, device=dev)

    g = torch.Generator(device=dev).manual_seed(20261223)
    jl_mat = torch.randn((d, 128), generator=g, device=dev, dtype=torch.float32) / math.sqrt(128.0)
    delta_proj_gram_l1 = torch.zeros((n_phys, n_phys), dtype=torch.float64, device=dev)
    delta_proj_gram_l2 = torch.zeros((n_phys, n_phys), dtype=torch.float64, device=dev)
    delta_norm_sq_l1 = torch.zeros(n_phys, dtype=torch.float64, device=dev)
    delta_norm_sq_l2 = torch.zeros(n_phys, dtype=torch.float64, device=dev)
    attn_delta_rms = torch.zeros(len(parent.cfg.block_schedule), dtype=torch.float64, device=dev)
    mlp_delta_rms = torch.zeros(len(parent.cfg.block_schedule), dtype=torch.float64, device=dev)

    saved_mlp_inputs: dict[int, list[torch.Tensor]] = {b: [] for b in range(n_phys)}

    t0 = time.perf_counter()
    for it_idx, item in enumerate(cal_items):
        p_str = format_nanbeige_prompt(item["system_prompt"], item["user_prompt"], enable_thinking=False)
        ids = tok.encode(p_str + item["gold"], add_special_tokens=False).ids[:max_seq_len]
        tok_count += len(ids)
        x = parent.embed_tokens(torch.tensor([ids], dtype=torch.long, device=dev))
        pos = torch.arange(len(ids), device=dev).unsqueeze(0)
        cos, sin = parent._rope_cos_sin(pos, x.dtype)

        loop_sketches_1: list[torch.Tensor] = []
        loop_sketches_2: list[torch.Tensor] = []

        for v_idx, blk_idx in enumerate(parent.cfg.block_schedule):
            blk = parent.blocks[blk_idx]
            x_in = x
            h_a = rms_norm(x, blk.input_layernorm, blk.rms_norm_eps)
            h_a_f = h_a[0].float()
            h_a_bal = h_a_f / h_a_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            attn_in_sq[blk_idx] += h_a_bal.pow(2).sum(dim=0).double()

            B, S, _ = x.shape
            q = blk.q_proj(h_a).view(B, S, blk.num_heads, blk.head_dim).transpose(1, 2)
            k = blk.k_proj(h_a).view(B, S, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
            v = blk.v_proj(h_a).view(B, S, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
            q, k = apply_rope_halfsplit(q, k, cos, sin)
            k_att = k[:, :, None, :, :].expand(B, blk.num_kv_heads, blk.kv_groups, S, blk.head_dim).reshape(B, blk.num_heads, S, blk.head_dim)
            v_att = v[:, :, None, :, :].expand(B, blk.num_kv_heads, blk.kv_groups, S, blk.head_dim).reshape(B, blk.num_heads, S, blk.head_dim)
            a_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(S > 1))
            a_out = blk.o_proj(a_out.transpose(1, 2).contiguous().view(B, S, blk.num_heads * blk.head_dim))
            attn_delta_rms[v_idx] += a_out[0].float().pow(2).mean(dim=-1).sqrt().sum().double()
            x_mid = x + a_out

            h_m = rms_norm(x_mid, blk.post_attention_layernorm, blk.rms_norm_eps)
            if it_idx < save_mlp_inputs_items:
                saved_mlp_inputs[blk_idx].append(h_m[0, :mlp_input_max_len].detach().cpu().contiguous())
            h_m_f = h_m[0].float()
            h_m_bal = h_m_f / h_m_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            mlp_in_sq[blk_idx] += h_m_bal.pow(2).sum(dim=0).double()

            act = F.silu(blk.gate_proj(h_m)) * blk.up_proj(h_m)
            act_f = act[0].float()
            act_bal = act_f / act_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            swiglu_abs_sum[blk_idx] += act_bal.abs().sum(dim=0).double()
            swiglu_sq_sum[blk_idx] += act_bal.pow(2).sum(dim=0).double()

            m_out = blk.down_proj(act)
            mlp_delta_rms[v_idx] += m_out[0].float().pow(2).mean(dim=-1).sqrt().sum().double()
            x = x_mid + m_out

            cos_io = F.cosine_similarity(x_in[0].float(), x[0].float(), dim=-1)
            bi_sum = float((1.0 - cos_io).sum().item())
            delta_sk = (x[0].float() - x_in[0].float()) @ jl_mat
            if v_idx < n_phys:
                bi_loop1[blk_idx] += bi_sum
                loop_sketches_1.append(delta_sk)
            else:
                bi_loop2[blk_idx] += bi_sum
                loop_sketches_2.append(delta_sk)

            if v_idx in parent._loop_norm_set:
                x = rms_norm(x, parent.norm, parent.cfg.rms_norm_eps)

        s1 = torch.stack(loop_sketches_1, dim=0).reshape(n_phys, -1)
        s2 = torch.stack(loop_sketches_2, dim=0).reshape(n_phys, -1)
        delta_proj_gram_l1 += (s1 @ s1.t()).double()
        delta_proj_gram_l2 += (s2 @ s2.t()).double()
        delta_norm_sq_l1 += s1.pow(2).sum(dim=1).double()
        delta_norm_sq_l2 += s2.pow(2).sum(dim=1).double()
        del loop_sketches_1, loop_sketches_2, s1, s2

    bi_l1 = (bi_loop1 / max(1, tok_count)).cpu().tolist()
    bi_l2 = (bi_loop2 / max(1, tok_count)).cpu().tolist()
    bi_mean = [0.5 * (a + b) for a, b in zip(bi_l1, bi_l2)]

    denom1 = (delta_norm_sq_l1.sqrt().unsqueeze(1) * delta_norm_sq_l1.sqrt().unsqueeze(0)).clamp_min(1e-12)
    denom2 = (delta_norm_sq_l2.sqrt().unsqueeze(1) * delta_norm_sq_l2.sqrt().unsqueeze(0)).clamp_min(1e-12)
    func_cos_l1 = (delta_proj_gram_l1 / denom1).cpu()
    func_cos_l2 = (delta_proj_gram_l2 / denom2).cpu()
    func_cos_avg = 0.5 * (func_cos_l1 + func_cos_l2)

    swiglu_wanda_scores: list[torch.Tensor] = []
    swiglu_rms: list[torch.Tensor] = []
    for l_idx in range(n_phys):
        down_col_norm = parent.blocks[l_idx].down_proj.weight.float().norm(dim=0).double()
        mean_abs = swiglu_abs_sum[l_idx] / max(1, 2 * tok_count)
        rms_act = (swiglu_sq_sum[l_idx] / max(1, 2 * tok_count)).sqrt()
        swiglu_wanda_scores.append((mean_abs * down_col_norm).float().cpu())
        swiglu_rms.append(rms_act.float().cpu())

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "n_cal_items": len(cal_items),
        "total_cal_tokens": tok_count,
        "elapsed_s": elapsed,
        "bi_loop1": [round(x, 6) for x in bi_l1],
        "bi_loop2": [round(x, 6) for x in bi_l2],
        "bi_mean": [round(x, 6) for x in bi_mean],
        "adj_func_cos_l1": [round(float(func_cos_l1[i, i + 1].item()), 5) for i in range(n_phys - 1)],
        "adj_func_cos_l2": [round(float(func_cos_l2[i, i + 1].item()), 5) for i in range(n_phys - 1)],
        "func_cos_matrix": func_cos_avg,
        "swiglu_wanda_scores": swiglu_wanda_scores,
        "swiglu_rms": swiglu_rms,
        "attn_in_rms": (attn_in_sq / max(1, 2 * tok_count)).sqrt().float().cpu(),
        "mlp_in_rms": (mlp_in_sq / max(1, 2 * tok_count)).sqrt().float().cpu(),
        "attn_delta_rms": (attn_delta_rms / max(1, tok_count)).cpu().tolist(),
        "mlp_delta_rms": (mlp_delta_rms / max(1, tok_count)).cpu().tolist(),
    }
    return stats, saved_mlp_inputs


@torch.no_grad()
def _fill_block_from_disk(
    nb_dir: pathlib.Path,
    src_l: int,
    keep_idx: torch.Tensor,
    dst_blk: ControlledNanbeigeBlock,
    cal_mlp_inputs: list[torch.Tensor] | None = None,
    *,
    use_cholesky_refit: bool = False,
    ridge_frac: float = 0.05,
    device: str = "cuda",
) -> dict[str, float | None]:
    """Load ONE parent block directly from disk, copy attention untouched (Cale Law 1!), and prune/refit FFN."""
    prefix = f"model.layers.{src_l}"
    keys = [
        f"{prefix}.input_layernorm.weight",
        f"{prefix}.post_attention_layernorm.weight",
        f"{prefix}.self_attn.q_proj.weight",
        f"{prefix}.self_attn.k_proj.weight",
        f"{prefix}.self_attn.v_proj.weight",
        f"{prefix}.self_attn.o_proj.weight",
        f"{prefix}.mlp.gate_proj.weight",
        f"{prefix}.mlp.up_proj.weight",
        f"{prefix}.mlp.down_proj.weight",
    ]
    ts = _load_parent_tensors_dict(nb_dir, keys, device=device)

    dst_blk.input_layernorm.copy_(ts[f"{prefix}.input_layernorm.weight"])
    dst_blk.post_attention_layernorm.copy_(ts[f"{prefix}.post_attention_layernorm.weight"])
    dst_blk.q_proj.weight.copy_(ts[f"{prefix}.self_attn.q_proj.weight"])
    dst_blk.k_proj.weight.copy_(ts[f"{prefix}.self_attn.k_proj.weight"])
    dst_blk.v_proj.weight.copy_(ts[f"{prefix}.self_attn.v_proj.weight"])
    dst_blk.o_proj.weight.copy_(ts[f"{prefix}.self_attn.o_proj.weight"])

    w_gate = ts[f"{prefix}.mlp.gate_proj.weight"]
    w_up = ts[f"{prefix}.mlp.up_proj.weight"]
    w_down = ts[f"{prefix}.mlp.down_proj.weight"]
    k_dev = keep_idx.to(device)
    k = int(k_dev.numel())
    full_inter = int(w_gate.shape[0])

    dst_blk.gate_proj.weight.copy_(w_gate.index_select(0, k_dev))
    dst_blk.up_proj.weight.copy_(w_up.index_select(0, k_dev))

    if (not use_cholesky_refit) or k == full_inter or not cal_mlp_inputs:
        dst_blk.down_proj.weight.copy_(w_down.index_select(1, k_dev))
        del ts, w_gate, w_up, w_down
        return {"rel_err_before": None, "rel_err_after": None}

    # Exact 5%-ridge on-policy Cholesky refit of down_proj ONLY (Cale Law 1 + Law 2 + CGC-01)
    w_down_f = w_down.float()
    w_down_init = w_down_f.index_select(1, k_dev)
    all_mask = torch.ones(full_inter, dtype=torch.bool, device=device)
    all_mask[k_dev] = False
    drop_idx = torch.nonzero(all_mask, as_tuple=False).flatten()
    w_down_drop = w_down_f.index_select(1, drop_idx)

    G_kk = torch.zeros((k, k), dtype=torch.float32, device=device)
    R_kd = torch.zeros((k, dst_blk.hidden_size), dtype=torch.float32, device=device)
    err_before_sq = 0.0
    y_full_sq = 0.0

    for h_cpu in cal_mlp_inputs:
        h = h_cpu.to(device, dtype=torch.bfloat16)
        act_full = (F.silu(F.linear(h, w_gate)) * F.linear(h, w_up)).float()
        sc = act_full.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        act_bal = act_full / sc
        a_k = act_bal.index_select(1, k_dev)
        a_d = act_bal.index_select(1, drop_idx)
        res_y = a_d @ w_down_drop.t()
        y_f = a_k @ w_down_init.t() + res_y
        err_before_sq += float(res_y.pow(2).sum().item())
        y_full_sq += float(y_f.pow(2).sum().item())
        G_kk.addmm_(a_k.t(), a_k)
        R_kd.addmm_(a_k.t(), res_y)
        del h, act_full, act_bal, a_k, a_d, res_y, y_f

    tr_mean = float(G_kk.diagonal().mean().item())
    G_kk.diagonal().add_(max(1e-6, ridge_frac * tr_mean))
    try:
        L = torch.linalg.cholesky(G_kk)
        delta_wt = torch.cholesky_solve(R_kd, L)
    except RuntimeError:
        delta_wt = torch.linalg.solve(G_kk, R_kd)
    w_down_new = w_down_init + delta_wt.t()
    dst_blk.down_proj.weight.copy_(w_down_new.to(torch.bfloat16))

    err_after_sq = 0.0
    n_check = min(8, len(cal_mlp_inputs))
    for h_cpu in cal_mlp_inputs[:n_check]:
        h = h_cpu.to(device, dtype=torch.bfloat16)
        act_full = (F.silu(F.linear(h, w_gate)) * F.linear(h, w_up)).float()
        sc = act_full.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        act_bal = act_full / sc
        y_f = act_bal @ w_down_f.t()
        y_n = act_bal.index_select(1, k_dev) @ w_down_new.t()
        err_after_sq += float((y_f - y_n).pow(2).sum().item())
        del h, act_full, act_bal, y_f, y_n

    scale_sub = len(cal_mlp_inputs) / max(1, n_check)
    rel_before = math.sqrt(err_before_sq / max(1e-12, y_full_sq))
    rel_after = math.sqrt((err_after_sq * scale_sub) / max(1e-12, y_full_sq))
    del ts, w_gate, w_up, w_down, w_down_f, w_down_init, w_down_drop, G_kk, R_kd, delta_wt, w_down_new
    torch.cuda.empty_cache()
    return {"rel_err_before": round(rel_before, 5), "rel_err_after": round(rel_after, 5)}


def _contiguous_cluster_partition(
    bi_mean: list[float],
    func_cos: torch.Tensor,
    n_clusters: int,
    *,
    protect_ends: bool = True,
    protect_shell_0_1_21: bool = False,
) -> tuple[list[list[int]], list[int]]:
    """Partition 22 physical layers into `n_clusters` contiguous homologous groups via exact DP."""
    n_layers = len(bi_mean)
    if protect_shell_0_1_21 and n_clusters >= 4:
        lo_idx, hi_idx = 2, n_layers - 1  # interior 2..20; L0, L1, L21 protected as singleton shell!
        k_int = n_clusters - 3
    elif protect_ends and n_clusters >= 3:
        lo_idx, hi_idx = 1, n_layers - 1
        k_int = n_clusters - 2
    else:
        lo_idx, hi_idx = 0, n_layers
        k_int = n_clusters

    m = hi_idx - lo_idx

    def cluster_cost_and_medoid(a: int, b: int) -> tuple[float, int]:
        best_cost = float("inf")
        best_med = a
        for med in range(a, b):
            cost = 0.0
            for j in range(a, b):
                if j == med:
                    continue
                sim = float(func_cos[med, j].item())
                cost += bi_mean[j] * (1.0 - max(-1.0, min(1.0, sim)))
            if cost < best_cost:
                best_cost = cost
                best_med = med
        return best_cost, best_med

    INF = 1e18
    dp = [[INF] * (m + 1) for _ in range(k_int + 1)]
    back = [[(-1, -1)] * (m + 1) for _ in range(k_int + 1)]
    dp[0][0] = 0.0
    for c in range(1, k_int + 1):
        for end in range(c, m + 1):
            for start in range(c - 1, end):
                seg_cost, med = cluster_cost_and_medoid(lo_idx + start, lo_idx + end)
                cand = dp[c - 1][start] + seg_cost
                if cand < dp[c][end]:
                    dp[c][end] = cand
                    back[c][end] = (start, med)

    clusters: list[list[int]] = []
    medoids: list[int] = []
    cur = m
    for c in range(k_int, 0, -1):
        start, med = back[c][cur]
        clusters.append(list(range(lo_idx + start, lo_idx + cur)))
        medoids.append(med)
        cur = start
    clusters.reverse()
    medoids.reverse()

    if protect_shell_0_1_21 and n_clusters >= 4:
        clusters = [[0], [1]] + clusters + [[n_layers - 1]]
        medoids = [0, 1] + medoids + [n_layers - 1]
    elif protect_ends and n_clusters >= 3:
        clusters = [[0]] + clusters + [[n_layers - 1]]
        medoids = [0] + medoids + [n_layers - 1]
    return clusters, medoids


def _allocate_sensitivity_ffn_widths(
    medoids: list[int],
    clusters: list[list[int]],
    bi_mean: list[float],
    target_avg_ffn: int,
    *,
    min_ffn: int = 1024,
    max_ffn: int = 10752,
    step: int = 256,
) -> list[int]:
    """CGC-02 / Cale Law 3 sensitivity-proportional FFN width allocation (multiple of 256)."""
    n_blk = len(medoids)
    total_budget = target_avg_ffn * n_blk
    eff_min = min(min_ffn, max(512, (target_avg_ffn // 2 // step) * step))
    weights = []
    for cl, med in zip(clusters, medoids):
        w = sum(bi_mean[l] for l in cl)
        # Protect empirically discovered high-RMS shell {L0, L1, L21}
        if med in (0, 1, 21):
            w *= 1.5
        weights.append(max(0.05, w))
    w_sum = sum(weights)
    widths = [max(eff_min, min(max_ffn, round(total_budget * (w / w_sum) / step) * step)) for w in weights]
    diff = total_budget - sum(widths)
    order = sorted(range(n_blk), key=lambda i: weights[i], reverse=(diff > 0))
    while abs(diff) >= step:
        changed = False
        for i in order:
            if diff > 0 and widths[i] + step <= max_ffn:
                widths[i] += step
                diff -= step
                changed = True
            elif diff < 0 and widths[i] - step >= eff_min:
                widths[i] -= step
                diff += step
                changed = True
            if abs(diff) < step:
                break
        if not changed:
            break
    return widths


def build_nc_conv_stream(
    cal_stats: dict[str, Any],
    *,
    num_kept_layers: int,
    ffn_width: int,
    vocab_adapter: ProtectedVocabAdapter | None = None,
    nb_dir: pathlib.Path = NANBEIGE_DIR,
    device: str = "cuda",
) -> tuple[ControlledNanbeigeLM, dict[str, Any]]:
    """Arm B (0-SGD): Streaming ShortGPT layer dropping + Wanda structured FFN pruning (no cross-layer sharing)."""
    bi_mean = cal_stats["bi_mean"]
    ranked = sorted(range(len(bi_mean)), key=lambda i: bi_mean[i], reverse=True)
    kept_layers = sorted(ranked[:num_kept_layers])
    schedule = list(range(num_kept_layers)) * 2
    loop_norms = [num_kept_layers - 1, 2 * num_kept_layers - 1]
    v_size = vocab_adapter.sub_vocab_size if vocab_adapter is not None else 166144

    cfg = ControlledNanbeigeConfig(
        vocab_size=v_size,
        hidden_size=3072,
        num_attention_heads=48,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-5,
        rope_theta=120000000.0,
        tie_word_embeddings=False,
        block_intermediate_sizes=[ffn_width] * num_kept_layers,
        block_schedule=schedule,
        loop_norm_after_visits=loop_norms,
        use_visit_norms=False,
        lsa_schedule=f"(C_{num_kept_layers} N)^2 [CONV-ShortGPT+Wanda]",
    )
    model = ControlledNanbeigeLM(cfg, device=device)
    _load_lexical_from_disk(nb_dir, model, vocab_adapter, device=device)

    for dst_i, src_l in enumerate(kept_layers):
        scores = cal_stats["swiglu_wanda_scores"][src_l]
        keep_ch = torch.topk(scores, k=ffn_width, largest=True).indices.sort().values
        _fill_block_from_disk(nb_dir, src_l, keep_ch, model.blocks[dst_i], use_cholesky_refit=False, device=device)

    model.eval()
    meta = {
        "method": "NC_CONV_SHORTGPT_WANDA_0SGD",
        "kept_parent_layers": kept_layers,
        "dropped_parent_layers": [i for i in range(len(bi_mean)) if i not in kept_layers],
        "ffn_width": ffn_width,
        "vocab_size": v_size,
        "params_summary": model.count_parameters_and_bytes(),
    }
    return model, meta


def build_nc_cls_stream(
    cal_stats: dict[str, Any],
    cal_mlp_inputs: dict[int, list[torch.Tensor]] | None,
    *,
    num_physical_blocks: int,
    avg_ffn_width: int,
    sharing_mode: str = "medoid_visit_replay",
    vocab_adapter: ProtectedVocabAdapter | None = None,
    use_cholesky_refit: bool = True,
    protect_shell_0_1_21: bool = True,
    nb_dir: pathlib.Path = NANBEIGE_DIR,
    device: str = "cuda",
) -> tuple[ControlledNanbeigeLM, dict[str, Any]]:
    """Arm C (0-SGD): Streaming Cross-Layer-Sharing Compact Core (`NC-CLS`) protecting shell {L0, L1, L21}."""
    bi_mean = cal_stats["bi_mean"]
    func_cos = cal_stats["func_cos_matrix"]
    clusters, medoids = _contiguous_cluster_partition(
        bi_mean, func_cos, num_physical_blocks, protect_ends=True, protect_shell_0_1_21=protect_shell_0_1_21
    )
    widths = _allocate_sensitivity_ffn_widths(medoids, clusters, bi_mean, avg_ffn_width)
    v_size = vocab_adapter.sub_vocab_size if vocab_adapter is not None else 166144

    if sharing_mode == "medoid_visit_replay":
        layer_to_phys = {l: c_idx for c_idx, cl in enumerate(clusters) for l in cl}
        one_loop = [layer_to_phys[l] for l in range(22)]
        schedule = one_loop + one_loop
        loop_norms = [21, 43]
        orig_visit_src = list(range(22)) + list(range(22))
        attn_scales = []
        mlp_scales = []
        for v_i, src_l in enumerate(orig_visit_src):
            c_idx = layer_to_phys[src_l]
            med = medoids[c_idx]
            if src_l == med:
                attn_scales.append(1.0)
                mlp_scales.append(1.0)
            else:
                cos_sim = max(0.0, float(func_cos[med, src_l].item()))
                med_v = med if v_i < 22 else 22 + med
                a_ratio = cal_stats["attn_delta_rms"][v_i] / max(1e-6, cal_stats["attn_delta_rms"][med_v])
                m_ratio = cal_stats["mlp_delta_rms"][v_i] / max(1e-6, cal_stats["mlp_delta_rms"][med_v])
                attn_scales.append(round(min(1.0, cos_sim * min(1.2, a_ratio)), 4))
                mlp_scales.append(round(min(1.0, cos_sim * min(1.2, m_ratio)), 4))
        use_visit_norms = True
        lsa_str = f"CLS-Shared({num_physical_blocks}p->44v, LSV15-norms)"
    elif sharing_mode == "medoid_single_visit_deep":
        schedule = list(range(num_physical_blocks)) * 2
        loop_norms = [num_physical_blocks - 1, 2 * num_physical_blocks - 1]
        orig_visit_src = medoids + medoids
        attn_scales = None
        mlp_scales = None
        use_visit_norms = False
        lsa_str = f"CLS-Medoid(C_{num_physical_blocks} N)^2 ({2*num_physical_blocks}v)"
    elif sharing_mode == "loop3_core_replay":
        # Distinct shell {0, 1} + interior [2..P-2] looped 3x + exit P-1
        shell_pre = [0, 1] if protect_shell_0_1_21 and num_physical_blocks >= 4 else [0]
        interior = list(range(len(shell_pre), num_physical_blocks - 1))
        schedule = shell_pre + interior + interior + interior + [num_physical_blocks - 1]
        n_int = len(interior)
        p_pre = len(shell_pre)
        loop_norms = [p_pre + n_int - 1, p_pre + 2 * n_int - 1, len(schedule) - 1]
        orig_visit_src = [medoids[b] for b in schedule]
        attn_scales = None
        mlp_scales = None
        use_visit_norms = False
        lsa_str = f"CLS-LoopedCore P_{p_pre}(C_{n_int} N)^3 D_1 ({len(schedule)}v)"
    else:
        raise ValueError(f"Unknown sharing_mode: {sharing_mode}")

    cfg = ControlledNanbeigeConfig(
        vocab_size=v_size,
        hidden_size=3072,
        num_attention_heads=48,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-5,
        rope_theta=120000000.0,
        tie_word_embeddings=False,
        block_intermediate_sizes=widths,
        block_schedule=schedule,
        loop_norm_after_visits=loop_norms,
        use_visit_norms=use_visit_norms,
        visit_attn_scales=attn_scales,
        visit_mlp_scales=mlp_scales,
        lsa_schedule=lsa_str,
    )
    model = ControlledNanbeigeLM(cfg, device=device)
    _load_lexical_from_disk(nb_dir, model, vocab_adapter, device=device)

    cholesky_diagnostics: list[dict[str, Any]] = []
    for dst_i, (med_l, w_ffn) in enumerate(zip(medoids, widths)):
        scores = cal_stats["swiglu_wanda_scores"][med_l]
        keep_ch = torch.topk(scores, k=w_ffn, largest=True).indices.sort().values
        diag = _fill_block_from_disk(
            nb_dir,
            med_l,
            keep_ch,
            model.blocks[dst_i],
            cal_mlp_inputs=cal_mlp_inputs.get(med_l) if cal_mlp_inputs else None,
            use_cholesky_refit=use_cholesky_refit,
            ridge_frac=0.05,
            device=device,
        )
        cholesky_diagnostics.append({"dst_block": dst_i, "src_medoid": med_l, "ffn_width": w_ffn, **diag})

    if use_visit_norms and model.visit_in_norms is not None and model.visit_post_norms is not None:
        norm_keys = []
        for l_idx in range(22):
            norm_keys.append(f"model.layers.{l_idx}.input_layernorm.weight")
            norm_keys.append(f"model.layers.{l_idx}.post_attention_layernorm.weight")
        nts = _load_parent_tensors_dict(nb_dir, norm_keys, device=device)
        with torch.no_grad():
            for v_i, src_l in enumerate(orig_visit_src):
                model.visit_in_norms[v_i].copy_(nts[f"model.layers.{src_l}.input_layernorm.weight"])
                model.visit_post_norms[v_i].copy_(nts[f"model.layers.{src_l}.post_attention_layernorm.weight"])
        del nts

    model.eval()
    meta = {
        "method": f"NC_CLS_{sharing_mode.upper()}_0SGD",
        "sharing_mode": sharing_mode,
        "protect_shell_0_1_21": protect_shell_0_1_21,
        "use_cholesky_refit": use_cholesky_refit,
        "clusters": clusters,
        "medoids": medoids,
        "block_ffn_widths": widths,
        "schedule": schedule,
        "visit_attn_scales": attn_scales,
        "visit_mlp_scales": mlp_scales,
        "cholesky_diagnostics": cholesky_diagnostics,
        "params_summary": model.count_parameters_and_bytes(),
    }
    return model, meta


def inject_lora_for_repair_sft(model: ControlledNanbeigeLM, *, rank: int = 16, alpha: float = 32.0) -> int:
    """Wrap all block attention & MLP projections in BF16 LoRA adapters (leaving embeddings/lm_head frozen)."""
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            setattr(blk, attr, LoRALinearWrap(getattr(blk, attr), rank=rank, alpha=alpha))
    model.norm.requires_grad_(True)
    if model.visit_in_norms is not None and model.visit_post_norms is not None:
        for p in list(model.visit_in_norms) + list(model.visit_post_norms):
            p.requires_grad_(True)
    else:
        for blk in model.blocks:
            blk.input_layernorm.requires_grad_(True)
            blk.post_attention_layernorm.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_repair_lora_adapter(model: ControlledNanbeigeLM, path: pathlib.Path) -> int:
    """Save ONLY the compact LoRA + RMSNorm delta weights (~25 MB instead of 2 GB!)."""
    sd: dict[str, torch.Tensor] = {"norm": model.norm.detach().cpu().contiguous()}
    if model.visit_in_norms is not None and model.visit_post_norms is not None:
        for i, p in enumerate(model.visit_in_norms):
            sd[f"visit_in_norms.{i}"] = p.detach().cpu().contiguous()
        for i, p in enumerate(model.visit_post_norms):
            sd[f"visit_post_norms.{i}"] = p.detach().cpu().contiguous()
    for bi, blk in enumerate(model.blocks):
        sd[f"blocks.{bi}.input_layernorm"] = blk.input_layernorm.detach().cpu().contiguous()
        sd[f"blocks.{bi}.post_attention_layernorm"] = blk.post_attention_layernorm.detach().cpu().contiguous()
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            mod = getattr(blk, attr)
            if isinstance(mod, LoRALinearWrap):
                sd[f"blocks.{bi}.{attr}.A"] = mod.A.detach().cpu().contiguous()
                sd[f"blocks.{bi}.{attr}.B"] = mod.B.detach().cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(path))
    return path.stat().st_size


def apply_saved_repair_lora_adapter(model: ControlledNanbeigeLM, path: pathlib.Path, *, rank: int = 16, alpha: float = 32.0) -> None:
    """Load saved ~25 MB LoRA + RMSNorm adapter and merge directly into BF16 weights on GPU."""
    dev = model.device_obj
    sd = load_file(str(path), device="cpu")
    scale = float(alpha) / float(rank)
    with torch.no_grad():
        model.norm.copy_(sd["norm"].to(device=dev, dtype=torch.bfloat16))
        if model.visit_in_norms is not None and model.visit_post_norms is not None:
            for i, p in enumerate(model.visit_in_norms):
                p.copy_(sd[f"visit_in_norms.{i}"].to(device=dev, dtype=torch.bfloat16))
            for i, p in enumerate(model.visit_post_norms):
                p.copy_(sd[f"visit_post_norms.{i}"].to(device=dev, dtype=torch.bfloat16))
        for bi, blk in enumerate(model.blocks):
            blk.input_layernorm.copy_(sd[f"blocks.{bi}.input_layernorm"].to(device=dev, dtype=torch.bfloat16))
            blk.post_attention_layernorm.copy_(sd[f"blocks.{bi}.post_attention_layernorm"].to(device=dev, dtype=torch.bfloat16))
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                A = sd[f"blocks.{bi}.{attr}.A"].to(device=dev, dtype=torch.float32)
                B = sd[f"blocks.{bi}.{attr}.B"].to(device=dev, dtype=torch.float32)
                getattr(blk, attr).weight.data.add_(((B @ A) * scale).to(torch.bfloat16))
    del sd
    model.eval()


def merge_lora_after_repair_sft(model: ControlledNanbeigeLM) -> None:
    with torch.no_grad():
        for blk in model.blocks:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                mod = getattr(blk, attr)
                if isinstance(mod, LoRALinearWrap):
                    setattr(blk, attr, mod.merge_into_base())
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()


def _natural_cal_gold(ex: dict[str, Any]) -> str:
    sl = ex["slice"]
    if sl == "tool_selection":
        g = ex["meta"]["gold_obj"]
        return json.dumps({"tool": g["tool"], "args": g["args"]}, separators=(",", ":"), ensure_ascii=False)
    if sl == "abstention_calibration":
        g = ex["meta"]["gold_obj"]
        return json.dumps({"status": g["status"], "answer": g["answer"]}, separators=(",", ":"), ensure_ascii=False)
    return ex["gold"]


def run_calibration_only_repair_sft(
    model: ControlledNanbeigeLM,
    tok: Tokenizer,
    cal_items: list[dict[str, Any]],
    *,
    adapter_save_path: pathlib.Path,
    rank: int = 16,
    alpha: float = 32.0,
    epochs: int = 4,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    seed: int = 20261223,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Separated Arm D: Bounded calibration-only Repair SFT (EXCLUSIVELY on `calibration.jsonl`)."""
    dev = model.device_obj
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    encoded: list[tuple[list[int], list[int], int]] = []
    eos_orig = 166101
    for ex in cal_items:
        p_str = format_nanbeige_prompt(ex["system_prompt"], ex["user_prompt"], enable_thinking=False)
        p_orig, a_orig = encode_prompt_and_answer(tok, p_str, _natural_cal_gold(ex))
        a_orig = list(a_orig) + [eos_orig]
        if model.vocab_adapter is not None:
            p_ids = model.vocab_adapter.remap_orig_ids(p_orig)
            a_ids = model.vocab_adapter.remap_orig_ids(a_orig)
        else:
            p_ids, a_ids = p_orig, a_orig
        if len(p_ids) + len(a_ids) > max_seq_len:
            p_ids = p_ids[: max_seq_len - len(a_ids)]
        full = p_ids + a_ids
        lbls = [-100] * len(p_ids) + list(a_ids)
        encoded.append((full, lbls, len(a_ids)))

    val_idx = set(range(0, len(encoded), 10))
    tr_enc = [e for i, e in enumerate(encoded) if i not in val_idx]
    va_enc = [e for i, e in enumerate(encoded) if i in val_idx]

    n_trainable = inject_lora_for_repair_sft(model, rank=rank, alpha=alpha)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def _eval_ce(batch_list: list[tuple[list[int], list[int], int]]) -> float:
        model.eval()
        losses = []
        for ids, lbls, _ in batch_list:
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            y = torch.tensor([lbls], dtype=torch.long, device=dev)
            h = model.forward_hidden(x)
            ans_m = y[0, 1:] != -100
            logits_a = model.project_logits(h[0, :-1][ans_m].unsqueeze(0)).float()[0]
            loss = F.cross_entropy(logits_a, y[0, 1:][ans_m])
            losses.append(float(loss.item()))
        model.train()
        return round(sum(losses) / max(1, len(losses)), 5)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cal_val_before = _eval_ce(va_enc)

    total_opt_steps = math.ceil((len(tr_enc) * epochs) / grad_accum)
    warmup = max(4, int(0.10 * total_opt_steps))
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    opt_step = 0
    cum_loss_tokens = 0
    cum_total_tokens = 0
    epoch_logs: list[dict[str, Any]] = []
    model.train()
    opt.zero_grad(set_to_none=True)

    for ep in range(1, epochs + 1):
        order = list(range(len(tr_enc)))
        rng.shuffle(order)
        ep_loss = 0.0
        micro = 0
        for step_i, idx in enumerate(order, 1):
            ids, lbls, n_ltok = tr_enc[idx]
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            y = torch.tensor([lbls], dtype=torch.long, device=dev)
            h = model.forward_hidden(x, use_grad_ckpt=True)
            ans_mask = y[0, 1:] != -100
            logits_ans = model.project_logits(h[0, :-1][ans_mask].unsqueeze(0)).float()[0]
            loss = F.cross_entropy(logits_ans, y[0, 1:][ans_mask])
            (loss / grad_accum).backward()
            ep_loss += float(loss.detach().item())
            cum_loss_tokens += n_ltok
            cum_total_tokens += len(ids)
            micro += 1

            if micro == grad_accum or step_i == len(order):
                if micro < grad_accum:
                    scale_fix = grad_accum / float(micro)
                    for p in trainable_params:
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)
                opt_step += 1
                if opt_step <= warmup:
                    cur_lr = lr * (opt_step / float(warmup))
                else:
                    prog = (opt_step - warmup) / max(1.0, float(total_opt_steps - warmup))
                    cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                micro = 0

        val_ce = _eval_ce(va_enc)
        epoch_logs.append({
            "epoch": ep,
            "train_ce": round(ep_loss / max(1, len(tr_enc)), 5),
            "cal_internal_val_ce": val_ce,
            "opt_step": opt_step,
            "cum_loss_tokens": cum_loss_tokens,
        })

    wall_s = round(time.perf_counter() - t0, 2)
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_res = int(torch.cuda.max_memory_reserved())
    adapter_bytes = save_repair_lora_adapter(model, adapter_save_path)
    merge_lora_after_repair_sft(model)
    del opt, trainable_params
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "schema": "nc01.repair_sft_receipt.v1",
        "custody": "CALIBRATION_JSONL_ONLY_ZERO_DEV_ZERO_CONFIRM",
        "lora_rank": rank,
        "lora_alpha": alpha,
        "trainable_params": n_trainable,
        "adapter_file_bytes": adapter_bytes,
        "epochs": epochs,
        "grad_accum": grad_accum,
        "lr": lr,
        "opt_steps": opt_step,
        "n_cal_train": len(tr_enc),
        "n_cal_internal_val": len(va_enc),
        "cum_loss_bearing_tokens": cum_loss_tokens,
        "cum_total_tokens": cum_total_tokens,
        "cal_val_ce_before": cal_val_before,
        "cal_val_ce_after": epoch_logs[-1]["cal_internal_val_ce"],
        "wall_seconds": wall_s,
        "peak_vram_allocated_bytes": peak_alloc,
        "peak_vram_reserved_bytes": peak_res,
        "epoch_logs": epoch_logs,
    }
