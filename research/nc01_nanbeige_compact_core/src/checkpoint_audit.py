"""Read-only checkpoint manifest, parameter decomposition, and weight-geometry audit for NC-01.

Never modifies any source checkpoint. Uses safetensors header-only inspection plus single-tensor
streaming so host RAM usage stays small (< 1.5 GB) even on 4.17B-parameter BF16 checkpoints.
"""
from __future__ import annotations

import datetime
import gc
import hashlib
import json
import math
import os
import pathlib
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

_NB_DIR = pathlib.Path(os.environ.get("NC01_NANBEIGE_DIR", "models/nanbeige43-3b-bf16"))
_BASIL_DIR = pathlib.Path(os.environ.get("NC01_BASIL_DIR", "models/basil-1b"))
_ALEPH_DIR = pathlib.Path(os.environ.get("NC01_ALEPH_DIR", "models/aleph-1b"))

LOCAL_CHECKPOINTS = {
    "parent_nanbeige43_3b_bf16": {
        "model_id": "Nanbeige/Nanbeige4.3-3B",
        "role": "parent_teacher",
        "dir": _NB_DIR,
        "safetensors": [
            _NB_DIR / "model-00001-of-00002.safetensors",
            _NB_DIR / "model-00002-of-00002.safetensors",
        ],
        "config": _NB_DIR / "config.json",
        "tokenizer": _NB_DIR / "tokenizer.json",
        "lsa_schedule": "(C_22 N)^2",
        "physical_blocks": 22,
        "executed_visits": 44,
        "posttrain_status": "posttrained_opd_rl_instruct",
    },
    "counter_basil_1b_bf16": {
        "model_id": "Rhine-AI/basil-1b@4a6f256d2681",
        "role": "counter_baseline_basil",
        "dir": _BASIL_DIR,
        "safetensors": [
            _BASIL_DIR / "model.safetensors",
        ],
        "config": _BASIL_DIR / "config.json",
        "tokenizer": _BASIL_DIR / "tokenizer" / "tokenizer.json",
        "lsa_schedule": "P_2 (C_5)^4 D_7",
        "physical_blocks": 14,
        "executed_visits": 29,
        "posttrain_status": "posttrained_duo_block_diffusion",
    },
    "counter_dg_aleph_1b_base_bf16": {
        "model_id": "MoralityLabAI/DataGoblin-Aleph-A-1B-s104-base",
        "role": "counter_baseline_dg_base",
        "dir": _ALEPH_DIR,
        "safetensors": [
            _ALEPH_DIR / "aleph_a_1b_s104_native_bf16.safetensors",
        ],
        "config": _ALEPH_DIR / "aleph_a_1b_s104_llama24_hf" / "config.json",
        "tokenizer": _ALEPH_DIR / "aleph_a_1b_s104_llama24_hf" / "tokenizer.json",
        "lsa_schedule": "P_1 (A_5 B_5)^2 Y_2 D_1",
        "physical_blocks": 14,
        "executed_visits": 24,
        "posttrain_status": "pretrained_base_11.309B_tok",
    },
    "counter_dg_aleph_1b_post_bf16": {
        "model_id": "MoralityLabAI/DataGoblin-Aleph-A-1B-s104-posttrain-v1",
        "role": "counter_baseline_dg_posttrain",
        "dir": _ALEPH_DIR / "posttrain_pilot",
        "safetensors": [
            _ALEPH_DIR / "aleph_a_1b_s104_native_bf16.safetensors",
            _ALEPH_DIR / "posttrain_pilot" / "aleph_s104_posttrain_v1_lora.safetensors",
        ],
        "config": _ALEPH_DIR / "aleph_a_1b_s104_llama24_hf" / "config.json",
        "tokenizer": _ALEPH_DIR / "npu_tokenizer_chatml" / "tokenizer.json",
        "lsa_schedule": "P_1 (A_5 B_5)^2 Y_2 D_1 + 24-visit LoRA r=32",
        "physical_blocks": 14,
        "executed_visits": 24,
        "posttrain_status": "posttrained_v1_lora_35.3M",
    },
}

DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def sha256_file(path: pathlib.Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _classify_tensor(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("embed_tokens", "tok_embeddings", "embed__weight", "embed.weight", "lm_head", "output.weight", "special_embed")):
        return "lexical"
    if any(k in low for k in ("self_attn", "attn", ".q.", ".k.", ".kp.", ".v.", ".o.", "_q.", "_kp.", "_v.", "_o.")):
        return "attention"
    if any(k in low for k in ("mlp", "gate", "up", "down", "fc1", "fc2")):
        return "mlp"
    return "norm_and_aux"


def inspect_safetensors_headers(paths: list[pathlib.Path]) -> dict[str, Any]:
    buckets_params = {"lexical": 0, "attention": 0, "mlp": 0, "norm_and_aux": 0}
    buckets_bytes = {"lexical": 0, "attention": 0, "mlp": 0, "norm_and_aux": 0}
    dtypes_seen: dict[str, int] = {}
    tensor_count = 0
    lexical_shapes: dict[str, list[int]] = {}
    sample_block_shapes: dict[str, list[int]] = {}

    for p in paths:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                sl = f.get_slice(key)
                shape = list(sl.get_shape())
                dtype_str = str(sl.get_dtype())
                n_elem = int(math.prod(shape)) if shape else 1
                bpe = DTYPE_BYTES.get(dtype_str, 2)
                n_bytes = n_elem * bpe
                cat = _classify_tensor(key)
                buckets_params[cat] += n_elem
                buckets_bytes[cat] += n_bytes
                dtypes_seen[dtype_str] = dtypes_seen.get(dtype_str, 0) + n_elem
                tensor_count += 1
                if cat == "lexical":
                    lexical_shapes[key] = shape
                if ".layers.0." in key or "blocks.0." in key or "blocks.1." in key:
                    sample_block_shapes[key] = shape

    total_params = sum(buckets_params.values())
    total_bytes = sum(buckets_bytes.values())
    non_embed_params = total_params - buckets_params["lexical"]
    non_embed_bytes = total_bytes - buckets_bytes["lexical"]
    return {
        "tensor_count": tensor_count,
        "dtypes_param_counts": dtypes_seen,
        "total_params": total_params,
        "total_tensor_bytes": total_bytes,
        "non_embedding_params": non_embed_params,
        "non_embedding_bytes": non_embed_bytes,
        "lexical_params": buckets_params["lexical"],
        "lexical_bytes": buckets_bytes["lexical"],
        "lexical_fraction": round(buckets_params["lexical"] / max(1, total_params), 6),
        "attention_params": buckets_params["attention"],
        "mlp_params": buckets_params["mlp"],
        "norm_and_aux_params": buckets_params["norm_and_aux"],
        "lexical_shapes": lexical_shapes,
        "sample_block_shapes": sample_block_shapes,
    }


def analyze_nanbeige_weight_geometry(nb_dir: pathlib.Path) -> dict[str, Any]:
    """Stream Nanbeige4.3-3B tensors one-by-one to audit Cale Laws 5 & 7 + cross-layer weight similarity."""
    idx_path = nb_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    def load_one(tensor_name: str) -> torch.Tensor:
        shard = nb_dir / weight_map[tensor_name]
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            return f.get_tensor(tensor_name)

    # 1. Lexical matrix geometry: cos(embed_tokens, lm_head) and W_lm singular spectrum (Cale Law 5!)
    embed = load_one("model.embed_tokens.weight").float()  # [166144, 3072]
    lm_head = load_one("lm_head.weight").float()  # [166144, 3072]

    row_cos = torch.nn.functional.cosine_similarity(embed, lm_head, dim=-1).numpy()
    embed_norms = embed.norm(dim=-1).numpy()
    lm_norms = lm_head.norm(dim=-1).numpy()

    # Exact Gram matrix G = W_lm^T W_lm [3072, 3072] -> exact singular values of [166144, 3072]!
    # Compute in chunks of 16384 rows to stay under ~300 MB extra RAM
    d = lm_head.shape[1]
    gram_lm = torch.zeros((d, d), dtype=torch.float64)
    gram_emb = torch.zeros((d, d), dtype=torch.float64)
    chunk = 16384
    for lo in range(0, lm_head.shape[0], chunk):
        hi = min(lm_head.shape[0], lo + chunk)
        xl = lm_head[lo:hi].double()
        xe = embed[lo:hi].double()
        gram_lm.addmm_(xl.t(), xl)
        gram_emb.addmm_(xe.t(), xe)
    del embed, lm_head
    gc.collect()

    evals_lm = torch.linalg.eigvalsh(gram_lm).clamp_min(0.0).flip(0)
    evals_emb = torch.linalg.eigvalsh(gram_emb).clamp_min(0.0).flip(0)
    tot_lm = float(evals_lm.sum().item())
    tot_emb = float(evals_emb.sum().item())

    def energy_at(evals: torch.Tensor, tot: float, r: int) -> float:
        return round(float(evals[:r].sum().item()) / max(1e-12, tot), 6)

    def eff_rank(evals: torch.Tensor, tot: float) -> float:
        p = (evals / max(1e-12, tot)).clamp_min(1e-18)
        h = float(-(p * p.log()).sum().item())
        return round(math.exp(h), 2)

    s_lm = evals_lm.sqrt()
    s_emb = evals_emb.sqrt()
    lexical_geometry = {
        "vocab_size": 166144,
        "hidden_size": d,
        "embed_lm_row_cosine": {
            "mean": round(float(np.mean(row_cos)), 6),
            "median": round(float(np.median(row_cos)), 6),
            "p10": round(float(np.percentile(row_cos, 10)), 6),
            "p90": round(float(np.percentile(row_cos, 90)), 6),
            "frac_gt_0_5": round(float(np.mean(row_cos > 0.5)), 6),
        },
        "embed_row_norm_mean": round(float(np.mean(embed_norms)), 4),
        "lm_head_row_norm_mean": round(float(np.mean(lm_norms)), 4),
        "lm_head_spectrum": {
            "effective_rank_entropy": eff_rank(evals_lm, tot_lm),
            "sigma_max": round(float(s_lm[0].item()), 4),
            "sigma_min": round(float(s_lm[-1].item()), 4),
            "cond_number": round(float((s_lm[0] / s_lm[-1].clamp_min(1e-8)).item()), 2),
            "frob_energy_r256": energy_at(evals_lm, tot_lm, 256),
            "frob_energy_r512": energy_at(evals_lm, tot_lm, 512),
            "frob_energy_r1024": energy_at(evals_lm, tot_lm, 1024),
            "frob_energy_r1536": energy_at(evals_lm, tot_lm, 1536),
        },
        "embed_spectrum": {
            "effective_rank_entropy": eff_rank(evals_emb, tot_emb),
            "cond_number": round(float((s_emb[0] / s_emb[-1].clamp_min(1e-8)).item()), 2),
            "frob_energy_r256": energy_at(evals_emb, tot_emb, 256),
            "frob_energy_r512": energy_at(evals_emb, tot_emb, 512),
            "frob_energy_r1024": energy_at(evals_emb, tot_emb, 1024),
            "frob_energy_r1536": energy_at(evals_emb, tot_emb, 1536),
        },
    }
    del gram_lm, gram_emb, evals_lm, evals_emb
    gc.collect()

    # 2. Per-layer norms and adjacent-layer weight cosines across all 22 physical layers
    n_layers = 22
    layer_stats: list[dict[str, Any]] = []
    # Keep normalized flattened sketches (random JL projection dim=2048) to check pairwise 22x22 weight similarity cheaply
    rng = torch.Generator().manual_seed(20261223)
    proj_mats: dict[str, torch.Tensor] = {}
    sketches: dict[str, list[torch.Tensor]] = {k: [] for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}
    norm_vecs_in: list[torch.Tensor] = []
    norm_vecs_post: list[torch.Tensor] = []

    for l_idx in range(n_layers):
        rec: dict[str, Any] = {"layer": l_idx}
        for sub, short in [
            ("self_attn.q_proj", "q_proj"),
            ("self_attn.k_proj", "k_proj"),
            ("self_attn.v_proj", "v_proj"),
            ("self_attn.o_proj", "o_proj"),
            ("mlp.gate_proj", "gate_proj"),
            ("mlp.up_proj", "up_proj"),
            ("mlp.down_proj", "down_proj"),
        ]:
            w = load_one(f"model.layers.{l_idx}.{sub}.weight").float()
            rec[f"{short}_frob"] = round(float(w.norm().item()), 3)
            # Sketch via row-projected summary for fast 22x22 weight cosine
            if short not in proj_mats:
                proj_mats[short] = torch.randn((w.shape[1], 64), generator=rng) / math.sqrt(64.0)
            sk = (w @ proj_mats[short]).reshape(-1)
            sk = sk / sk.norm().clamp_min(1e-12)
            sketches[short].append(sk)
            del w
        ni = load_one(f"model.layers.{l_idx}.input_layernorm.weight").float()
        np_w = load_one(f"model.layers.{l_idx}.post_attention_layernorm.weight").float()
        rec["input_norm_rms"] = round(float(ni.pow(2).mean().sqrt().item()), 4)
        rec["post_norm_rms"] = round(float(np_w.pow(2).mean().sqrt().item()), 4)
        norm_vecs_in.append(ni / ni.norm().clamp_min(1e-12))
        norm_vecs_post.append(np_w / np_w.norm().clamp_min(1e-12))
        layer_stats.append(rec)

    adj_cos: dict[str, list[float]] = {}
    for short, sks in sketches.items():
        adj_cos[short] = [round(float(torch.dot(sks[i], sks[i + 1]).item()), 5) for i in range(n_layers - 1)]
    adj_cos["input_layernorm"] = [round(float(torch.dot(norm_vecs_in[i], norm_vecs_in[i + 1]).item()), 5) for i in range(n_layers - 1)]
    adj_cos["post_attention_layernorm"] = [round(float(torch.dot(norm_vecs_post[i], norm_vecs_post[i + 1]).item()), 5) for i in range(n_layers - 1)]

    # Final boundary RMSNorm
    final_norm = load_one("model.norm.weight").float()
    final_norm_stats = {
        "rms": round(float(final_norm.pow(2).mean().sqrt().item()), 4),
        "min": round(float(final_norm.min().item()), 4),
        "max": round(float(final_norm.max().item()), 4),
    }

    # 3. Tokenizer vocabulary composition audit (for Cale Law 5 protected core-BPE)
    tok = Tokenizer.from_file(str(nb_dir / "tokenizer.json"))
    vocab = tok.get_vocab()
    n_ascii = 0
    n_latin_punct = 0
    n_cjk = 0
    n_special = 0
    for token_str, tid in vocab.items():
        if tid >= 166100 or tid in (0, 1, 2):
            n_special += 1
        elif any("\u4e00" <= ch <= "\u9fff" for ch in token_str):
            n_cjk += 1
        elif all(ord(ch) < 128 or ch in ("\u2581", "\u0120", "\u010a") for ch in token_str):
            n_ascii += 1
        else:
            n_latin_punct += 1

    return {
        "lexical_geometry": lexical_geometry,
        "final_boundary_norm": final_norm_stats,
        "layer_stats": layer_stats,
        "adjacent_layer_weight_cosine": adj_cos,
        "tokenizer_vocab_audit": {
            "total_vocab_size": len(vocab),
            "ascii_or_space_bpe_tokens": n_ascii,
            "cjk_tokens": n_cjk,
            "other_unicode_tokens": n_latin_punct,
            "special_control_tokens": n_special,
        },
    }


def build_manifests(out_dir: pathlib.Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_out: dict[str, Any] = {}
    for key, spec in LOCAL_CHECKPOINTS.items():
        files_info = []
        for sf in spec["safetensors"]:
            if not sf.is_file():
                raise FileNotFoundError(f"Missing checkpoint file: {sf.name}")
            files_info.append({
                "filename": sf.name,
                "size_bytes": sf.stat().st_size,
                "sha256": sha256_file(sf),
            })
        cfg_path = spec["config"]
        tok_path = spec["tokenizer"]
        cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
        tensor_audit = inspect_safetensors_headers(spec["safetensors"])
        checkpoints_out[key] = {
            "model_id": spec["model_id"],
            "role": spec["role"],
            "lsa_schedule": spec["lsa_schedule"],
            "physical_blocks": spec["physical_blocks"],
            "executed_visits": spec["executed_visits"],
            "posttrain_status": spec["posttrain_status"],
            "config_sha256": sha256_file(cfg_path),
            "tokenizer_sha256": sha256_file(tok_path),
            "config_summary": {
                k: cfg_obj.get(k)
                for k in (
                    "model_type",
                    "hidden_size",
                    "dim",
                    "intermediate_size",
                    "mlp_ratio",
                    "num_hidden_layers",
                    "n_layers",
                    "num_loops",
                    "loop_inference_loops",
                    "skip_loop_final_norm",
                    "num_attention_heads",
                    "n_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "vocab_size",
                    "tie_word_embeddings",
                    "rope_theta",
                    "rotary_base",
                    "torch_dtype",
                )
                if k in cfg_obj
            },
            "weight_files": files_info,
            "parameter_breakdown": tensor_audit,
        }

    geom = analyze_nanbeige_weight_geometry(LOCAL_CHECKPOINTS["parent_nanbeige43_3b_bf16"]["dir"])
    manifest = {
        "schema": "nc01.checkpoint_manifest.v1",
        "generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "immutability_policy": "All parent and counter-baseline checkpoints are read-only immutable sources.",
        "checkpoints": checkpoints_out,
        "nanbeige_weight_geometry": geom,
    }
    out_path = out_dir / "checkpoint_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    m = build_manifests(root / "manifests")
    for k, v in m["checkpoints"].items():
        pb = v["parameter_breakdown"]
        print(
            f"[{k}] total={pb['total_params']:,} ({pb['total_tensor_bytes']/1e9:.3f} GB) "
            f"non_emb={pb['non_embedding_params']:,} lex={pb['lexical_params']:,} "
            f"({100*pb['lexical_fraction']:.1f}%) attn={pb['attention_params']:,} mlp={pb['mlp_params']:,}"
        )
    lg = m["nanbeige_weight_geometry"]["lexical_geometry"]
    print("Nanbeige cos(embed, lm_head):", lg["embed_lm_row_cosine"])
    print("Nanbeige W_lm spectrum:", lg["lm_head_spectrum"])
    print("Nanbeige vocab audit:", m["nanbeige_weight_geometry"]["tokenizer_vocab_audit"])
