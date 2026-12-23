"""Frozen Basil-1B AMD XDNA2 NPU & BF16 PyTorch reference harness.

Provides:
- Custody verification & metadata snapshot (pinned HF revisions, adapter=none, DUO loop spec, Q4_1/Q8_0 quant)
- Triton-free direct import of upstream `basil_infer.{dit, formatting, model}` on Windows
- Live AMD XDNA2 NPU parity verification (`mm_rtm2_glu` vs CPU Q4_1 vs upstream BF16 `BasilModel`)
- `DeliHookBus` visit-resolved activation capture across prelude, core loops 0..3, and coda
- Fast continuous-batched & single-stream Basil-1B generation helper (0 MiB GPU VRAM)
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from .receipts import sha256_file, utc_now_iso

DEFAULT_DEXY_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch\Dexy-s-NPU-Runners")
DEFAULT_FLM_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bonsai-npu-runner\flm-bin\extracted")
DEFAULT_NPU_MODEL_DIR = Path(r"D:\bonsai-npu-models\basil-1b-npu")
DEFAULT_BF16_DIR = Path(r"D:\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75")
DEFAULT_BASIL_UPSTREAM = Path(r"C:\Users\patri\.gemini\antigravity\scratch\basil-upstream\src")

PINNED_REFS = {
    "basil_hf_pinned_rev": "8a17397b914f21682336467a327fc48f6f001c56",
    "basil_hf_cached_rev": "4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
    "basil_weights_identical_between_revs": True,
    "basil_upstream_repo": "https://github.com/Rhine-AI-Lab/basil",
    "basil_adapter_identity": "none_base_post_trained_rhine_ai_basil_1b",
    "compactification_bench_v2_commit": "2246fb233c28a27b44bc3fa17be4600abbe1cb4e",
    "sudoku_trm_commit": "cd40f50006362efd2272168256b7d111f2543bb3",
    "cale_crosswalk_commit": "ac8b9a91be0ab88bdbc28941a1e8d99c87f9132e",
    "bpd_matched_control_commit": "cb874ea9da0f17cc0a5caeb40c6b437e38710d3b",
    "dexy_basil_runner_commit": "78d76835aff7d357a2640a87bd9b264780913ec8",
    "pocket_goblin_commit": "5761b1f5879f16bae50208cb511e8f24014a71a2",
    "tracefixer_commit": "65e48984806d06a31a84fe334aaeaf221f214091",
    "intellect_3_rl_logic_snapshot": "a9eb9183224cec63fe9a71e7a3a80cff14868624",
}

EXPECTED_BF16_SAFETENSORS_SHA256 = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"


def ensure_dexy_env(
    dexy_root: Path = DEFAULT_DEXY_ROOT,
    flm_dir: Path = DEFAULT_FLM_DIR,
    models_dir: Path | None = None,
) -> None:
    engine_dir = str(dexy_root / "shared" / "xdna2-deli-engine")
    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)
    os.environ.setdefault("NPU_DELI_FLM_DIR", str(flm_dir))
    if models_dir is not None:
        os.environ["NPU_DELI_MODELS_DIR"] = str(models_dir)
    else:
        os.environ.setdefault("NPU_DELI_MODELS_DIR", str(DEFAULT_NPU_MODEL_DIR.parent))


def process_gpu_vram_mib() -> int:
    try:
        pid_str = str(os.getpid())
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == pid_str:
                return int(parts[1])
        return 0
    except Exception:
        return -1


def process_rss_gb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 4)


def load_upstream_basil_modules(basil_upstream_src: Path = DEFAULT_BASIL_UPSTREAM):
    """Import upstream `basil_infer.{dit, formatting, model}` WITHOUT triggering `triton` import."""
    pkg_dir = basil_upstream_src / "basil_infer"
    if not pkg_dir.exists():
        raise FileNotFoundError(f"basil_infer package not found: {pkg_dir}")

    pkg_name = "_basil_infer_notriton"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg

    def _load(mod_short: str):
        full = f"{pkg_name}.{mod_short}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, pkg_dir / f"{mod_short}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    dit_mod = _load("dit")
    fmt_mod = _load("formatting")
    model_mod = _load("model")
    return dit_mod, fmt_mod, model_mod


def load_basil_npu_runner(
    model_dir: Path = DEFAULT_NPU_MODEL_DIR,
    flm_dir: Path = DEFAULT_FLM_DIR,
    pmode: str = "turbo",
    fast_mode: bool = True,
):
    ensure_dexy_env(flm_dir=flm_dir, models_dir=model_dir.parent)
    from npu_deli.basil_runner import BasilNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

    configure_low_cpu_host(threads=4)
    t0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=pmode)
    runner = BasilNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=fast_mode)
    load_s = time.perf_counter() - t0
    return runner, backend, load_s


def collect_custody_record(
    npu_model_dir: Path = DEFAULT_NPU_MODEL_DIR,
    bf16_dir: Path = DEFAULT_BF16_DIR,
    verify_bf16_sha: bool = True,
) -> dict[str, Any]:
    cfg = json.loads((bf16_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((npu_model_dir / "manifest.json").read_text(encoding="utf-8"))
    st_path = bf16_dir / "model.safetensors"
    bf16_sha = sha256_file(st_path) if (verify_bf16_sha and st_path.exists()) else "skipped"
    return {
        "recorded_at_utc": utc_now_iso(),
        "pinned_refs": dict(PINNED_REFS),
        "bf16_checkpoint": {
            "repo_id": "Rhine-AI/basil-1b",
            "config_sha256": sha256_file(bf16_dir / "config.json"),
            "safetensors_sha256": bf16_sha,
            "matches_expected_sha256": (bf16_sha == EXPECTED_BF16_SAFETENSORS_SHA256) if verify_bf16_sha else None,
            "safetensors_bytes": int(st_path.stat().st_size) if st_path.exists() else 0,
            "adapter_identity": "none (frozen base post-trained checkpoint)",
        },
        "native_execution_spec": {
            "model_type": cfg.get("model_type"),
            "vocab_size": cfg.get("vocab_size"),
            "dim": cfg.get("dim"),
            "n_layers": cfg.get("n_layers"),
            "n_heads": cfg.get("n_heads"),
            "mlp_ratio": cfg.get("mlp_ratio"),
            "block_size": cfg.get("block_size"),
            "loop_layers": cfg.get("loop_layers"),
            "loop_train_max_loops": cfg.get("loop_train_max_loops"),
            "loop_inference_loops": cfg.get("loop_inference_loops"),
            "loop_seed": cfg.get("loop_seed"),
            "loop_input_injection": cfg.get("loop_input_injection"),
            "loop_state_init": cfg.get("loop_state_init"),
            "loop_iter_conditioning": cfg.get("loop_iter_conditioning"),
            "loophole": cfg.get("loophole"),
            "noise_schedule": cfg.get("noise_schedule"),
            "noise_eps": cfg.get("noise_eps"),
            "executed_blocks_per_pass_4loop": 2 + 5 * 4 + 7,
        },
        "npu_quantization": {
            "format": manifest.get("format"),
            "quant_stats": manifest.get("quant_stats"),
            "embed_q8_0": manifest.get("embed_q8_0"),
            "weights_q4_1_sha256": sha256_file(npu_model_dir / "weights_q4_1.bin"),
            "scalars_pt_sha256": sha256_file(npu_model_dir / "scalars.pt"),
            "manifest_sha256": sha256_file(npu_model_dir / "manifest.json"),
        },
    }


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float((af - bf).norm().item() / (bf.norm().item() + 1e-12))


def run_live_npu_vs_bf16_parity(
    npu_model_dir: Path = DEFAULT_NPU_MODEL_DIR,
    bf16_dir: Path = DEFAULT_BF16_DIR,
    basil_upstream_src: Path = DEFAULT_BASIL_UPSTREAM,
    flm_dir: Path = DEFAULT_FLM_DIR,
) -> dict[str, Any]:
    """Run live XDNA2 NPU (Q4_1+Q8_0) vs CPU Q4_1 vs upstream BF16 `BasilModel` parity & visit-norm audit."""
    ensure_dexy_env(flm_dir=flm_dir, models_dir=npu_model_dir.parent)
    from npu_deli.deli_hooks import DeliHookBus

    vram_before = process_gpu_vram_mib()
    runner, backend, load_s = load_basil_npu_runner(npu_model_dir, flm_dir=flm_dir, fast_mode=False)
    rss_after_load = process_rss_gb()

    # 1. Per-shape parity (M=64 matching B=2 block-32)
    shape_parity = []
    shapes = [
        ("attn_qkv", "backbone.layers.0.attn_qkv.weight", 64),
        ("attn_out", "backbone.layers.0.attn_out.weight", 64),
        ("mlp.0", "backbone.layers.0.mlp.0.weight", 64),
        ("mlp.2", "backbone.layers.0.mlp.2.weight", 64),
        ("loop_write.proj", "backbone.loop_write.proj.weight", 64),
        ("lm_head (chunked)", "lm_head.weight", 32),
    ]
    torch.manual_seed(0)
    for label, wname, m in shapes:
        n_out, k_in = runner.store.manifest["q4_matrices"][wname]["shape"]
        x = (torch.randn(m, k_in) * 0.4).to(torch.bfloat16)
        if wname == "lm_head.weight":
            _ = runner.store.lm_head(x, use_npu=True)
            t0 = time.perf_counter()
            y_npu = runner.store.lm_head(x, use_npu=True).float()
            ms_npu = (time.perf_counter() - t0) * 1000.0
            y_cpu = runner.store.lm_head(x, use_npu=False).float()
        else:
            _ = runner.store.linear(x, wname, use_npu=True)
            t0 = time.perf_counter()
            y_npu = runner.store.linear(x, wname, use_npu=True).float()
            ms_npu = (time.perf_counter() - t0) * 1000.0
            y_cpu = runner.store.linear(x, wname, use_npu=False).float()
        shape_parity.append({
            "layer": label,
            "shape": [m, k_in, n_out],
            "cos_npu_vs_cpu_q4": round(_cosine(y_npu, y_cpu), 6),
            "rel_l2_npu_vs_cpu_q4": round(_rel_l2(y_npu, y_cpu), 6),
            "latency_ms": round(ms_npu, 3),
        })

    # 2. Full 29-step (4-loop) NPU vs CPU Q4_1 + DeliHookBus visit-resolved norms
    prompt = "Solve for x: 3x + 7 = 22. Answer with the integer only."
    prompt_ids = runner.tokenizer.build_prompt(prompt, 32, think=False, align_block=runner.block_size)
    p_len = len(prompt_ids)
    x0 = torch.tensor([prompt_ids], dtype=torch.long)

    g_xt = torch.Generator().manual_seed(777)
    xt = torch.randint(0, runner.vocab_size, (1, runner.block_size), dtype=torch.long, generator=g_xt)
    alpha = runner.alpha_t(torch.tensor([[1.0]]))
    s0_noise = (
        torch.randn((1, runner.block_size, runner.hidden_size), dtype=torch.float32, generator=torch.Generator().manual_seed(999))
        * (runner.hidden_size ** -0.5)
    )

    cache_l1_n = runner.create_cache(n_loops=1, initial_cap=256)
    cache_l1_c = runner.create_cache(n_loops=1, initial_cap=256)
    t0 = time.perf_counter()
    runner.extend_x0_cache(x0, p_len, cache_l1_n, n_loops=1, use_npu=True)
    npu_1loop_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    runner.extend_x0_cache(x0, p_len, cache_l1_c, n_loops=1, use_npu=False)
    cpu_1loop_ms = (time.perf_counter() - t0) * 1000.0

    lg_cpu_l1, lat_cpu_l1 = runner.forward_block_logits(
        xt, p_len // runner.block_size, alpha, cache_l1_c, n_loops=1, use_npu=False, loop_init_noise=s0_noise
    )
    lg_npu_l1, lat_npu_l1 = runner.forward_block_logits(
        xt, p_len // runner.block_size, alpha, cache_l1_c, n_loops=1, use_npu=True, loop_init_noise=s0_noise
    )

    hooks = DeliHookBus()
    hooks.add_capture(lambda s: s.sublayer in ("resid_post", "final_norm"), last_token_only=False)
    cache_npu4 = runner.create_cache(n_loops=4, initial_cap=256)
    t0 = time.perf_counter()
    runner.extend_x0_cache(x0, p_len, cache_npu4, n_loops=4, use_npu=True)
    npu_4loop_prefill_ms = (time.perf_counter() - t0) * 1000.0

    st0 = backend.stats()
    t0 = time.perf_counter()
    lg_npu_4blk, _ = runner.forward_block_logits(
        xt, p_len // runner.block_size, alpha, cache_npu4, n_loops=4, use_npu=True,
        loop_init_noise=s0_noise, hooks=hooks,
    )
    npu_4loop_blk_ms = (time.perf_counter() - t0) * 1000.0
    st1 = backend.stats()
    npu_dispatches_4loop_blk = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])

    visit_stats = []
    for site, tens in hooks.captures.items():
        tf = tens.detach().float()
        rms = tf.pow(2).mean(dim=-1).sqrt()
        visit_stats.append({
            "stage": str(site.stage),
            "layer_idx": int(site.layer_idx),
            "loop_idx": int(site.loop_idx),
            "sublayer": str(site.sublayer),
            "rms_mean": round(float(rms.mean().item()), 5),
            "rms_std": round(float(rms.std().item()), 5),
            "rms_max": round(float(rms.max().item()), 5),
            "shape": list(tf.shape),
        })

    # 3. Official upstream Rhine-AI-Lab/basil BF16 PyTorch reference parity (no triton!)
    _, _, model_mod = load_upstream_basil_modules(basil_upstream_src)
    from safetensors.torch import load_file
    cfg = model_mod.BasilConfig.from_json(bf16_dir / "config.json")
    bf16_model = model_mod.BasilModel(cfg)
    sd = load_file(str(bf16_dir / "model.safetensors"), device="cpu")
    bf16_model.load_state_dict(sd, strict=True)
    del sd
    bf16_model.eval()
    bf16_model.float()

    pos_t = torch.arange(0, p_len, dtype=torch.long).unsqueeze(0)
    rows = torch.arange(0, p_len)
    mask = ((rows[:, None] // runner.block_size) >= (rows[None, :] // runner.block_size))[None, None]
    bb = bf16_model.backbone
    with torch.no_grad():
        t0 = time.perf_counter()
        h_ref = bb.tok_embeddings(x0)
        c0 = bb.conditioning(torch.zeros((1, 1), dtype=torch.float32)).expand(1, p_len, -1)
        torch.manual_seed(1234)
        out_ref, _ = bb(h_ref, pos_t, c0, mask, collect_kvs=True)
        lg_ref = bf16_model.output(out_ref).float()
        bf16_cpu_4loop_ms = (time.perf_counter() - t0) * 1000.0
    del bf16_model

    # Run identical clean pass on NPU Q4_1 using exact same s0 seed!
    cache_cmp = runner.create_cache(n_loops=4, initial_cap=256)
    out_q4, _ = runner.forward_backbone(
        x0, pos_start=0, sigma=0.0, kv_cache=cache_cmp, write_kv_range=(0, p_len),
        attn_mask=mask, n_loops=4, use_npu=True,
        noise_generator=torch.Generator().manual_seed(1234),
    )
    lg_q4_npu = runner.store.lm_head(out_q4, use_npu=True).float()

    # 4. Short live NPU generation smoke (`res`, loops=4, no-think)
    runner.fast_mode = True
    t0 = time.perf_counter()
    gen_text, gen_stats = runner.generate(
        "What is 17 + 25? Reply with only the integer.",
        mode="res",
        max_new_tokens=32,
        think=False,
        n_loops=4,
        seed=42,
    )
    gen_s = time.perf_counter() - t0

    vram_after = process_gpu_vram_mib()
    rss_after = process_rss_gb()
    backend.close()

    top1_q4 = int((lg_npu_l1.argmax(-1) == lg_cpu_l1.argmax(-1)).sum().item())
    top1_bf16 = int((lg_q4_npu.argmax(-1) == lg_ref.argmax(-1)).sum().item())

    return {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "has_rtm2": bool(backend.has_rtm2),
        "load_s": round(load_s, 3),
        "gpu_vram_before_mib": vram_before,
        "gpu_vram_after_mib": vram_after,
        "gpu_vram_delta_mib": (vram_after - vram_before) if (vram_before >= 0 and vram_after >= 0) else None,
        "rss_after_load_gb": rss_after_load,
        "rss_after_run_gb": rss_after,
        "shape_parity": shape_parity,
        "full_forward_parity": {
            "prompt_tokens_aligned": p_len,
            "npu_1loop_prefill_ms": round(npu_1loop_ms, 2),
            "cpu_q4_1loop_prefill_ms": round(cpu_1loop_ms, 2),
            "npu_speedup_vs_cpu_q4": round(cpu_1loop_ms / max(npu_1loop_ms, 1e-6), 2),
            "cos_npu_vs_cpu_q4_logits_1loop": round(_cosine(lg_npu_l1, lg_cpu_l1), 6),
            "cos_npu_vs_cpu_q4_latent_1loop": round(_cosine(lat_npu_l1, lat_cpu_l1), 6),
            "top1_agree_npu_vs_cpu_q4_1loop": f"{top1_q4}/{runner.block_size}",
            "npu_4loop_prefill_ms": round(npu_4loop_prefill_ms, 2),
            "npu_4loop_1blk_ms": round(npu_4loop_blk_ms, 2),
            "npu_4loop_1blk_dispatches": int(npu_dispatches_4loop_blk),
            "bf16_cpu_4loop_prefill_ms": round(bf16_cpu_4loop_ms, 2),
            "npu_speedup_vs_bf16_cpu_4loop": round(bf16_cpu_4loop_ms / max(npu_4loop_prefill_ms, 1e-6), 2),
            "cos_npu_q4_vs_official_bf16_logits_4loop": round(_cosine(lg_q4_npu, lg_ref), 6),
            "rel_l2_npu_q4_vs_official_bf16_logits_4loop": round(_rel_l2(lg_q4_npu, lg_ref), 6),
            "top1_agree_npu_q4_vs_official_bf16_4loop": f"{top1_bf16}/{p_len}",
            "top1_agree_npu_q4_vs_official_bf16_frac": round(top1_bf16 / max(p_len, 1), 4),
            "hook_captures": len(visit_stats),
        },
        "hook_visit_rms": visit_stats,
        "generation_smoke": {
            "mode": "res",
            "n_loops": 4,
            "max_new_tokens": 32,
            "elapsed_s": round(gen_s, 3),
            "tps": round(float(gen_stats.tps), 2),
            "tpf": round(float(gen_stats.tpf), 2),
            "forward_passes": int(gen_stats.forward_passes),
            "output_preview": gen_text[:160],
        },
    }


def extract_visit_covariance_stats(
    runner,
    prompts: list[str],
    n_loops: int = 4,
    think: bool = False,
) -> dict[str, Any]:
    """Capture visit-resolved hidden states on Basil-1B via DeliHookBus and compare raw vs step-balanced RMS covariance.

    Tests directly whether the Sudoku TRM finding (late-visit norms dominate unnormalized Z^T Z,
    starving early visits of spectral capacity) transfers to Basil-1B's looped DUO core.
    """
    ensure_dexy_env()
    from npu_deli.deli_hooks import DeliHookBus

    dim = runner.hidden_size
    cov_raw = np.zeros((dim, dim), dtype=np.float64)
    cov_bal = np.zeros((dim, dim), dtype=np.float64)
    per_visit_raw: dict[int, np.ndarray] = {}
    per_visit_bal: dict[int, np.ndarray] = {}
    visit_rms: dict[int, list[float]] = {}
    stage_rms: dict[str, list[float]] = {}
    n_tokens_raw = 0
    n_tokens_visit: dict[int, int] = {}

    for prompt in prompts:
        p_ids = runner.tokenizer.build_prompt(prompt, 32, think=think, align_block=runner.block_size)
        p_len = len(p_ids)
        x0 = torch.tensor([p_ids], dtype=torch.long)
        pos_t = torch.arange(0, p_len, dtype=torch.long).unsqueeze(0)
        rows = torch.arange(0, p_len)
        mask = ((rows[:, None] // runner.block_size) >= (rows[None, :] // runner.block_size))[None, None]
        hooks = DeliHookBus()
        hooks.add_capture(lambda s: s.sublayer in ("resid_post", "final_norm"), last_token_only=False)
        cache = runner.create_cache(n_loops=n_loops, initial_cap=max(256, p_len + 64))
        runner.forward_backbone(
            x0, pos_start=0, sigma=0.0, kv_cache=cache, write_kv_range=(0, p_len),
            attn_mask=mask, n_loops=n_loops, use_npu=True, hooks=hooks,
            noise_generator=torch.Generator().manual_seed(42),
        )
        for site, tens in hooks.captures.items():
            arr = tens.detach().float().reshape(-1, dim).numpy().astype(np.float64)
            rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + 1e-12)
            bal = arr / rms
            v = int(site.loop_idx)
            stage_key = f"{site.stage}_L{site.layer_idx}_v{v}_{site.sublayer}"
            stage_rms.setdefault(stage_key, []).append(float(rms.mean()))
            if site.sublayer == "resid_post" and v >= 0:
                visit_rms.setdefault(v, []).append(float(rms.mean()))
                per_visit_raw.setdefault(v, np.zeros((dim, dim), dtype=np.float64))
                per_visit_bal.setdefault(v, np.zeros((dim, dim), dtype=np.float64))
                per_visit_raw[v] += arr.T @ arr
                per_visit_bal[v] += bal.T @ bal
                n_tokens_visit[v] = n_tokens_visit.get(v, 0) + arr.shape[0]
                cov_raw += arr.T @ arr
                n_tokens_raw += arr.shape[0]

    # Step-balanced covariance weights every visit equally
    n_visits = max(len(per_visit_bal), 1)
    for v, cmat in per_visit_bal.items():
        cov_bal += cmat / max(n_tokens_visit.get(v, 1), 1) / n_visits
    cov_raw /= max(n_tokens_raw, 1)

    evals_raw, evecs_raw = np.linalg.eigh(cov_raw)
    evals_bal, evecs_bal = np.linalg.eigh(cov_bal)
    order_raw = np.argsort(evals_raw)[::-1]
    order_bal = np.argsort(evals_bal)[::-1]
    evals_raw, evecs_raw = np.maximum(evals_raw[order_raw], 0.0), evecs_raw[:, order_raw]
    evals_bal, evecs_bal = np.maximum(evals_bal[order_bal], 0.0), evecs_bal[:, order_bal]

    def _explained_by_visit(evecs: np.ndarray, rank: int, v_covs: dict[int, np.ndarray]) -> dict[str, float]:
        u = evecs[:, :rank]
        out = {}
        for v in sorted(v_covs):
            cv = v_covs[v] / max(n_tokens_visit.get(v, 1), 1)
            tr = float(np.trace(cv))
            cap = float(np.trace(u.T @ cv @ u))
            out[f"visit_{v}"] = round(cap / max(tr, 1e-12), 5)
        return out

    def _eff_rank(ev: np.ndarray) -> float:
        p = ev / max(float(ev.sum()), 1e-12)
        p = p[p > 1e-15]
        return float(np.exp(-np.sum(p * np.log(p))))

    ranks = [64, 128, 256, 512]
    visit_energy_raw = {str(r): _explained_by_visit(evecs_raw, r, per_visit_raw) for r in ranks}
    visit_energy_bal = {str(r): _explained_by_visit(evecs_bal, r, per_visit_bal) for r in ranks}
    # Principal subspace overlap between raw top-r and balanced top-r
    subspace_overlap = {}
    for r in ranks:
        svals = np.linalg.svd(evecs_raw[:, :r].T @ evecs_bal[:, :r], compute_uv=False)
        subspace_overlap[str(r)] = round(float(np.mean(svals * svals)), 5)

    return {
        "n_prompts": len(prompts),
        "n_loops": n_loops,
        "dim": dim,
        "visit_rms_mean": {f"visit_{v}": round(float(np.mean(vals)), 4) for v, vals in sorted(visit_rms.items())},
        "visit_rms_max_over_min": round(
            max(np.mean(vals) for vals in visit_rms.values()) / max(min(np.mean(vals) for vals in visit_rms.values()), 1e-9),
            4,
        ) if visit_rms else 1.0,
        "stage_rms_mean": {k: round(float(np.mean(v)), 4) for k, v in sorted(stage_rms.items())},
        "effective_rank_raw": round(_eff_rank(evals_raw), 2),
        "effective_rank_step_balanced_rms": round(_eff_rank(evals_bal), 2),
        "raw_total_var_captured": {str(r): round(float(evals_raw[:r].sum() / max(evals_raw.sum(), 1e-12)), 5) for r in ranks},
        "bal_total_var_captured": {str(r): round(float(evals_bal[:r].sum() / max(evals_bal.sum(), 1e-12)), 5) for r in ranks},
        "visit_energy_captured_raw_basis": visit_energy_raw,
        "visit_energy_captured_step_balanced_basis": visit_energy_bal,
        "raw_vs_bal_subspace_mean_cos2": subspace_overlap,
        "top_singular_values_raw_top16": [round(float(x), 4) for x in evals_raw[:16]],
        "top_singular_values_bal_top16": [round(float(x), 6) for x in evals_bal[:16]],
    }, {
        "evecs_raw": evecs_raw,
        "evecs_bal": evecs_bal,
        "evals_raw": evals_raw,
        "evals_bal": evals_bal,
    }
