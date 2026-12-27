# FATE-ANNEAL-01 — Compositional Extrapolation & Annealed Supervision (RTX 3050)

**Status:** Completed within the `08:00` Manila envelope (`07:03` Manila finish; RTX 3050 idle at `0 MiB / 4096 MiB`).
- **Completed:** Phase 1 (Faith & Fate ports + Stagecraft narrative CSP + fresh zero-leak root-disjoint splits + QUBO exact-enumeration qualification & ablations + `12/12` passing unit tests) **AND** Phase 2 GPU runs for all **3 frozen baselines** (`30m_q1_ord__base`, `30m_q2_ord__base`, `stock_qwen08b__base`, plus `16` matched visit-indexed activations each for the SAE/BAE corpus) **AND** matched-token-budget LoRA comparison **`30m_q1_ord__A_uniform` vs `30m_q1_ord__C_qubo_sa`**.
- **Queued (not completed before `07:05` Manila soft stop after waiting for `BAE-CORPUS-01` until `04:31` Manila):** `30m_q1_ord__B_greedy`, `30m_q2_ord × {A_uniform, B_greedy, C_qubo_sa}`, `stock_qwen08b × {A_uniform, B_greedy, C_qubo_sa}`, and `stock_qwen08b__q1_loop44_zeroshot`. See [`artifacts/gpu_queue_state.json`](artifacts/gpu_queue_state.json).

---

## 1. Exact Pins, Checkpoint Custody & Confound Matrix

Recorded in [`pins/manifest.json`](pins/manifest.json) (all 3 local safetensors verified exact byte-size + SHA-256 pre- and post-run; `base_weights_unchanged = true` on every eval and train receipt):

| Arm | Revision / Origin | LSA Schedule | Visits | Weights Bytes | SHA-256 |
|---|---|---|---:|---:|---|
| `stock_qwen08b` | `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` | `Q0: P4 A4 B4 M4 C8` | 24 | 1,746,942,600 | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |
| `30m_q1_ord` | `QWEN-GIMME-02/30M/Q1_ord_step610` (`29,988,864` pos, `6,267,303` sup tok) | `Q1: P4 A4^4 B4^2 M4^2 C8` | 44 | 1,504,827,520 | `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` |
| `30m_q2_ord` | `QWEN-GIMME-02/30M/Q2_ord_step610` (`29,988,864` pos, `6,267,303` sup tok) | `Q2: P4 ((A4)^2 B4 M4)^2 C8` | 44 | 1,504,827,520 | `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` |

- **Confound matrix:** `30m_q2_ord vs 30m_q1_ord` = `UNCONFOUNDED_MATCHED_30M_POST_TRAINING`; `Q1/Q2 vs stock_qwen08b` = `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING`.
- **Upstream pins:** `nouhadziri/faith-and-fate@1e90edb54b4ed0fa150259a72c994b0fee90d388`, `MoralityLabAI/GPTStoryworld@a8a3d9365b784dc5a44d0313344ccf08d6902cff` (`storyworlds/stagecraft`), `MoralityLabAI/BPD@a43a67314de04ad2c67d409cde6724f998d4907e` (PR #449), `MoralityLabAI/EvalMath@dc5a0d28b731c2d25cfff02d5b08ec0062767577` (MAM-02), `MoralityLabAI/DataGoblin@af53fb3ff549e753a115a687f8c36dee51268d66`, Pasin et al. (IIR 2024, `IIR2024-PCGF.pdf`).
- **Resource envelope compliance:** Never displaced `BAE-CORPUS-01-3050-OVERNIGHT-20261227` (nor follow-up `observer_tournament.py` / `live_replay_3050.py`); waited until `04:31` Manila (`0 MiB` idle). All GPU runs used BF16 base + FP32 LoRA/A_log/norm/RoPE, collision-free `VisitIndexedCache` (`top1_match=True` on all 3 arms), chunked 64-token `lm_head` CE, and `ThermalGuard` (peak VRAM `1662 MiB` eval / `2326 MiB` train on 4096 MiB RTX 3050; max temp `87°C`).

---

## 2. Fresh Zero-Leak Dataset & Upstream Bug Fixes (`data/manifest.json`)

Fresh seed band `[2_100_000 .. 2_909_999]` (`0` overlap with prior `50k..1.19M` bands & sealed reserves; `0` cross-split overlap on `root_id`, normalized prompt, and canonical input signature; `100%` oracle/self-parse verified; `100%` of `train_pool` fits `<= 469` tokens).

| Split | Items | Roots | Held-Out Complexity Bands & Graph Motifs |
|---|---:|---:|---|
| `train_pool` | 456 | 456 | ID bands & motifs + 60 disjoint replay roots |
| `dev` | 76 | 38 | Rewrite pairs (ID bands & motifs) |
| `test_id` | 128 | 64 | Rewrite pairs (ID bands & motifs) |
| `test_ood_motif` | 136 | 68 | Entire unseen motifs: `3×1 carry_chain`, DP `{tie_break, all_nonpos, alternating_sign}`, Einstein `ordered_skip`, Stagecraft `{red_proscenium, automaton_promptbook}` |
| `test_ood_band` | 124 | 62 | Entire unseen bands: mult `{3×2, 3×3, 4×2}`, DP `n∈{6,7,8}`, Einstein `{3×3, 4×2}`, Stagecraft `W=2, G∈{4,5}` |
| `eval_replay` | 24 | 24 | Disjoint retention slice (`clearance`, `redacted UNKNOWN`, `mod_arith`) |

Upstream Faith & Fate `@1e90edb5` bugs fixed and documented:
1. `multiplication/graph_error_analysis.py:91` (`exp_add` summed node value instead of parent values).
2. `dynamic_programming/graph_error_analysis.py:157` (`compute_depth_graph` used `len(str(x))` instead of `len(x)`).
3. `compute_width` computes max BFS distance rather than topological antichain width (we compute and report both).

---

## 3. CPU QUBO Selector Qualification & Ablations (`artifacts/selector/selector_receipt.json`)

- **Exact brute-force enumeration (`N = 10, 12, 14, 16`):** `energy_gap = 0.00e+00` on **4/4** sizes (`1,024`–`65,536` states).
- **Test-leak blocking:** Enforced by hard guard + unit test (`test_qubo_blocks_non_train_leak`); `test_set_files_opened = []`.
- **Target budget:** `28,046` exact Qwen3.5 completion tokens (`50%` of `train_pool`); target replay tokens: `1,310`.

| Selector | `n` | Comp Tok | Replay Tok | Raw Feas | Final Feas | Edits | Runtime (s) | Mean `v_i` |
|---|---:|---:|---:|---|---|---:|---:|---:|
| `A_uniform` | 255 | 28,074 | 1,286 | True | True | 0 | 0.0027 | 0.4336 |
| `B_greedy` | 346 | 27,787 | 1,316 | True | True | 0 | 6.8414 | 0.4129 |
| `C_qubo_sa` | 215 | 28,065 | 1,136 | False | True | 1 | 2.5414 | 0.4659 |
| `C_qubo_batch80_ablation` | 241 | 28,044 | 1,210 | True | True | 0 | 1.6246 | 0.4586 |
| `D_bcos_only_ablation` | 191 | 28,245 | 1,116 | False | True | 11 | 2.8053 | 0.4717 |
| `E_no_value_ablation` | 211 | 28,042 | 1,136 | False | True | 1 | 2.2364 | 0.4649 |
| `F_no_redundancy_ablation` | 256 | 28,065 | 1,357 | True | True | 0 | 2.5761 | 0.4511 |
| `G_sa_short_ablation` | 219 | 28,037 | 1,158 | True | True | 0 | 0.2345 | 0.4649 |

Note: `B_greedy` exhibits classic knapsack short-item bias (`n=346`, `DP=18` vs `A_uniform`'s `48` and `C_qubo_sa`'s `42`). `D_bcos_only_ablation` required `11` replay-quota repair edits (`raw replay_err = 0.3672`), vs `1` edit for `C_qubo_sa` (`raw replay_err = 0.1550`, `final replay_err = 0.1328`, `budget_err = 0.0007`). Jaccard overlap `A_uniform vs C_qubo_sa = 0.3467`.

---

## 4. GPU Frozen Baselines & Matched Adapter Results (`artifacts/analysis/analysis_summary.json`)

Evaluation slice: `--stratified-pairs-per-task 2` keeping full `eval_replay=24` (`n=72` items/model: `16 test_id + 16 test_ood_motif + 16 test_ood_band + 24 eval_replay`, rewrite pairs preserved intact, greedy decoding, non-truncating dynamic cap `1.25×gold + 24`).

| Model | `eval_replay` | `test_id` (`f / tr / p`) | `test_ood_motif` (`f / tr / p`) | `test_ood_band` (`f / tr / p`) | `t1 / t2 / t3` (overall) | Rewrite Agree | Mean Gen Tok | Eval Wall |
|---|---:|---|---|---|---|---:|---:|---:|
| `stock_qwen08b__base` | 0.125 | 0.125 / 0.000 / 0.00 | 0.000 / 0.000 / 0.00 | 0.062 / 0.000 / 0.00 | 0.292 / 0.000 / 0.000 | 0.958 | 196.5 | 967s |
| `30m_q1_ord__base` | 0.458 | 0.188 / 0.000 / 0.12 | 0.125 / 0.000 / 0.12 | 0.125 / 0.000 / 0.00 | 0.236 / 0.000 / 0.000 | 0.875 | 86.8 | 790s |
| `30m_q2_ord__base` | 0.333 | 0.125 / 0.000 / 0.06 | 0.250 / 0.000 / 0.06 | 0.000 / 0.000 / 0.00 | 0.250 / 0.000 / 0.000 | 1.000 | 174.5 | 1528s |
| `30m_q1_ord__A_uniform` | **0.667** | 0.062 / 0.258 / **0.75** | 0.000 / 0.290 / **0.75** | 0.000 / **0.295** / **0.75** | 0.390 / 0.109 / 0.035 | **0.958** | 94.7 | 1054s |
| `30m_q1_ord__C_qubo_sa` | 0.625 | **0.125** / **0.355** / 0.62 | **0.125** / **0.368** / 0.62 | 0.000 / 0.266 / 0.69 | **0.313** / 0.119 / 0.023 | 0.833 | 96.1 | 1018s |

(`f` = exact final accuracy, `tr` = verified transition accuracy `(correct+type2)/n_nodes`, `p` = scratchpad parse success.)

### Per-Task Breakdown (Non-Replay Splits: `final / transition / parse`)

| Model | `dynamic_programming` | `einstein` | `multiplication` | `stagecraft` |
|---|---|---|---|---|
| `stock_qwen08b__base` | 0.000 / 0.000 / 0.00 | 0.000 / 0.000 / 0.00 | 0.250 / 0.000 / 0.00 | 0.000 / 0.000 / 0.00 |
| `30m_q1_ord__base` | 0.000 / 0.000 / 0.00 | 0.000 / 0.000 / 0.00 | **0.583** / 0.000 / 0.00 | 0.000 / 0.000 / 0.33 |
| `30m_q2_ord__base` | 0.000 / 0.000 / 0.00 | 0.000 / 0.000 / 0.00 | 0.500 / 0.000 / 0.00 | 0.000 / 0.000 / 0.17 |
| `30m_q1_ord__A_uniform` | 0.000 / 0.269 / 0.50 | 0.000 / **0.479** / 1.00 | 0.083 / **0.374** / 0.50 | 0.000 / 0.000 / **1.00** |
| `30m_q1_ord__C_qubo_sa` | **0.250** / **0.404** / 0.50 | 0.000 / 0.433 / 1.00 | 0.083 / 0.356 / 0.50 | 0.000 / **0.125** / 0.58 |

### Paired Root-Level Uncertainty (Bootstrap `B=5000`, Sign-Flip + Holm-Bonferroni)

| Contrast | Split / Metric | `Δ (B − A)` | 95% CI | `p` (`Holm` for tournament) | Verdict |
|---|---|---:|---|---:|---|
| `Q2_base − Q1_base` (UNCONFOUNDED) | `all_eval / final` (`n=24`) | −0.0208 | `[−0.1458, +0.0833]` | 1.0000 | **INCONCLUSIVE** |
| `Q2_base − Q1_base` (UNCONFOUNDED) | `ood_combined / final` (`n=16`) | +0.0000 | `[−0.1563, +0.1250]` | 1.0000 | **INCONCLUSIVE** |
| `Q2_base − Q1_base` (UNCONFOUNDED) | `eval_replay / final` (`n=24`) | −0.1250 | `[−0.3333, +0.0833]` | 0.4483 | **INCONCLUSIVE** |
| `Q1_base − Stock_base` (CONFOUNDED) | `eval_replay / final` (`n=24`) | +0.3333 | `[+0.1667, +0.5417]` | 0.0092 | Higher (confounded by 30M SFT) |
| `Q2_base − Stock_base` (CONFOUNDED) | `eval_replay / final` (`n=24`) | +0.2083 | `[+0.0417, +0.3750]` | 0.0672 | Directional (confounded) |
| `Q1_C_qubo_sa − Q1_A_uniform` | `ood_combined / final` (`n=16`) | +0.0625 | `[+0.0000, +0.1563]` | Holm 0.5031 | **INCONCLUSIVE** (directional) |
| `Q1_C_qubo_sa − Q1_A_uniform` | `ood_combined / trans` (`n=16`) | +0.0248 | `[−0.0478, +0.0959]` | Holm 0.5361 | **INCONCLUSIVE** (directional) |

### Cost Accounting & MAM-02 Frontier (`artifacts/analysis/*.svg`)

| Adapter | Sup Tok | Steps | Final NLL | Selector (s) | Train (s) | Charged Hr | ΔOOD / Hr | ΔRetention | MAM-02 Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `30m_q1_ord__A_uniform` | 28,074 | 32 | 0.1936 | 0.0027 | 1,543.95 | 0.4289 | −0.2915 | **+0.2084** | ADMITTED (Pareto) |
| `30m_q1_ord__C_qubo_sa` | 28,065 | 27 | **0.0331** | 2.5414 | **1,340.15** | **0.3730** | −0.1676 | +0.1667 | ADMITTED (Pareto) |

Rejected candidate counts: `A_uniform` rejected `0` unverified + `201` unselected; `C_qubo_sa` rejected `0` unverified + `241` unselected. Both adapters are **Pareto-nondominated** under MAM-02 (floors: `retention >= 0.40`, `rewrite_agreement >= 0.50`): `A_uniform` leads retention (`0.667`), rewrite agreement (`0.958`), and `ood_band` transition accuracy (`0.295`), while `C_qubo_sa` leads `ood_final` (`0.0625`), `ood_motif` transition (`0.368`), deep-chain DP (`d=12/15/18`: `0.50/0.125/0.50` exact vs `0.00`), lower `type1` error rate (`0.313` vs `0.390`), and lower wall cost (`0.373h` vs `0.429h`).

### Honest Scientific Verdict & Open Limitations

1. **Frozen recurrence effect (`Q2 vs Q1`, unconfounded):** **Inconclusive** on accuracy (`Δ = −0.021` overall, `0.000` OOD), while `Q2` emitted **2.0× more tokens** (`12,567` vs `6,248`) due to zero-shot repetition loops on deep OOD prompts.
2. **1-epoch LoRA syntax-vs-accuracy Faith & Fate effect:** Both adapters boosted `eval_replay` retention (`+16.7` to `+20.8` pts), `parse_ok` (`0.00–0.12 → 0.62–0.75`), and `verified_transition_accuracy` (`0.000 → 0.26–0.37`), yet **decreased `multiplication` exact match (`0.583 → 0.083`)** because switching from direct guessing to explicit carry scratchpads triggers cascading `type1 → type2` errors after only 1 epoch (~30 optimizer steps).
3. **Annealed selection (`C_qubo_sa vs A_uniform` on `Q1`):** **Directionally favorable** on `OOD final` (`+0.0625`), `OOD transition` (`+0.0248`), `DP` (`0.25 vs 0.00`), `type1` error rate (`0.313 vs 0.390`), and charged wall time (`−13.0%`), **but statistically inconclusive** (`Holm p > 0.50`, `n=16` OOD roots).
4. **Why recurrence × selection interaction is still UNKNOWN:** Only `Q1 × {A_uniform, C_qubo_sa}` finished before the `07:05` Manila soft stop after waiting for `BAE-CORPUS-01`. To separate recurrence from selection rigorously, run the remaining queued cells (especially `Q1__B_greedy`, `Q2 × {A, B, C}`, and `Stock × {A, B, C}`) with larger eval slices (`--stratified-pairs-per-task 6+` or full splits) and `epochs=2–3`.

---

## 5. Key Artifacts

- SVG degradation curves: [`degradation_depth_final_acc.svg`](artifacts/analysis/degradation_depth_final_acc.svg), [`degradation_depth_node_acc.svg`](artifacts/analysis/degradation_depth_node_acc.svg), [`degradation_depth_transition_acc.svg`](artifacts/analysis/degradation_depth_transition_acc.svg)
- Full statistics & MAM-02 JSON: [`artifacts/analysis/analysis_summary.json`](artifacts/analysis/analysis_summary.json)
- Selector & exact-enumeration receipts: [`artifacts/selector/selector_receipt.json`](artifacts/selector/selector_receipt.json)
- Visit-indexed baseline activations (untracked binary `.npz`, local on `E:`): `artifacts/evals/activations/{30m_q1_ord__base,30m_q2_ord__base,stock_qwen08b__base}_visit_acts.npz` (`16` items each, `fp16`)
- Adapter weights (untracked binary `.safetensors`, local on `E:`): `artifacts/adapters/{30m_q1_ord__A_uniform,30m_q1_ord__C_qubo_sa}/adapter.safetensors`
- Adapter & eval receipts: `artifacts/adapters/*/train_receipt.json`, `artifacts/evals/receipt_*.json`, `artifacts/evals/preds_*.jsonl`
