# STAGECRAFT-NNT-01 — Shared-Weight NNT vs Fair Serial TRM vs Disconnected-Cell Ablation

> **Verdict: Primary `whole_seq_legal` result is NULL across all 27 pre-specified paired contrasts (every Holm-adjusted `p = 1.0000`, smallest unadjusted `p = 0.1964`).**
>
> Once `serial_trm` (`1×1`, `T=32`) receives fair depth-stabilizing residual scaling (`1/√2`) and deep supervision (`sup_ticks = (8, 16, 24, 32)`), its dramatic deficit from the unscaled 1-seed CPU pilot disappears completely (`test_id = 0.513 ± 0.018`, highest of all 9 arms). Multi-cell NNT (`2×4`, `4×4`) delivers a real **2.0–2.4× wall-clock speedup** on the RTX 3050 (`36.4–45.4 s` vs `88.4 s`), modest directional lifts on **secondary** metrics (`constraint_sat_rate` and `unsat_f1` on OOD splits), and low-rank communication (`r=8/16`, `1.4–2.8%` FLOP overhead) matches or edges full-rank dense `d×d` communication (`8.45%` FLOP overhead) — **but communication shows no reliable advantage over the disconnected-cell control (`r=0`) on `whole_seq_legal`.**

## 1. Motivation & Pins

Following Hamdi & Sasano (Dec 2026), *"Neural Network of Transformers"* (`2612.nnt`, https://www.alphaxiv.org/abs/2612.nnt), which reports large whole-sequence algorithmic gains for a shared-block 8×8 grid of persistent communicating latent states over single-state looped transformers, this study tests whether **communication topology** — rather than extra recurrence or depth-optimization failure — drives compositional compactification on exact Stagecraft encounter graphs under matched FLOPs and small-GPU memory budgets.

| Artifact / Pin | Value |
| --- | --- |
| Stagecraft engine | `MoralityLabAI/GPTStoryworld@a8a3d936` (`stagecraft_engine.py`, SHA-256 `d3262a89921c00f0fbe67f4e6730df8687293ba0fac47236f2aaa6c7c098f68b`) |
| Keyring seed | `STAGECRAFT-NNT-01-20261230` (deterministic dev keyring) |
| Hardware | RTX 3050 Laptop 4 GB (FP32 for confirmatory sweep; CPU-only for initial pilot) |
| GPU sweep receipt | `artifacts/gpu_sweep_receipt.json` (`STAGECRAFT-NNT-01/gpu_sweep/v1`, finished `2026-12-31T01:19:36+08:00`, `64,307` bytes, SHA-256 `65db723536cc938885d676c361ff2f608e34249d62964908e2de32686fdab071`) |
| CPU pilot receipt | `artifacts/cpu_pilot_receipt.json` (`STAGECRAFT-NNT-01/cpu_pilot/v1`, `7,633` bytes, SHA-256 `170833b1202b145da01d568fcce2e6d3bf6b34135dab03d379c20230002b11bd`) |
| Unit tests | `tests/test_nnt_stagecraft.py` (`3/3` passed before pilot & sweep: disjoint splits & gold oracle `1.0`, exact matched block FLOPs/params & `G=3..7` length equivariance, zero comm params in disconnected vs non-zero comm gradients in low-rank) |

## 2. Dataset, Encoding & Exact Legal-Navigation Scorer

Each puzzle is encoded **losslessly and length-equivariantly** (no absolute gate-position embeddings) as `L = G + M` graph nodes (`G` gate nodes + `M` rule nodes, `NODE_FEAT_DIM = 33`: `[is_gate, is_rule, arity/3, W/3, deg/6, is_even_gate, 27 allowed-tuple mask bits]` for `K=3`, `arity ≤ 3`). Attention uses a learned `NUM_EDGE_TYPES = 9` pairwise incidence bias (`0=none`, `1=gate_self`, `2=rule_self`, `3..5=rule→gate slot 0..2`, `6..8=gate→rule slot 0..2`).

Fresh disjoint seed bands (`[4_000_000 .. 4_700_000]`) with zero overlap verified by assertion:

| Split | `n` | Seed start | `G` distribution | `W` distribution | Motifs | `L = G + M` (mean) | `unsat` count (%) |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| `train` | 640 | `4,000,000` | `{3: 320, 4: 320}` | `{1: 320, 2: 320}` | `venetian_clockwork` (320), `jacobean_alchemist` (320) | `[6, 14]` (`7.82`) | 162 (`25.3%`) |
| `test_id` | 128 | `4,200,000` | `{3: 64, 4: 64}` | `{1: 64, 2: 64}` | `venetian_clockwork` (64), `jacobean_alchemist` (64) | `[6, 14]` (`7.78`) | 35 (`27.3%`) |
| `test_ood_length` | 128 | `4,400,000` | `{5: 44, 6: 44, 7: 40}` | `{1: 64, 2: 64}` | `venetian_clockwork` (64), `jacobean_alchemist` (64) | `[10, 17]` (`12.81`) | 34 (`26.6%`) |
| `test_ood_topology` | 128 | `4,600,000` | `{4: 44, 5: 44, 6: 40}` | `{1: 64, 2: 64}` | `red_proscenium` (64), `automaton_promptbook` (64) | `[8, 16]` (`10.64`) | 33 (`25.8%`) |

Exact scoring (`score_legal_navigation`):
- For `unsat` puzzles: credit `1.0` iff `pred_unsat == 1` (`unsat_tp`).
- For unique-solution SAT puzzles: predicting `unsat` scores `0.0` (`unsat_fp`); otherwise verify every constraint tuple against `allowed_tuples`. `whole_seq_legal = 1.0` iff **all** constraints are satisfied simultaneously; `constraint_sat_rate` is the satisfied fraction; `hamming_gate_acc` is the fraction of gates matching the unique gold solution.

## 3. Architecture & Matched-Compute / Memory Accounting

All 9 arms share **one** Pre-LN relational Transformer block `B_θ` (`d_model=96`, `n_heads=4`, `ff_mult=4`, `111,012` shared block params) and execute **exactly `C × T = 32` block calls** (`116,391,936` block FLOPs/sample at reference `seq_len=16`):

- **`serial_trm_ds_1x1_T32`**: 1 cell × 32 sequential ticks, `residual_scale = 0.7071` (`1/√2`), deep supervision at ticks `(8, 16, 24, 32)` with linearly increasing weights `[1, 2, 3, 4] / 10`.
- **`nnt_disc_{2x4_T4, 4x4_T2}`**: `C ∈ {8, 16}` persistent cells × `T ∈ {4, 2}` ticks, `comm_rank = 0` (**zero inter-cell parameters or message passing** — pure recurrence/multi-state ensemble control).
- **`nnt_lowrank_{2x4_T4, 4x4_T2}_r{4,8,16}`**: 2D torus 4-neighbor communication `m_i = Σ_{j∈N(i)} w_ij U_r(V_r(z_j))` with learned masked softmax weights `w_ij`, gated residual `LN(z_i + tanh(α_i) m_i)`.
- **`nnt_dense_4x4_T2`**: full-rank `d×d` neighbor message projection (`comm_rank = -1`).

Training config (identical across all 27 runs): FP32, `epochs=35`, `batch_size=32`, AdamW `lr=1.5e-3`, `weight_decay=0.01`, cosine decay to `0.05×`, grad clip `1.0`, loss `CE(gates) + 0.5 * CE(unsat)`, seeds `(101, 202, 303)`.

### Projected 5 GB VRAM Scaling (`d=512, L=256, B=4, r=16`, BF16, 64 block calls)

| Config | Cells `C` | Ticks `T` | `C × T` | Persistent State (MiB) | Sync Tick Act. (MiB) | Low-Rank Comm Params | Fits 5 GB w/ Overhead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `serial_1x1` | 1 | 64 | 64 | 1.0 | 16.0 | 0 | Yes |
| `nnt_2x4` | 8 | 8 | 64 | 8.0 | 128.0 | 16,448 | Yes |
| `nnt_4x4` | 16 | 4 | 64 | 16.0 | 256.0 | 16,640 | Yes |
| `nnt_8x8` | 64 | 1 | 64 | 64.0 | 1,024.0 | 20,480 | Yes |

*(Note: in `compute_cost_ledger` during the FP32 sweep, `dtype_bytes=4` was passed, so the raw JSON key `persistent_state_mib_bf16` records FP32 MiB — `0.1875`, `1.5`, and `3.0 MiB` for `1×1`, `2×4`, and `4×4` at `B=32, L=16, d=96`. Actual BF16 state bytes are half those figures.)*

## 4. Lesson from the 1-Seed CPU Pilot vs Fair Confirmatory Sweep

In the initial unscaled 1-seed CPU pilot (`d=48, train=160, test=48/split, epochs=12, C×T=32`), naive `serial_trm_1x1_T32` without residual scaling or deep supervision severely under-trained (`loss 1.48 → 1.20`, `test_id wsl = 0.0417`, `ood_len = 0.0000`, `ood_topo = 0.0208`), making every NNT arm look dramatically better (`0.2083–0.2917` ID, `0.0625–0.1458` OOD-len, `0.0417–0.1667` OOD-topo). Even there, `nnt_disc_2x4_T4` (`0.2500` ID, `0.1667` OOD-topo) largely matched `nnt_lowrank_2x4_T4_r8` (`0.2708` ID, `0.1458` OOD-topo).

Adding standard depth-32 stabilization (`residual_scale = 0.7071` + deep supervision) in the confirmatory RTX 3050 sweep **completely erased** the serial TRM deficit — underscoring why naive deep-loop baselines inflate apparent NNT advantages.

## 5. Confirmatory 3-Seed RTX 3050 Results (Mean ± Std over Seeds `101, 202, 303`)

### Cost, Runtime & Training Loss Ledger

| Arm | Grid | `T` | Total Params | Comm Params | Comm FLOP Ovh | Peak VRAM (MiB) | Mean Wall (s) | Max Temp (°C) | Mean Final Loss |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial_trm_ds_1x1_T32` | `1×1` | 32 | 115,049 | 0 | 0.00% | 116 | 88.39 | 81 | 0.1123 |
| `nnt_disc_2x4_T4` | `2×4` | 4 | 115,721 | 0 | 0.00% | 162 | 39.21 | 87 | 0.0390 |
| `nnt_lowrank_2x4_T4_r4` | `2×4` | 4 | 116,753 | 1,032 | 0.69% | 194 | 44.84 | 87 | 0.0468 |
| `nnt_lowrank_2x4_T4_r8` | `2×4` | 4 | 117,521 | 1,800 | 1.38% | 194 | 45.36 | 87 | 0.0492 |
| `nnt_lowrank_2x4_T4_r16` | `2×4` | 4 | 119,057 | 3,336 | 2.76% | 196 | 44.73 | 87 | 0.1207 |
| `nnt_disc_4x4_T2` | `4×4` | 2 | 116,489 | 0 | 0.00% | 166 | 36.37 | 87 | 0.1390 |
| `nnt_lowrank_4x4_T2_r8` | `4×4` | 2 | 118,489 | 2,000 | 1.38% | 174 | 38.51 | 87 | 0.1616 |
| `nnt_lowrank_4x4_T2_r16` | `4×4` | 2 | 120,025 | 3,536 | 2.76% | 176 | 38.52 | 87 | 0.1868 |
| `nnt_dense_4x4_T2` | `4×4` | 2 | 126,169 | 9,680 | 8.45% | 170 | 38.41 | 87 | 0.2433 |

*(Note: NNT arms hit `87°C` during checks at epochs 10/20/30, which can insert up to 8 s cooldown pauses per hit; even including any cooldown, multi-cell arms ran **2.0–2.4× faster** than serial `T=32` because parallelizing `B × C` inside a single block call beats 32 sequential Python/CUDA launches.)*

### Exact Legal-Navigation Evaluation (`n = 128` per split)

| Arm | `test_id` `wsl` | `test_id` `sat` / `ham` / `F1` | `ood_length` `wsl` | `ood_length` `sat` / `ham` / `F1` | `ood_topology` `wsl` | `ood_topology` `sat` / `ham` / `F1` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `serial_trm_ds_1x1_T32` | **0.513 ± 0.018** | 0.655 / 0.680 / 0.676 | 0.211 ± 0.021 | 0.410 / 0.396 / 0.512 | 0.211 ± 0.014 | 0.441 / 0.444 / 0.560 |
| `nnt_disc_2x4_T4` | 0.490 ± 0.030 | 0.665 / 0.692 / 0.709 | 0.224 ± 0.009 | 0.409 / 0.422 / 0.543 | 0.221 ± 0.018 | 0.452 / 0.451 / 0.564 |
| `nnt_lowrank_2x4_T4_r4` | 0.495 ± 0.024 | 0.648 / 0.686 / 0.723 | 0.232 ± 0.009 | 0.450 / 0.447 / 0.579 | **0.224 ± 0.025** | 0.486 / 0.468 / 0.616 |
| `nnt_lowrank_2x4_T4_r8` | 0.510 ± 0.047 | **0.667** / 0.689 / 0.722 | 0.211 ± 0.014 | 0.462 / 0.460 / 0.582 | **0.224 ± 0.030** | 0.466 / 0.466 / 0.559 |
| `nnt_lowrank_2x4_T4_r16` | 0.497 ± 0.037 | 0.660 / **0.700** / 0.735 | 0.221 ± 0.037 | 0.454 / 0.454 / 0.613 | 0.219 ± 0.028 | **0.491** / 0.468 / 0.626 |
| `nnt_disc_4x4_T2` | 0.456 ± 0.051 | 0.626 / 0.662 / 0.699 | 0.242 ± 0.014 | 0.463 / 0.459 / **0.627** | 0.214 ± 0.027 | 0.472 / 0.469 / 0.623 |
| `nnt_lowrank_4x4_T2_r8` | 0.474 ± 0.012 | 0.643 / 0.694 / 0.762 | 0.229 ± 0.020 | 0.453 / 0.446 / 0.598 | 0.201 ± 0.045 | 0.474 / **0.473** / **0.634** |
| `nnt_lowrank_4x4_T2_r16` | 0.448 ± 0.039 | 0.625 / 0.688 / **0.763** | **0.250 ± 0.014** | **0.482** / **0.466** / 0.622 | 0.214 ± 0.016 | 0.477 / 0.466 / 0.613 |
| `nnt_dense_4x4_T2` | 0.432 ± 0.048 | 0.615 / 0.664 / 0.757 | 0.232 ± 0.033 | 0.467 / 0.460 / 0.618 | 0.214 ± 0.009 | 0.466 / 0.463 / 0.626 |

*(Metrics: `wsl` = `whole_seq_legal`, `sat` = `constraint_sat_rate`, `ham` = `hamming_gate_acc`, `F1` = `unsat_f1`. Bold indicates column best point estimate; differences on `wsl` are NOT statistically significant.)*

## 6. Paired Puzzle-Level Bootstrap (`B = 5,000`) & Holm-Bonferroni (`whole_seq_legal`)

Seed-averaged puzzle indicators (`n = 128` paired puzzles per split) across all 9 pre-specified contrasts × 3 splits (`27` tests total). **Every single Holm-adjusted p-value is `1.0000`**, and every 95% CI spans zero:

| Contrast (`B − A`) | `test_id` Δ [95% CI] (`p`) | `ood_length` Δ [95% CI] (`p`) | `ood_topology` Δ [95% CI] (`p`) |
| --- | --- | --- | --- |
| `2×4 r4 − 2×4 disc` | +0.0052 [−0.0339, +0.0469] (0.901) | +0.0078 [−0.0208, +0.0365] (0.735) | +0.0026 [−0.0287, +0.0313] (1.000) |
| `2×4 r8 − 2×4 disc` | +0.0208 [−0.0260, +0.0677] (0.449) | −0.0130 [−0.0417, +0.0156] (0.485) | +0.0026 [−0.0313, +0.0365] (1.000) |
| `2×4 r16 − 2×4 disc` | +0.0078 [−0.0365, +0.0547] (0.830) | −0.0026 [−0.0260, +0.0208] (1.000) | −0.0026 [−0.0365, +0.0287] (1.000) |
| `4×4 r8 − 4×4 disc` | +0.0182 [−0.0208, +0.0599] (0.429) | −0.0130 [−0.0391, +0.0130] (0.451) | −0.0130 [−0.0469, +0.0182] (0.537) |
| `4×4 r16 − 4×4 disc` | −0.0078 [−0.0443, +0.0287] (0.792) | +0.0078 [−0.0130, +0.0287] (0.635) | +0.0000 [−0.0313, +0.0339] (1.000) |
| `4×4 dense − 4×4 r16` | −0.0156 [−0.0599, +0.0260] (0.551) | −0.0182 [−0.0443, +0.0026] (0.202) | +0.0000 [−0.0287, +0.0287] (1.000) |
| `2×4 r8 − serial_trm_ds` | −0.0026 [−0.0495, +0.0443] (1.000) | +0.0000 [−0.0260, +0.0260] (1.000) | +0.0130 [−0.0313, +0.0599] (0.643) |
| `4×4 r8 − serial_trm_ds` | −0.0391 [−0.0938, +0.0182] (0.196) | +0.0182 [−0.0104, +0.0495] (0.310) | −0.0104 [−0.0417, +0.0208] (0.619) |
| `2×4 disc − serial_trm_ds` | −0.0234 [−0.0703, +0.0260] (0.404) | +0.0130 [−0.0130, +0.0391] (0.452) | +0.0104 [−0.0287, +0.0521] (0.704) |

*(Note: Holm adjustment within each split gives `1.0000` for all 27 entries.)*

## 7. Honest Interpretation & Limitations

1. **No evidence that inter-cell communication drives `whole_seq_legal` compactification here.** At matched `C × T = 32` block calls, neither `2×4` nor `4×4` communicating NNT beat either its own `disconnected` ablation (`r=0`) or properly stabilized `serial_trm_ds` (`1×1`, `T=32`). That is a sharp negative result — **both controls were indispensable**.
2. **Real engineering win: throughput & low-rank sufficiency.** Multi-cell layouts achieved `2.0–2.4×` faster training wall time on the RTX 3050 by batching `B × C` cells synchronously (`36–45 s` vs `88.4 s`), at only `46–80 MiB` extra VRAM. Within `4×4`, dense `d×d` comm (`8.45%` FLOP overhead, final loss `0.2433`) showed **no benefit** over low-rank `r=16` (`2.76%` FLOP overhead, final loss `0.1868`, `ood_len Δ = -0.0182`, `p = 0.202`).
3. **Directional secondary-metric trade-off (exploratory, unadjusted).** `4×4` and `2×4` arms trained to slightly higher `unsat_f1` (`0.722–0.763` ID, `0.613–0.634` OOD vs `0.676` / `0.512–0.560` for `serial_trm_ds`) and higher `ood_length`/`ood_topology` `constraint_sat_rate` (`0.450–0.491` vs `0.410–0.441`), while `4×4` lagged slightly in-distribution (`loss 0.139–0.243` vs `0.039–0.049` for `2×4` and `0.112` for `serial_trm_ds`) — consistent with `T=2` being too few ticks for `4×4` to iteratively solve SAT gates from scratch, yet acting as a stronger parallel voting pool for global UNSAT classification and partial constraint satisfaction.
4. **Methodological caveats:**
   - Only `serial_trm_ds` used `residual_scale = 0.7071` and deep supervision `(8,16,24,32)`; NNT arms used `residual_scale = 1.0` and final-tick loss (reasonable at `T=2,4`, though asymmetric).
   - `test_ood_topology` shifts both motif (`red_proscenium`, `automaton_promptbook`) and length (`G ∈ {4,5,6}` vs `{3,4}` train), so it mixes motif + partial length shift.
   - `K=3`, `W ∈ {1,2}`, `d=96`, `n_train=640`, and `3` seeds give moderate power (`~±3–5 pp` half-widths on paired CIs). Small `2–3 pp` topology gains cannot be ruled out, and the task may be bounded by global constraint search (no backtracking/readout scratchpad) rather than communication bandwidth across cells.
   - Mean-pooling cells at readout (`z_cells.mean(dim=1)`) also encourages ensemble averaging, reducing pressure on cells to specialize and pass distinct state.

## 8. Recommended Next Discriminating Test

Before scaling NNT to larger Stagecraft/LLM budgets:
- Increase puzzle hardness (`K=4`, `W=2..3`, `G=4..5 → 7..10`) and train size (`n_train ≥ 2,000`) with **cell-specific readout or asymmetric role slots** (instead of symmetric mean pooling), matching `residual_scale` and deep supervision across all arms, and adding **more ticks** (`T=4, 8`) for `2×4`/`4×4` rather than starving `4×4` at `T=2`.
- Separately test pure **algorithmic length extrapolation** (sorting/addition as in `2612.nnt`) on the same codebase to confirm whether the low-rank torus comm reproduces Hamdi & Sasano's win when the underlying algorithm genuinely decomposes across parallel persistent states.
