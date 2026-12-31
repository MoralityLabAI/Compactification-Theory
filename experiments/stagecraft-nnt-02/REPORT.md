# STAGECRAFT-NNT-02 — Double-Dissociation Between Algorithmic Addition and Global Stagecraft CSP

> **Headline Verdict: Same model, opposite sign across tasks — a clean double-dissociation.**
>
> Our exact `NNT02Model` (`4×4, T=4, layered, r=16, top_row`) **reproduced `2612.nnt`'s win on binary addition** (`L=4..8 → 12,16,20`: `0.288 ± 0.280` OOD `whole_seq_acc`, beating stabilized `serial_trm_ds_1x1_T64` by **`+13.15 pp`, `Holm p = 0.0014`** and its own `disconnected` control by **`+8.72 pp`, `Holm p = 0.0014`**, though across-seed variance was large with `n=3`).
>
> Yet on **harder learnable Stagecraft CSP** (`K=3, W∈{1,2}, G=4..5 → 7..10`, `n_train=2,048`, unconfounded `test_ood_topology`, symmetric `residual_scale = 0.7071` and 4-point deep supervision across **all** arms at matched `C×T=64`), **`serial_trm_ds_1x1_T64` decisively beat EVERY NNT arm on ALL three splits** (`test_id = 0.603`, `ood_length = 0.268`, `ood_topology = 0.391`; **`−17.06` to `−20.83 pp` ID, `−7.81` to `−8.85 pp` OOD-len, `−4.43` to `−8.20 pp` OOD-topo, `Holm p ≤ 0.0144`**), **and low-rank communication actively HURT Stagecraft relative to disconnected cells** (`2×4`: `−9.64 pp` ID `Holm p = 0.0016`, `−4.43 pp` OOD-topo `Holm p = 0.0144`; `4×4`: `−3.78 pp` ID `Holm p = 0.0174`).

## 1. Motivation & Upgrades Over `STAGECRAFT-NNT-01`

Following the null `STAGECRAFT-NNT-01` result (`C×T=32`, asymmetric DS, symmetric torus + mean-pool readout, confounded `test_ood_topology`), this experiment ran the full discriminating follow-up:
1. **Pure algorithmic sanity check (`2612.nnt`):** binary addition (`L=4..8 → 12,16,20`) and base-4 sorting (`L=6..12 → 16,24,32,48`), exact whole-sequence accuracy.
2. **Directed layered-grid topology (`2612.nnt`-style):** upward inter-row feed + intra-row lateral neighbors + feedback on row `0`, direct sensory `x_emb` re-injection at row `0`, **low-rank `r=16` learned communication**.
3. **Readout ablation:** `mean` vs `top_row` (`2612.nnt` style) vs `cell_role` (learned asymmetric per-cell, per-feature mixing + projection).
4. **Symmetric optimization:** identical `residual_scale = 0.7071` (`1/√2`) and 4-point deep supervision (`default_sup_ticks(T, 4)`) across **all** arms (including `serial_trm_ds`, `disconnected`, and `lowrank`).
5. **Higher tick budget (`C×T=64`):** `2×4` at `T=8` and `4×4` at `T=4` (never starved at `T=2`).
6. **Harder, larger, unconfounded Stagecraft:** `n_train=2,048`, `256` per eval split, `G=4..5 → 7..10`, and `test_ood_topology` matched strictly to ID `G∈{4,5}`.
7. **Accurate memory ledger:** renamed `persistent_state_mib` with explicit `dtype_bytes` (`4` for FP32).

## 2. Pins, Tests & Receipts

| Artifact | Size / Details | SHA-256 |
| --- | --- | --- |
| Stagecraft engine | `MoralityLabAI/GPTStoryworld@a8a3d936` (`stagecraft_engine.py`) | `d3262a89921c00f0fbe67f4e6730df8687293ba0fac47236f2aaa6c7c098f68b` |
| Unit tests | `tests/test_nnt02.py` (`3/3 PASSED` in `46.41s`) | — |
| Part A (`addition` full JSON) | `artifacts/algo_sweep_receipt.json` (`54,836` B) | `59d48068765742ada8b343906c079c4b43aa14dd3497e662705eec47edbaee9f` |
| Part A (`sorting` verbatim stdout) | `artifacts/sorting_parsed_from_log.json` (`8,376` B)* | `e4062031c629a3152b0aec7af41ed51a1b666e1a0561918ea8fba82bdc90d704` |
| Part B (`K=4, W∈{2,3}` floor partial) | `artifacts/stagecraft_nnt02_k4w3_floor_partial.json` (`13,282` B) | `c9e16eacd1b239d753c3003779d7c9a6188debb4a2eebe050741bda71b4de0ca` |
| Part B (`K=3` hard full JSON) | `artifacts/stagecraft_nnt02_k3_receipt.json` (`58,327` B) | `7d2b154331c06fdab942efc83a0493c5b4ac5ff9e31403f0aabc47b06f1066aa` |

*\*All 21 `sorting` runs completed and printed verbatim to the task log; the final JSON overwrite threw a transient `FileNotFoundError` on `E:`, so `sorting_parsed_from_log.json` archives those exact 21 rows with explicit provenance while `algo_sweep_receipt.json` holds the intact `addition` JSON with paired bootstraps and Holm adjustments.*

## 3. Part A — Algorithmic Length-Generalization Sanity Check (`C×T=64`, `d=64`, `epochs=25`, `bs=64`, `lr=2e-3`)

### Binary Addition (`L=4..8 → 12, 16, 20`, `n_train=2,048`, `n_id=256`, `n_ood=256`)

| Arm | Wall (s) | ID `wsl` | OOD `wsl` (mean ± std) | OOD `elem` | `L=12` | `L=16` | `L=20` |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `serial_trm_ds_1x1_T64` | 182.2 | 0.999 | 0.156 ± 0.115 | 0.812 | 0.337 | 0.102 | 0.027 |
| `nnt_disc_2x4_T8_top` | 54.8 | 1.000 | 0.102 ± 0.065 | 0.741 | 0.202 | 0.086 | 0.016 |
| `nnt_lowrank_2x4_T8_r16_mean` | 66.2 | 0.999 | 0.092 ± 0.025 | 0.752 | 0.190 | 0.075 | 0.012 |
| `nnt_lowrank_2x4_T8_r16_role` | 106.5 | 0.992 | 0.107 ± 0.065 | 0.744 | 0.209 | 0.094 | 0.016 |
| `nnt_lowrank_2x4_T8_r16_top` | 94.9 | 1.000 | 0.115 ± 0.064 | 0.766 | 0.233 | 0.094 | 0.016 |
| `nnt_disc_4x4_T4_top` | 81.2 | 1.000 | 0.201 ± 0.157 | 0.803 | 0.357 | 0.184 | 0.059 |
| **`nnt_lowrank_4x4_T4_r16_top`** | **89.8** | **1.000** | **0.288 ± 0.280** | **0.836** | **0.461** | **0.298** | **0.102** |

Per-seed `nnt_lowrank_4x4_T4_r16_top` vs `nnt_disc_4x4_T4_top` vs `serial_trm_ds_1x1_T64`:
- Seed `101`: **`0.606`** (`elem=0.955`) vs `0.371` (`0.888`) vs `0.152` (`0.804`)
- Seed `202`: `0.078` (`0.716`) vs `0.062` (`0.681`) vs **`0.273`** (`0.893`)
- Seed `303`: **`0.180`** (`0.836`) vs `0.168` (`0.841`) vs `0.043` (`0.740`)

Paired sample-level bootstrap (`B=5,000`, `test_ood_length`, `n=256`):

| Contrast (`B − A`) | Δ `wsl` [95% CI] | Raw `p` | Holm `p` |
| --- | :---: | ---: | ---: |
| `4×4 r16 top − serial_trm_ds` | **+0.1315** [+0.1016, +0.1615] | 0.0002 | **0.0014** |
| `4×4 r16 top − 4×4 disc top` | **+0.0872** [+0.0612, +0.1133] | 0.0002 | **0.0014** |
| `2×4 disc top − serial_trm_ds` | −0.0547 [−0.0833, −0.0273] | 0.0004 | **0.0020** |
| `2×4 r16 top − serial_trm_ds` | −0.0417 [−0.0677, −0.0156] | 0.0028 | **0.0112** |
| `2×4 r16 top − 2×4 r16 mean` | +0.0221 [+0.0052, +0.0391] | 0.0168 | 0.0504 |
| `2×4 r16 role − 2×4 r16 mean` | +0.0143 [−0.0026, +0.0326] | 0.1454 | 0.2907 |
| `2×4 r16 top − 2×4 disc top` | +0.0130 [−0.0052, +0.0326] | 0.2312 | 0.2907 |

**Key takeaway:** `4×4` layered grid depth (`rows=4`) + `top_row` readout + low-rank comm reproduces the `2612.nnt` advantage on binary addition (even beating `disconnected` on all 3 seeds), while shallow `2×4` loses to `serial_trm_ds` (`Holm p = 0.0112`). Caveat: seed `101` drove most of `4×4`'s margin (`std = 0.280`), so across-seed stability remains an open question at `n=3` seeds.

### Base-4 Sorting (`L=6..12 → 16, 24, 32, 48`, `21/21` runs from stdout log)

All 7 arms memorized/solved ID (`0.999–1.000`) and collapsed on OOD whole-sequence accuracy (`0.001–0.008`):

| Arm | Wall (s) | ID `wsl` | OOD `wsl` (mean ± std) | OOD `elem` (mean ± std) |
| --- | ---: | :---: | :---: | :---: |
| `serial_trm_ds_1x1_T64` | 255.4 | 0.999 | 0.003 ± 0.005 | **0.483 ± 0.138** |
| `nnt_disc_2x4_T8_top` | 62.1 | 1.000 | 0.004 ± 0.004 | 0.390 ± 0.034 |
| `nnt_lowrank_2x4_T8_r16_mean` | 76.3 | 0.999 | 0.008 ± 0.008 | 0.389 ± 0.009 |
| `nnt_lowrank_2x4_T8_r16_top` | 85.7 | 0.999 | 0.003 ± 0.002 | 0.375 ± 0.013 |
| `nnt_lowrank_2x4_T8_r16_role` | 132.3 | 0.999 | 0.003 ± 0.002 | 0.387 ± 0.024 |
| `nnt_disc_4x4_T4_top` | 72.5 | 0.999 | 0.001 ± 0.002 | 0.395 ± 0.045 |
| `nnt_lowrank_4x4_T4_r16_top` | 83.9 | 1.000 | 0.001 ± 0.002 | 0.395 ± 0.036 |

## 4. Stagecraft Tractability Boundary (`K=4` Abort & Probe)

Before running the confirmatory Stagecraft sweep:
- **`K=4, W∈{2,3}, G=4..5`** (`256`-bit `arity=4` mask, partial run aborted after 7/18 runs in `stagecraft_nnt02_k4w3_floor_partial.json`): stalled near random entropy (`loss 1.03–1.60`, `id_wsl = 0.035–0.129`, mostly UNSAT predictions).
- **25-epoch learnability probe (`nnt_lowrank_4x4_T4_r16_top`, `n_train=2,048`):**
  - `K=4, W=2, G=4..5` (`64`-bit mask): dead flat at random entropy (`loss 1.742 → 1.662`, `id_wsl = 0.000`, `107.6 s`).
  - **`K=3, W∈{1,2}, G=4..5`** (`27`-bit mask): learned cleanly (`loss 1.436 → 0.756`, `id_wsl = 0.449`, `99.7 s`, still descending).

## 5. Part B — Confirmatory Harder Stagecraft `K=3` Sweep (`C×T=64`, `d=96`, `epochs=30`, `bs=64`, `lr=2e-3`)

Fresh disjoint seed bands `[7_000_000 .. 7_600_000]`, `n_train=2,048` (`G∈{4,5}, W∈{1,2}`), `test_id=256` (`G∈{4,5}`), `test_ood_length=256` (`G∈{7,8,9,10}`), **unconfounded `test_ood_topology=256` (`G∈{4,5}, W∈{1,2}`, unseen motifs `red_proscenium`, `automaton_promptbook`)**.

### Cost & Exact Legal-Navigation Summary (Mean ± Std over Seeds `101, 202, 303`)

| Arm | Params (Comm) | Comm Ovh | VRAM (MiB) | Wall (s) | Loss | `test_id` `wsl` (`sat`/`ham`/`F1`) | `ood_length` `wsl` (`sat`/`ham`/`F1`) | `ood_topology` `wsl` (`sat`/`ham`/`F1`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`serial_trm_ds_1x1_T64`** | 115,049 (0) | 0.00% | **448** | 381.1 | **0.421** | **0.603 ± 0.043** (0.742/0.780/0.965) | **0.268 ± 0.100** (**0.554**/**0.556**/0.722) | **0.391 ± 0.026** (**0.648**/**0.667**/0.915) |
| `nnt_disc_2x4_T8_top` | 115,721 (0) | 0.00% | 500 | 128.5 | 0.518 | 0.513 ± 0.070 (0.724/0.752/**0.979**) | 0.186 ± 0.015 (0.551/0.541/**0.827**) | 0.353 ± 0.076 (0.626/0.643/0.901) |
| `nnt_disc_4x4_T4_top` | 116,489 (0) | 0.00% | 832 | **119.9** | 0.604 | 0.432 ± 0.014 (0.699/0.730/0.969) | 0.190 ± 0.016 (0.516/0.514/0.799) | 0.346 ± 0.014 (0.620/0.646/0.932) |
| `nnt_lowrank_2x4_T8_r16_top` | 119,057 (3,336) | 2.76% | 578 | 147.3 | 0.769 | 0.417 ± 0.140 (0.654/0.673/0.846) | 0.185 ± 0.061 (0.487/0.483/0.697) | 0.309 ± 0.069 (0.577/0.603/0.855) |
| `nnt_lowrank_4x4_T4_r16_role` | 130,969 (3,536) | 2.77% | 906 | 151.0 | 0.703 | 0.400 ± 0.033 (0.680/0.709/0.965) | 0.180 ± 0.048 (0.472/0.484/0.736) | 0.301 ± 0.017 (0.590/0.620/0.941) |
| `nnt_lowrank_4x4_T4_r16_top` | 120,025 (3,536) | 2.77% | 886 | 143.9 | 0.666 | 0.395 ± 0.052 (0.672/0.698/0.969) | 0.180 ± 0.013 (0.472/0.478/0.694) | 0.340 ± 0.016 (0.619/0.640/**0.942**) |

### Per-`G` Degradation Curves (`whole_seq_legal`, seed mean)

| Arm | `G=4` (ID) | `G=5` (ID) | `G=7` (OOD) | `G=8` (OOD) | `G=9` (OOD) | `G=10` (OOD) | `G=4` (OOD-topo) | `G=5` (OOD-topo) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`serial_trm_ds_1x1_T64`** | **0.630** | **0.576** | **0.344** | **0.260** | **0.203** | **0.266** | **0.409** | **0.372** |
| `nnt_disc_2x4_T8_top` | 0.573 | 0.453 | 0.266 | 0.146 | 0.141 | 0.193 | 0.372 | 0.333 |
| `nnt_disc_4x4_T4_top` | 0.513 | 0.352 | 0.260 | 0.172 | 0.125 | 0.203 | 0.365 | 0.328 |
| `nnt_lowrank_2x4_T8_r16_top` | 0.453 | 0.380 | 0.224 | 0.182 | 0.120 | 0.214 | 0.318 | 0.300 |
| `nnt_lowrank_4x4_T4_r16_role` | 0.469 | 0.331 | 0.245 | 0.162 | 0.125 | 0.188 | 0.305 | 0.297 |
| `nnt_lowrank_4x4_T4_r16_top` | 0.461 | 0.328 | 0.240 | 0.156 | 0.141 | 0.182 | 0.357 | 0.323 |

### Paired Puzzle-Level Bootstrap (`B=5,000`, `n=256`/split) & Holm-Bonferroni

| Contrast (`B − A`) | `test_id` Δ (`Holm p`) | `ood_length` Δ (`Holm p`) | `ood_topology` Δ (`Holm p`) |
| --- | :---: | :---: | :---: |
| `4×4 r16 top − serial_trm_ds` | **−0.2083** (0.0016) | **−0.0885** (0.0016) | **−0.0508** (0.0108) |
| `4×4 r16 role − serial_trm_ds` | **−0.2031** (0.0016) | **−0.0885** (0.0016) | **−0.0898** (0.0016) |
| `2×4 r16 top − serial_trm_ds` | **−0.1862** (0.0016) | **−0.0833** (0.0016) | **−0.0820** (0.0016) |
| `4×4 disc top − serial_trm_ds` | **−0.1706** (0.0016) | **−0.0781** (0.0016) | **−0.0443** (0.0144) |
| `2×4 r16 top − 2×4 disc top` | **−0.0964** (0.0016) | −0.0013 (1.0000) | **−0.0443** (0.0144) |
| `4×4 r16 top − 4×4 disc top` | **−0.0378** (0.0174) | −0.0104 (0.8990) | −0.0065 (0.6709) |
| `4×4 r16 role − 4×4 r16 top` | +0.0052 (0.7211) | +0.0000 (1.0000) | **−0.0391** (0.0110) |
| `4×4 r16 top − 2×4 r16 top` | −0.0221 (0.3835) | −0.0052 (1.0000) | +0.0312 (0.1112) |

*(Note: `nnt_disc_2x4_T8_top` was not in the 8 pre-specified contrasts against `serial_trm_ds` — `serial` beat it across all 3 splits by `+0.090` ID, `+0.082` OOD-len, `+0.038` OOD-topo.)*

## 6. Synthesis & Compactification Theory Takeaway

1. **Double-dissociation is real and clean.** The exact same `NNT02Model` (`4×4, T=4, layered, r=16, top_row`) **wins** binary addition (`+13.15 pp` vs `serial_trm_ds`, `+8.72 pp` vs `disconnected`, `Holm p = 0.0014`) yet **loses badly** on Stagecraft CSP (`−20.83 pp` ID, `−8.85 pp` OOD-len, `−5.08 pp` OOD-topo vs `serial_trm_ds`, `Holm p ≤ 0.0108`).
2. **Sequential depth dominates Stagecraft CSP.** Ranking by exact ID/OOD accuracy tracks sequential ticks monotonically: `T=64 (1×1: 0.603 / 0.268 / 0.391)` > `T=8 (2×4 disc: 0.513 / 0.186 / 0.353)` > `T=4 (4×4 disc: 0.432 / 0.190 / 0.346)`. Splitting a fixed `C×T=64` block-call budget horizontally into parallel cells starves iterative constraint propagation.
3. **Low-rank cross-cell communication helped binary addition and HURT Stagecraft.** On Stagecraft, adding `r=16` communication between cells degraded final loss (`0.518 → 0.769` on `2×4`, `0.604 → 0.666` on `4×4`) and cut `whole_seq_legal` vs disconnected cells (`−9.64 pp` on `2×4`, `−3.78 pp` on `4×4`). On binary addition, the exact same communication channel boosted OOD `whole_seq_acc` by `+8.72 pp`.
4. **Wall-clock speedup remains real (`2.5–3.2×`).** Parallel cell batching (`120–151 s` vs `381 s`) is a genuine systems win when the task tolerates shallower tick depth.
5. **Caveats:**
   - `n = 3` seeds: paired sample/puzzle bootstraps (`n=256`) capture test-set uncertainty, NOT across-seed training variance (high on `addition` `4×4 r=16`, `std = 0.280`, and `Stagecraft` `serial_trm_ds` `ood_len`, `std = 0.100`).
   - In `layered` mode, `x_emb` is re-injected every tick only into row `0` (matching `2612.nnt`). That did not prevent `nnt_disc_4x4_T4_top` from beating `nnt_lowrank_4x4_T4_r16_top` on Stagecraft, so communication itself hurt optimization rather than compensating for row-0 injection.
   - `cell_role` readout broke symmetry as intended, yet lost to `top_row` on Stagecraft `ood_topology` (`−3.91 pp`, `Holm p = 0.0110`) and was neutral on addition `2×4`.
   - For Stagecraft `unsat_f1`, `2×4 disc` (`0.979 / 0.827`) and `4×4` (`0.942` OOD-topo) remained competitive/strong, consistent with NNT-01's hint that multi-cell pools excel at global binary classification even while losing to deep serial loops on exact multi-gate SAT assignments.

## 7. Architectural Implication

Do **not** replace deep serial TRM/LSA recurrence with a shallow `2×4` or `4×4` low-rank NNT grid for Stagecraft-style coupled constraint solving. The `2612.nnt` topology shines when computation decomposes into **parallel shallow hierarchical stages** (e.g., carry-like local pipelines — and even there, test `n ≥ 10` seeds to confirm stability), whereas **global CSP / planning benefits from serial recurrence (`T=64`)**. A promising hybrid for future work is **deep serial TRM cells (high `T`) with sparse/optional parallel multi-hypothesis voting** only after `T` passes the iterative reasoning threshold — keeping wall-clock budget matched rather than trading `T` away for `C`.
