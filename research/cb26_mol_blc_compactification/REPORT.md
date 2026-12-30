# CB26-MOL-BLC Technical Report: BLC-Guided Mixture-of-Loops Decomposition on Compactification Bench with Parameter-Compactness Z-Axis

## 1. Overview & Experimental Architecture

`CB26-MOL-BLC` extends **Compactification Bench** (`MoralityLabAI/Compactification-Theory`) with a first-class **3D Parameter-Compactness Z-Axis** (`cb26_zaxis_frontier.py`), applies **`BEHOLDER-HIVE-02` / `BiBAE_Positron` / BLC** mechanistic decomposition to real trained **Mixture-of-Loops (`MoLT`)** models (`MOLT-GOBLIN-03` architecture family), and uses live **`PrimeIntellect/INTELLECT-4-free`** via `https://api.pinference.ai/api/v1/chat/completions` (`$0.00` cost) as an autonomous closed-loop Compactification Bench driver across **four independent reasoning domains**:

1. **Stagecraft** (`BLC-21..24` / `CB22-BLC`): Temporal narrative CSP with paired SAT/UNSAT counterfactual + meaning-preserving rewrite quads (`48` holdout roots = `192` plays; `24` OOD value-combination roots), zero lexical shortcut, exact CSP solver verification.
2. **Sudoku** (`BLC-14..16` / CompactBench `sudoku_trm`): Guaranteed-unique `4×4` constraint grids (`64` holdout roots, `32` OOD 11–12 hole roots, plus Track-C depth extrapolation at $K_{\text{extrap}} = 8 > K_{\text{train}} = 4$), exact row/col/box + uniqueness verifier.
3. **ARC-2 (`ARC-AGI-2`)**: Compositional 2-step grid transformation induction (`64` holdout roots including strictly unseen 2-step compositions; `32` OOD 3-step roots) **plus** `24` SHA-256-pinned real official public `arcprize/ARC-AGI-2` tasks (`fixtures/arc2_official_public.json`), exact pixel-for-pixel verifier.
4. **ARC-3 (`ARC-AGI-3`)**: Interactive turn-based unknown-rule multi-level grid environments matching official `FrameData` (`levels_completed`, `win_levels`) & `GameAction` (`ACTION1..ACTION6`) with zero natural-language instructions across `4` hidden-mechanic families (`key_gate`, `push_switch`, `click_circuit`, `rule_flip_portal`), evaluated via live closed-loop interactive rollouts and official **Relative Human Action Efficiency (`RHAE`)** (`48` holdout roots = `96` levels; `24` OOD roots).

**Compute & Governance Envelope:** `100%` CPU-only (`gpu_vram_mib = 0`, `paid_compute_usd = 0.0`, `protected_sealed_reserves_reads = 0`, fresh CB26 seed band `2610001..2652000` verified `0` collisions with all `13` sealed reserves).

---

## 2. Visual 3D Parameter-Compactness Z-Axis Surfaces & BLC Decomposition

### 2.1 True 3D Frontier `(X = Verified Utility, Y = BLC Causal Fidelity, Z = log2 Parameter Compactness)`
![CB26 3D Compactification Bench Frontier](plots/zaxis_3d_surface_four_domains.png)

### 2.2 Parameter-Compactness Z-Axis Retention Curves (`1×` to `16×`, Holdout Roots, 95% Bootstrap CIs)
![CB26 Z-Axis Retention Curves](plots/zaxis_retention_curves_four_domains.png)

### 2.3 Per-Module BLC Forward/Backward Role Decomposition & Dark-Fiber Codec Audit (`8 B/visit`)
![CB26 BLC Module Decomposition and Dark-Fiber Codec](plots/blc_module_decomposition_and_codec.png)

---

## 3. `MOLT-GOBLIN-03` Architecture Ladder & BLC Module Decomposition

### 3.1 Intact Mixture-of-Loops vs Single-Block / Tied Baselines (`HOLDOUT` & `OOD`)

| Domain | `B_hrm` (`1.00×`, `~43K`, 2-seed) | `J_sequential` (`1.18×`, `~36.5K`) | `C_mix` (`1.18×`, `~36.5K`) | `D_tied` (`2.4×`, `~18K`) | `A_single` (`3.8×`, `~11.5K`) | Structural Finding |
|---|---:|---:|---:|---:|---:|---|
| **`Stagecraft`** | **`0.9375`** (`OOD 0.792`) | `0.1875` (`OOD 0.333`) | `0.7708` (`OOD 0.542`) | `0.2083` (`OOD 0.042`) | `0.0000` (`OOD 0.000`) | Heterogeneous MoL (`B_hrm`/`C_mix`) strictly required (`+93.8 pp` over `A_single`). |
| **`Sudoku`** | `0.7812` (`OOD 0.609`, `K8 0.797`) | `0.7500` (`OOD 0.469`) | `0.7812` (`OOD 0.719`) | `0.7656` (`OOD 0.688`) | **`0.8750`** (`OOD 0.562`) | Homogeneous local peer constraints favor single-loop `A_single` (replicates `MOLT-GOBLIN-03`). |
| **`ARC-2`** | `0.3984` (`OOD 0.016`) | **`0.5312`** (`OOD 0.094`) | `0.4688` (`OOD 0.000`) | `0.2344` (`OOD 0.000`) | `0.2344` (`OOD 0.000`) | Untied sequential composition (`J_sequential`) wins multi-step induction (`+29.7 pp` over `A_single`). |
| **`ARC-3`** | `0.6072` (`OOD 0.500`) | **`0.6491`** (`OOD 0.466`) | `0.5724` (`OOD 0.454`) | `0.4338` (`OOD 0.407`) | `0.4174` (`OOD 0.325`) | Multi-mechanic interactive physics requires untied MoL (`+23.2 pp` RHAE over `A_single`). |

### 3.2 Frozen `B_hrm` BLC Forward–Backward Module Profiles & `8 B/visit` Codec Audit (`DEV`)

| Domain | `CKA` | `grad_cos` | `stale_swap` | `perm_drop` | `DUAL_CORE` Modules (`ab_drop`) | `DARK_REDUNDANT` Modules (`ab_drop`) | `BiBAE_Positron` `F_causal` (`TV`, flips) | `SAE_topk` `F_causal` (`TV`, flips) | `PCA` `F_causal` |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| **`Stagecraft`** | `0.650` | `0.024` | `0.781` | `0.969` | `k=0,1,2` (`+0.969, +0.969, +0.906`) | `k=3` (`+0.094`) | **`0.9864`** (`0.0087`, `0.16%`) | `0.9842` (`0.0039`, `0.16%`) | `0.9860` |
| **`Sudoku`** | `0.715` | `0.006` | `0.667` | `0.562` | `k=0,1,2` (`+0.375, +0.708, +0.750`) | `k=3` (`-0.021`) | **`1.0000`** (`0.0000`, `0.00%`) | `0.9649` (`0.0107`, `0.91%`) | `0.9979` |
| **`ARC-2`** | `0.366` | `0.004` | `0.042` | `0.146` | `k=0,1,3` (`+0.354, +0.229, +0.292`) | `k=2` (`-0.021`) | `0.8659` (`0.1887`, `20.3%`) | **`0.9071`** (`0.1062`, `14.6%`) | `0.8533` |
| **`ARC-3`** | `0.569` | `0.006` | `0.297` | `0.508` | `k=2,3` (`+0.406, +0.438`) | `k=0,1` (`+0.031, +0.070`) | `0.9634` (`0.0087`, `1.56%`) | `0.9655` (`0.0597`, `7.03%`) | **`0.9775`** |

All four domains exported verified `BEHOLDER-HIVE-01` `CAUSAL_MEASURED_TRAJECTORY` shards (`receipts/hive_shards/{stagecraft,sudoku,arc2,arc3}/`, `64` records/shard, `100%` SHA-256 verified). Note the honest domain-specific codec contrast: `BiBAE_Positron` achieved exact `1.0000` (`0.00%` flips) on `Sudoku`, lowest TV (`0.0087`, `6.9×` lower than `SAE_topk`) on `ARC-3`, and top `F_causal` on `Stagecraft`, whereas on low-dark-ratio `ARC-2` (`n_out=8 > k_lat=4`), overcomplete `SAE_topk` had higher `F_causal` (`0.9071 vs 0.8659`).

---

## 4. Live `PrimeIntellect/INTELLECT-4-free` Closed-Loop Driver Campaign (`DEV` Only)

Across `12` live closed-loop Compactification Bench turns (`3` iterations × `4` domains, **`12/12` `status=ok`**, `8.3–27.6 s/turn`, **`$0.00` cost**), `INTELLECT-4-free` inspected only `DEV` BLC module profiles and `DEV` 3D Z-axis receipts, formulated falsifiable hypotheses, tested discriminating `alpha=0` controls, and converged on domain-tailored frozen Z-axis recipes:

| Domain | Iter 1 -> 2 -> 3 `DEV` `HV_3D` | Best `ctrl_dX` (`4×`, BLC vs Fwd) | Frozen Winning `INTELLECT-4` Strategy (`2× / 4× / 8× / 16×`) |
|---|---|---|---|
| **`Stagecraft`** | `0.2713 -> 0.0047 -> 0.2750` | `+0.0000` (Iter 2 dip `-0.0625` diagnosed & recovered) | Keep `2` untied `DUAL_CORE` specialists `[0, 1]` at **both `2×` and `4×`** (`alpha = 0.8 / 0.7`, `kv_frac = 1.0 / 0.9`, `cal = 60`), `1` specialist `[0]` at `8×`, `0` at `16×`. |
| **`Sudoku`** | `0.2018 -> 0.2494 -> 0.2494` | **`+0.1667`** (BLC backward constraint gain!) | Keep `2` untied `DUAL_CORE` specialists `[1, 2]` at **both `2×` and `4×`** (`alpha = 0.55 -> 0.65 -> 0.75 -> 0.85` ramping backward weight with compactness!). |
| **`ARC-2`** | `0.1190 -> 0.1232 -> 0.1355` | **`+0.0208`** (monotonic 3-step hill climb!) | Keep `2` untied specialists `[1, 3]` at `2×` and `4×` (`alpha = 0.75 / 0.65`), switch to `k=0` (`ab=+0.354`) at `8×` (`cal = 80`), fold module `2` (`DARK_REDUNDANT`). |
| **`ARC-3`** | `0.3237 -> 0.2427 -> 0.3061` | **`+0.0431`** (strongest BLC gain on Iter 3!) | Excise `DARK_REDUNDANT` modules `[0, 1]`, lock `DUAL_CORE` specialists `[2, 3]` at `2×` and `4×` (`alpha = 0.80 / 0.75`), retain `[2]` at `8×` with **`adapter_rank_scale = 1.5`, `kv_frac = 1.0`, `alpha = 0.85`** -> `0.486 RHAE` at `8×`! |

---

## 5. Complete Frozen `HOLDOUT` 3D Z-Axis Frontier & $\Delta\text{HV}_{3D}$ Results

### 5.1 Per-Domain Holdout Metrics Across All 9 Methods (`2` Seeds)

| Domain | Method (`Tier`) | `HV_3D` (`Z_param`) | `HV_3D` (`Z_MDL`) | `AUC_Z` | `AUC_Z` (Causal) | Knee `Z*` | `2×` `X` | `4×` `X` (`Y`, `OOD`) | `8×` `X` | `16×` `X` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stagecraft** | `pca_mag_prune_a0` (`A0`) | `0.0021` | `0.0021` | `0.0034` | `0.0000` | `1.00×` | `0.021` | `0.000` (`0.307`, `0.000`) | `0.000` | `0.000` |
| **Stagecraft** | `sae_only_mirage_a0` (`A0`) | `0.0021` | `0.0021` | `0.0034` | `0.0000` | `1.00×` | `0.021` | `0.000` (`0.272`, `0.000`) | `0.000` | `0.000` |
| **Stagecraft** | `blc_mol_decomp_a0` (`A0`) | `0.0046` | `0.0046` | `0.0069` | `0.0000` | `1.00×` | `0.042` | `0.000` (`0.495`, `0.000`) | `0.000` | `0.000` |
| **Stagecraft** | `uniform_tied_a1` (`A1`) | `0.1004` | `0.1004` | `0.1019` | `0.0886` | `1.00×` | `0.615` | `0.010` (`0.717`, `0.000`) | `0.000` | `0.000` |
| **Stagecraft** | `bae_fwd_only_a1` (`A1`) | `0.1231` | `0.1231` | `0.1483` | `0.1107` | `1.00×` | `0.729` | `0.083` (`0.755`, `0.042`) | `0.000` | `0.000` |
| **Stagecraft** | `blc_mol_decomp_a1` (`A1`) | `0.1726` | `0.1726` | `0.2029` | `0.1492` | `2.01×` | `0.917` | `0.156` (`0.802`, `0.042`) | `0.000` | `0.000` |
| **Stagecraft** | **`intellect4_blc_mol_a1` (`A1`)** | **`0.2596`** | **`0.2596`** | **`0.3786`** | **`0.3643`** | **`2.01×`** | **`0.927`** | **`0.677`** (`0.941`, `0.688`) | `0.000` | `0.000` |
| **Stagecraft** | `scratch_small_z` (`C`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.00×` | `0.000` | `0.000` (`0.687`, `0.000`) | `0.000` | `0.000` |
| **Stagecraft** | *`blc_cyborg_hybrid_b` (`B`, +1,280 B)* | *`0.5069`* | *`0.4720`* | *`1.0000`* | *`0.7812`* | *`16.01×`* | *`1.000`* | *`1.000` (`0.848`, `1.000`)* | *`1.000`* | *`1.000`* |
| **Sudoku** | `pca_mag_prune_a0` / `sae_only` (`A0`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.00×` | `0.000` | `0.000` (`0.365`, `0.000`) | `0.000` | `0.000` |
| **Sudoku** | `blc_mol_decomp_a0` (`A0`) | `0.0322` | `0.0322` | `0.0397` | `0.0329` | `1.00×` | `0.234` | `0.000` (`0.450`, `0.000`) | `0.000` | `0.000` |
| **Sudoku** | `uniform_tied_a1` (`A1`) | `0.0652` | `0.0652` | `0.0621` | `0.0568` | `1.00×` | `0.383` | `0.000` (`0.737`, `0.000`) | `0.000` | `0.000` |
| **Sudoku** | `bae_fwd_only_a1` (`A1`) | `0.1474` | `0.1474` | `0.1869` | `0.1768` | `1.99×` | `0.734` | `0.188` (`0.870`, `0.109`) | `0.000` | `0.000` |
| **Sudoku** | `blc_mol_decomp_a1` (`A1`) | `0.1529` | `0.1529` | `0.1935` | `0.1838` | **`1.99×`** | **`0.758`** | `0.195` (`0.879`, `0.078`) | `0.000` | `0.000` |
| **Sudoku** | **`intellect4_blc_mol_a1` (`A1`)** | **`0.2161`** | **`0.2161`** | **`0.3269`** | **`0.3152`** | `1.00×` | `0.719` | **`0.594`** (`0.964`, `0.344`) | `0.031` | `0.000` |
| **Sudoku** | `scratch_small_z` (`C`) | `0.1835` | `0.1835` | `0.2166` | `0.1980` | `1.00×` | `0.516` | `0.516` (`0.947`, `0.250`) | **`0.164`** | `0.000` |
| **Sudoku** | *`blc_cyborg_hybrid_b` (`B`, +1,280 B)* | *`0.5595`* | *`0.5162`* | *`1.0000`* | *`0.8394`* | *`15.99×`* | *`1.000`* | *`1.000` (`0.839`, `1.000`)* | *`1.000`* | *`1.000`* |
| **ARC-2** | `pca_mag_prune_a0` / `sae_only` (`A0`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.00×` | `0.000` | `0.000` (`0.346`, `0.000`) | `0.000` | `0.000` |
| **ARC-2** | `blc_mol_decomp_a0` (`A0`) | `0.0028` | `0.0028` | `0.0052` | `0.0029` | `1.00×` | `0.031` | `0.000` (`0.337`, `0.000`) | `0.000` | `0.000` |
| **ARC-2** | `bae_fwd_only_a1` (`A1`) | `0.0639` | `0.0639` | `0.1060` | `0.0854` | `1.00×` | `0.281` | `0.172` (`0.750`, `0.000`) | `0.000` | `0.008` |
| **ARC-2** | `uniform_tied_a1` (`A1`) | `0.0824` | `0.0824` | `0.1713` | `0.1255` | `1.00×` | `0.250` | `0.195` (`0.728`, `0.000`) | `0.188` | `0.016` |
| **ARC-2** | `blc_mol_decomp_a1` (`A1`) | `0.0591` | `0.0591` | `0.0928` | `0.0728` | `1.00×` | **`0.320`** | `0.102` (`0.690`, `0.016`) | `0.016` | `0.000` |
| **ARC-2** | **`intellect4_blc_mol_a1` (`A1`)** | **`0.1084`** | **`0.1084`** | **`0.2034`** | **`0.1669`** | `1.00×` | `0.297` | **`0.320`** (`0.857`, `0.031`) | `0.141` | `0.000` |
| **ARC-2** | `scratch_small_z` (`C`) | `0.0870` | `0.0870` | `0.1924` | `0.1305` | `1.00×` | `0.234` | `0.234` (`0.698`, `0.000`) | **`0.234`** | **`0.062`** |
| **ARC-2** | *`blc_cyborg_hybrid_b` (`B`, +1,280 B)* | *`0.1047`* | *`0.0998`* | *`0.1930`* | *`0.1595`* | *`1.00×`* | *`0.281`* | *`0.312` (`0.862`, `0.031`)* | *`0.125`* | *`0.000`* |
| **ARC-3** | `pca_mag_prune_a0` (`A0`) | `0.0276` | `0.0276` | `0.0447` | `0.0000` | `1.00×` | `0.021` | `0.021` (`0.296`, `0.000`) | `0.084` | `0.039` |
| **ARC-3** | `sae_only_mirage_a0` (`A0`) | `0.0254` | `0.0254` | `0.0399` | `0.0000` | `1.00×` | `0.021` | `0.021` (`0.297`, `0.000`) | `0.080` | `0.016` |
| **ARC-3** | `blc_mol_decomp_a0` (`A0`) | `0.1184` | `0.1184` | `0.1984` | `0.0786` | `1.00×` | `0.528` | `0.290` (`0.730`, `0.198`) | `0.021` | `0.035` |
| **ARC-3** | `uniform_tied_a1` (`A1`) | `0.1420` | `0.1420` | `0.2608` | `0.0000` | `1.00×` | `0.429` | `0.272` (`0.752`, `0.186`) | `0.229` | `0.147` |
| **ARC-3** | `bae_fwd_only_a1` (`A1`) | `0.2266` | `0.2266` | `0.4004` | `0.0907` | `1.98×` | **`0.570`** | `0.500` (`0.900`, `0.358`) | `0.292` | **`0.245`** |
| **ARC-3** | `blc_mol_decomp_a1` (`A1`) | `0.2204` | `0.2204` | `0.3757` | `0.2432` | `1.98×` | `0.567` | `0.512` (`0.891`, `0.352`) | `0.212` | `0.234` |
| **ARC-3** | **`intellect4_blc_mol_a1` (`A1`)** | **`0.2702`** | **`0.2702`** | **`0.4740`** | **`0.2572`** | **`1.98×`** | `0.561` | **`0.535`** (`0.933`, `0.410`) | **`0.486`** | `0.236` |
| **ARC-3** | `scratch_small_z` (`C`) | `0.1368` | `0.1368` | `0.2717` | `0.0000` | `1.00×` | `0.278` | `0.318` (`0.764`, `0.236`) | `0.271` | `0.218` |
| **ARC-3** | *`blc_cyborg_hybrid_b` (`B`, +1,280 B)* | *`0.2474`* | *`0.2316`* | *`0.4740`* | *`0.2297`* | *`1.98×`* | *`0.561`* | *`0.535` (`0.836`, `0.410`)* | *`0.486`* | *`0.236`* |

### 5.2 Exact 3D Hypervolume Improvement ($\Delta\text{HV}_{3D}(C \mid B)$) & Top Holm-Significant Contrasts (`24/96`, `pH = 0.0480`)

| Domain | $\Delta\text{HV}_{3D}$ (`INTELLECT-4` over `Scratch Small`) | $\Delta\text{HV}_{3D}$ (`INTELLECT-4` over `BAE Fwd`) | $\Delta\text{HV}_{3D}$ (`INTELLECT-4` over `BLC Det`) | $\Delta\text{HV}_{3D}$ (`BLC A0` over `SAE Mirage A0`) | Strongest Holm-Adjusted Holdout Lift (`95%` Paired Root CI) |
|---|---:|---:|---:|---:|---|
| **`Stagecraft`** | **`+0.2596`** | **`+0.1366`** | **`+0.0870`** | `+0.0025` | `INTELLECT-4 vs Scratch @ 2×`: **`+0.9271 [+0.8750, +0.9688]`**; `@ 4×`: **`+0.6771 [+0.5833, +0.7604]`** |
| **`Sudoku`** | **`+0.0527`** | **`+0.0718`** | **`+0.0704`** | **`+0.0322`** | `INTELLECT-4 vs BLC Det @ 4×`: **`+0.3984 [+0.3047, +0.4922]`**; `BLC A0 vs SAE @ 2×`: **`+0.2344 [+0.1719, +0.2969]`** |
| **`ARC-2`** | **`+0.0385`** | **`+0.0451`** | **`+0.0493`** | `+0.0028` | `INTELLECT-4 vs BLC Det @ 4×`: **`+0.2188 [+0.1406, +0.3047]`**; `@ 8×`: **`+0.1250 [+0.0625, +0.2031]`** |
| **`ARC-3`** | **`+0.1336`** | **`+0.0460`** | **`+0.0506`** | **`+0.0983`** | `BLC A0 vs SAE @ 2×`: **`+0.5068 [+0.4290, +0.5844]`**; `INTELLECT-4 vs BLC Det @ 8×`: **`+0.2738 [+0.2137, +0.3381]`** |

---

## 6. Real Official Public `arcprize/ARC-AGI-2` Live `INTELLECT-4-free` Audit (`TIER_D_API_REFERENCE_PROPOSER`)

From `fixtures/arc2_official_public.json` (`24` SHA-256-pinned official tasks), `8` tasks (`4` `training` -> `dev`, `4` `evaluation` -> `holdout`) were audited live via `PrimeIntellect/INTELLECT-4-free`:

| Task ID (`Split`) | Grid Dim | API Status | Shape Match | Exact Match | Cell Acc | Latency (`s`) | Tokens |
|---|---:|---|:---:|:---:|---:|---:|---:|
| `00576224` (`dev`) | `6×6` | `ok` | Yes | **Yes** | **`1.0000`** | `11.8` | `2,869` |
| `007bbfb7` (`dev`) | `9×9` | `ok` | Yes | **Yes** | **`1.0000`** | `18.1` | `6,201` |
| `017c7c7b` (`dev`) | `9×9` | `ok` | Yes | No | `0.8519` | `6.8` | `2,268` |
| `03560426` (`dev`) | `10×10` | `parse_error` (token cap) | No | No | `0.0000` | `27.3` | `8,314` |
| `20270e3b` (`holdout`) | `13×13` | `parse_error` (token cap) | No | No | `0.0000` | `23.7` | `7,898` |
| `28a6681f` (`holdout`) | `10×10` | `parse_error` (token cap) | No | No | `0.0000` | `31.1` | `8,317` |
| `3dc255db` (`holdout`) | `13×13` | `parse_error` (token cap) | No | No | `0.0000` | `33.0` | `9,012` |
| `409aa875` (`holdout`) | `16×16` | `parse_error` (token cap) | No | No | `0.0000` | `30.5` | `11,591` |

`INTELLECT-4-free` solved `2/3` cleanly parsed official `ARC-AGI-2` tasks pixel-for-pixel exact (`00576224`, `007bbfb7`) and `85.2%` cell accuracy on the 3rd (`017c7c7b`), while saturating the `6,000`-token reasoning cap on `>= 10×10` multi-rule evaluation grids — recorded honestly without silent retries or post-hoc filtering.

---

## 7. Unmodified EvalMath Preflight (`bc45006d...`) & Reproduction

- **Unmodified `evalmath_preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150`)**: `28/28` `DEV` contrasts emitted exact `EvalMath/mechinterp-power-report/v2` reports (`13 CALIBRATE_SHAMS`, `10 NO_POSITIVE_PILOT_SIGNAL`, `5 PILOT_EFFECT_BELOW_FLOOR`, `confirmation_authorized = false`). Clearing confirmation requires expanding `DEV` independent sham worlds from `32..48` to `>= 59` before opening any fresh sealed cohort.
- **Reproduction Commands:**
```bash
PYTHONPATH=environments/compactification_bench pytest environments/compactification_bench/tests/test_cb26_zaxis_frontier.py -v
PYTHONPATH=environments/compactification_bench:research/cb26_mol_blc_compactification python -m unittest -v research/cb26_mol_blc_compactification/test_cb26_mol_blc.py
python research/cb26_mol_blc_compactification/generate_manifest.py
```
