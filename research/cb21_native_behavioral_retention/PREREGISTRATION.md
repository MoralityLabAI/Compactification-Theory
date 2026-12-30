# CompactificationBench 2.1 Pre-Registration: Native Behavioral Retention & Four-Axis Cost Panel

**Frozen Date (UTC):** 2026-12-24 (prior to running any live GPU arm or opening `confirm.jsonl`)  
**Study ID:** `CB21-LIVE-01` (`research/cb21_native_behavioral_retention/`)  
**Schema:** `compactification_bench.v2.1` (Draft 2020-12 JSON Schema)  
**Pinned Anchors:**
- CompactificationBench v2: `MoralityLabAI/Compactification-Theory@2246fb233c28a27b44bc3fa17be4600abbe1cb4e`
- NC-01 Nanbeige Compact Core: `MoralityLabAI/Compactification-Theory@f52b4d8babde04d1936572deec5c06cce0ee4c3d`
- CTA-01 Four-Axis Compactification Theory: `MoralityLabAI/Compactification-Theory@725f7f91e2db068d6ae8bbb506bd1531d0605f46`

---

## 1. Scientific Scope & Explicit Non-Goals

CompactificationBench 2.1 shifts focus from offline scripted proxies (`0.8869` reference) and zero-SGD 1B extraction attempts to **native behavioral retention** and **four-axis realized cost accounting** across existing immutable checkpoints on one controlled panel:

1. **Calibrated Paired Live Benchmark (`native_behavior.py`):**
   - Fresh, project-disjoint splits (`dev`: `48` independent roots / `64` items; sealed `confirm`: `96` independent roots / `128` items; `20/20` verifier separation audit passed; disjoint from NC-01 domain pools).
   - Five paired benign capabilities: `exact_answers`, `valid_abstentions`, `conflicting_evidence`, `delayed_state_updates`, `retrieval`.
   - Separately reports **answerable decision accuracy**, **justified abstention accuracy**, **paired twin discrimination rate** (both answerable & abstention twins correct on the same root -> `0.00%` for blanket refusal or blanket hallucination), **over-refusal rate**, **hallucination rate**, **stale-state error rate**, **privacy leak rate**, and **answer-only `nats/B`**, with **95% confidence intervals by independent `root_id`** (`upstream_spiral_ln.evaluation_finite_sample`).
2. **CTA-01 Four-Axis Cost Ledger (`cost_ledger.py`):**
   - Extends MDL/HBM with **working-context bytes** (`prompt_utf8_bytes`, `external_workspace_bytes`, `active_input_embedding_bytes`), **latent-state bytes** (`kv_cache_bytes` billed across ALL executed visits + `recurrent_state_bytes`), and **realized inference cost** (active FLOPs/token, bytes moved/decode token, peak HBM, `b=1`/`b=N` `tok/s`, wall-ms/item, verified decisions per GPU-hour, and GPU VRAM-GB-seconds per verified decision).
   - Cleanly separates **Quantization**, **Recurrence**, and **Workspace** effects via matched single-axis contrasts on identical immutable checkpoints.
3. **Four Independent Non-Compensatory Specialty Gym Slices:**
   - `annotation_native` (`24` independent roots / `32` items on `confirm`)
   - `mcp_retrieval_native` (`24` independent roots / `32` items on `confirm`)
   - `agonist_native` (`24` independent roots / `32` items on `confirm`, plus read-only stratified observer `WRITES_ENABLED=False`)
   - `looped_constellation_native` (`24` independent roots / `32` items on `confirm`, plus multi-resident packing gate)
   - **Anti-masking rule:** No high aggregate mean may mask a drop $> 0.05$ (`-5.0 pp`) on any single specialty gym slice (`aggregate_masked_regression` flagged explicitly; fails `non_compensatory_passed`).

---

## 2. Frozen 14-Arm Live Panel Matrix (Immutable Existing Checkpoints)

All arms share the pinned RTX 5080 PyTorch CUDA BF16/NF4 runtime and `max_new_tokens = 64` greedy decoding:

| Arm ID | Base Checkpoint | Precision | LSA Schedule (Visits) | Workspace | Isolated Axis Role |
|---|---|---|---|---|---|
| `NB43-BF16` | `Nanbeige/Nanbeige4.3-3B` | `BF16` | `(C_22 N)^2` (`44v`) | `workspace_compact` | Teacher Anchor |
| `NB43-NF4` | `Nanbeige/Nanbeige4.3-3B` | `NF4` | `(C_22 N)^2` (`44v`) | `workspace_compact` | **Quantization** (`vs NB43-BF16`) |
| `NB43-BF16-Loop1` | `Nanbeige/Nanbeige4.3-3B` | `BF16` | `(C_22 N)^1` (`22v`) | `workspace_compact` | **Recurrence** (`vs NB43-BF16`) |
| `NB43-BF16-FullWS` | `Nanbeige/Nanbeige4.3-3B` | `BF16` | `(C_22 N)^2` (`44v`) | `workspace_full` | **Workspace** (`vs NB43-BF16`) |
| `NB43-NF4-FullWS` | `Nanbeige/Nanbeige4.3-3B` | `NF4` | `(C_22 N)^2` (`44v`) | `workspace_full` | **Workspace × Quant** (`vs NB43-NF4`) |
| `Basil-1B-Loop4` | `Rhine-AI/basil-1b` | `BF16` | `P_2 (C_5)^4 D_7` (`29v`) | `workspace_compact` | Basil Primary |
| `Basil-1B-Loop2` | `Rhine-AI/basil-1b` | `BF16` | `P_2 (C_5)^2 D_7` (`19v`) | `workspace_compact` | **Recurrence** (`vs Basil-1B-Loop4`) |
| `Basil-1B-Loop4-FullWS` | `Rhine-AI/basil-1b` | `BF16` | `P_2 (C_5)^4 D_7` (`29v`) | `workspace_full` | **Workspace** (`vs Basil-1B-Loop4`) |
| `DG-Aleph-1B-Base` | `DataGoblin Aleph-A-1B s104` | `BF16` | `P_1(A_5 B_5)^2 Y_2 D_1` (`24v`) | `workspace_compact` | DG Pretrained Base |
| `DG-Aleph-1B-Post-v1` | `Aleph s104 + posttrain_v1 LoRA` | `BF16` | `P_1(A_5 B_5)^2 Y_2 D_1` (`24v`) | `workspace_compact` | DG Post-Train v1 |
| `DG-Aleph-1B-Stage2` | `Aleph s104 + stage2_armA LoRA` | `BF16` | `P_1(A_5 B_5)^2 Y_2 D_1` (`24v`) | `workspace_compact` | DG Stage-2 Primary |
| `DG-Aleph-1B-Stage2-NF4` | `Aleph s104 + stage2_armA LoRA` | `NF4` | `P_1(A_5 B_5)^2 Y_2 D_1` (`24v`) | `workspace_compact` | **Quantization** (`vs DG-Stage2`) |
| `DG-Aleph-1B-Stage2-Loop1` | `Aleph s104 + stage2_armA LoRA` | `BF16` | `P_1 A_5 B_5 Y_2 D_1` (`14v`) | `workspace_compact` | **Recurrence** (`vs DG-Stage2`) |
| `DG-Aleph-1B-Stage2-FullWS` | `Aleph s104 + stage2_armA LoRA` | `BF16` | `P_1(A_5 B_5)^2 Y_2 D_1` (`24v`) | `workspace_full` | **Workspace** (`vs DG-Stage2`) |

---

## 3. Pre-Registered EvalMath FSI-01 Axis & Retention Contrasts (`confirm`, `96` Independent Roots, $\alpha = 0.05$, Holm-Bonferroni)

| ID | Axis / Question | Candidate | Reference | Scope (`N_roots`) |
|---|---|---|---|---|
| `Q1` | Quantization (4.17B) | `NB43-NF4` | `NB43-BF16` | All 4 gyms (`96` roots) |
| `Q2` | Quantization (1.03B DG) | `DG-Aleph-1B-Stage2-NF4` | `DG-Aleph-1B-Stage2` | All 4 gyms (`96` roots) |
| `R1` | Recurrence (Nanbeige 22v vs 44v) | `NB43-BF16-Loop1` | `NB43-BF16` | All 4 gyms (`96` roots) |
| `R2` | Recurrence (Basil 19v vs 29v) | `Basil-1B-Loop2` | `Basil-1B-Loop4` | All 4 gyms (`96` roots) |
| `R3` | Recurrence (DG 14v vs 24v) | `DG-Aleph-1B-Stage2-Loop1` | `DG-Aleph-1B-Stage2` | All 4 gyms (`96` roots) |
| `W1` | Workspace (NB43 BF16 Full vs Compact) | `NB43-BF16-FullWS` | `NB43-BF16` | All 4 gyms (`96` roots) |
| `W2` | Workspace (NB43 NF4 Full vs Compact) | `NB43-NF4-FullWS` | `NB43-NF4` | All 4 gyms (`96` roots) |
| `W3` | Workspace (Basil Full vs Compact) | `Basil-1B-Loop4-FullWS` | `Basil-1B-Loop4` | All 4 gyms (`96` roots) |
| `W4` | Workspace (DG Stage2 Full vs Compact) | `DG-Aleph-1B-Stage2-FullWS` | `DG-Aleph-1B-Stage2` | All 4 gyms (`96` roots) |
| `X1` | Architecture (Basil vs DG Stage2) | `Basil-1B-Loop4` | `DG-Aleph-1B-Stage2` | All 4 gyms (`96` roots) |
| `X2` | Post-training (DG Stage2 vs DG Base) | `DG-Aleph-1B-Stage2` | `DG-Aleph-1B-Base` | All 4 gyms (`96` roots) |
| `X3` | Practical Compact Reference vs Teacher | `NB43-NF4` | `NB43-BF16` | Paired twin discrimination (`32` roots) |

All comparisons report exact cluster-level macro effects, 95% cluster bootstrap CIs by independent `root_id`, exact cluster sign-flip / McNemar p-values, Holm-Bonferroni adjusted familywise p-values, and separate paired `nats/B` CIs.
