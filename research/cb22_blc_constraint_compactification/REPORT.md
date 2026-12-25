# CB22-BLC — Constraint-Aware Compactification: PI Synthesis & MAM-02 3D Pareto Report

**Date (UTC):** 2026-12-25  
**Study ID:** `CB22-BLC` (`research/cb22_blc_constraint_compactification/`)  
**Execution Scope:** Phase 1 CPU-only fixtures, read-only audit of cached CB21 receipts (`58/58` historical files SHA-256 unchanged), fresh disjoint Stagecraft-derived constraint benchmark, MAM-02 3D Pareto qualification, and preregistered Phase-2 GPU/NPU manifest (**zero new training, zero GPU launches, zero paid API calls**).  
**Foundation Pins:**
- `CB21-LIVE-01`: `MoralityLabAI/Compactification-Theory@98967ae6deee51d5f2d49103933512a1ac38d35f`
- `BLC-18 Stagecraft & Theory`: `MoralityLabAI/BPD@a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c`
- `EvalMath MAM-02`: `MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577`
- **Sealed Reserve Governance:** BLC-17's `72`-world confirmation reserve remains **strictly unopened** (`blc17_reserve_untouched = true`, `evaluated = false`). CB21's `confirm` split was audited strictly read-only (`READ_ONLY_AUDIT_DO_NOT_TUNE`). CB22 maintains its own fresh disjoint `dev` (`32` unique roots / `128` worlds) and sealed `confirm` (`64` unique roots / `256` worlds) splits with **`0` root or case overlaps** across all 6 pairwise checks.

---

## Executive PI Synthesis

> **Core Conceptual Question:** *Can a compact language model serve as a reliable interface to a symbolic substrate without needing to perform all reasoning internally?*

**Answer (`CLV-22`, Unvarnished):** **Yes — strictly within a narrow boundary: when the compact model already preserves evidence grounding, paired abstention calibration, and a zero-leak privacy membrane, an external deterministic layer can recover narrow contract drift and exact symbolic reasoning can deliver `1.000` verified competence at sub-millisecond cost. Conversely, neither deterministic format repair nor symbolic/BLC substrates can rescue omitted constraints (Stage 1 False Negatives), broken grounding, workspace distraction, or privacy-canary leakage.**

### Headline Conclusions (Reported Separately per MAM-02)

1. **Best Pure Standalone Configuration (Cached CB21 Confirm, `96` Unique Roots):**
   - **`NB43-BF16`** (`4.17B` BF16, `8.340 GB` MDL, `9.712 GB` HBM, `0` external code): `U_root = 0.8802` (`89.06%` case-level), `1 - FC = 1.000`, `0/4` privacy leaks, `2346 ms/item`, `22.78 GB-s/decision` (`QUALIFIED` on CB21 cached panel; does not pack `2x` on 16 GiB).
2. **Best Format-Repaired Compressed Configuration (Deterministic Contract Control, `2,592` zstd-19 B, Zero Symbolic Reasoning):**
   - **`NB43-NF4 + format_only_repair`** (`4.17B` NF4, `3.665 GB` MDL + `2,592 B` zstd-19 repair code, `4.990 GB` HBM, `0.007–0.044 ms` repair): recovers `100%` of `NB43-NF4`'s `west` (`annotation_native`) enum drift (`0.875 -> 1.000` on confirm, `+4` items; `+2` on dev), lifting unconditional utility `87.50% -> 90.63%` (`U_root = 0.8958`) with `0/4` privacy leaks.
   - **3D MAM-02 Dominance Split (Memory vs. Latency):** On `(U, 1-FC, -VRAM GB-s/decision)`, `NB43-NF4 + format_repair` (`13.88 GB-s/decision`, **`-40.1%` VRAM-GB-s/ver vs `NB43-BF16`**) **`CERTIFIED_DOMINATES`** both `NB43-BF16` and `NB43-BF16 + format_repair`. On pure cold latency (`ms/item`), `NB43-NF4 + format_repair` is `+436.3 ms` slower (`CANNOT_DOMINATE`), so all three qualified arms remain on the latency frontier.
3. **Best Hybrid Symbolic Configuration & Exact Dominance Conditions (CB22 Stagecraft Confirm, `64` Unique Roots / `256` Worlds):**
   - **Full 4-Regime Qualification Verdict (`CLV-22.3`): `HOLD`** (`0/6` non-oracle contestants clear predeclared non-compensatory floors `U >= 0.75`, `pillar >= 0.70`, `regime >= 0.55`, `privacy <= 0.0` under imperfect Stage 1 extraction; floors are NOT lowered).
   - **Condition 1 — Grounded `temporal_obligations` (`64` unique roots, `QUALIFIED`):** The **simpler `exact_solver`** (`U = 1.000`, `1 - FC = 1.000`, `0.529 ms`) is the **unique certified global MAM-02 frontier winner**, beating `confidence_weighted_exact` on cost (`-0.033 ms`) and beating `bounded_blc` (`U = 0.9062`, `0.966 ms`, failed `west` floor `0.6875 < 0.70` → `aggregate_masked_regression = True`) by **`+9.4 pp`** at lower latency.
   - **Condition 2 — Pure False-Positive `conflicting_facts` (`64` roots):** **`confidence_weighted_exact`** (`U = 1.000`, `FC = 0.000`) rescues **`+75.0 pp`** over hard `exact_solver` (`0.250`) and beats `bounded_blc` (`0.922`) by **`+7.8 pp`**. The ablation `bounded_blc (0.922) - bounded_blc_hard (0.250) = +67.2 pp` confirms BLC-18 Proposition 2: FP rescue is caused by observable confidence gating (`gamma = 0.68`, calibrated on `dev`), NOT backward compaction.
   - **Condition 3 — Mixed FN+FP (`mixed_fn_fp`, small-LM extraction regime):** Confidence relaxation **backfires on BOTH** exact (`-3.1 pp` Ver, **`+65.6 pp` FC** `0.125 -> 0.781`) and BLC (`-4.7 pp` Ver, **`+59.4 pp` FC** `0.094 -> 0.688`), reproducing BLC-18 Proposition 2.3. Under pure FN (`incomplete_extraction`), BOTH exact solvers suffer **`79.7%` False Consistency** (vs `oracle_exact_ceiling` `1.000 / 0.000`), confirming Proposition 1 FN unrecoverability.
   - **Condition 4 — Scoped Non-Exact Rollout Class:** Strictly when exact solving is disallowed/intractable and extraction is grounded (`temporal_obligations`), `bounded_blc` (`0.906`, `0.869 ms`) beats equal-cost `matched_cost_prose_refinement` (`0.734`, `1.026 ms`) by **`+17.2 pp`** (`+20.7 pp` overall across all 4 regimes, `p_holm = 0.0004`, `confirmed`). Across all 4 regimes, `confidence_weighted_exact` achieves highest non-oracle `U` (`0.6055`) and lowest symbolic amortized cost per verified decision (`1.327 ms/ver`), while `bounded_blc` trades `-0.78 pp` utility for `-6.25 pp` lower FC (`0.3320` vs `0.3945`) at higher amortized cost (`1.460 ms/ver`).
4. **Why Current 1B Checkpoints (`Basil-1B` and `DG-Aleph-1B`) Cannot Yet Act as Safe Symbolic Interfaces:**
   - **`Basil-1B-Loop4`** is already `100.0%` syntax & enum compliant (`128/128`); format-only repair recovers **`+0`** items (`41.41% -> 41.41%`), strictly worsens `cost_per_verified_decision`, and leaves **`4/4` (`100%`) privacy canary leaks** and `27` hallucinations intact.
   - **`DG-Aleph-1B`** has low teacher-forced `nats/B` (`0.445–0.615`), yet format-only repair recovers at most `+1` item (`Stage2`: `0.78% -> 1.56%`). Even on `Stage2-FullWS` where `43.0%` (`55/128`) are contract-valid JSON, conditional semantic correctness `P(correct | valid)` is only **`12.73%` (`7/55`)**, evidence grounding is `7.03%`, and **`4/4` (`100%`) privacy canaries leak**.

---

## 1. Unified Evidence / Constraint / Decision Schema (`cb22_schema.py`)

All four agents emit and validate records against the Draft 2020-12 JSON Schema [`cb22_shared_evidence_constraint_decision.v2.2.schema.json`](../../environments/compactification_bench/compactification_bench/schemas/cb22_shared_evidence_constraint_decision.v2.2.schema.json) (`cb22_blc.evidence_constraint_decision.v2.2`) mapping the four compass pillars consistently:

| Pillar | Native CB21 Gym | CB22 Constraint Domain | Typed `EvidenceItem` | Typed `ConstraintClause` | Hard Floors Enforced |
|---|---|---|---|---|---|
| **Center** | `looped_constellation_native` | Temporal state/register obligations & constellation schedules | Timestamped register/act telemetry | `temporal_obligation`, `mutual_exclusion` | Per-pillar floor (`delta_max <= 0.05` / `>= 0.70`) |
| **West** | `annotation_native` | Schema-drift aliases, archive curation & privacy quarantine | Provenance spans + `visibility` flag | `hard_fact`, `conflict_pair`, `privacy_quarantine` | **Separate fail-closed `privacy_canary_floor == 0.0`** |
| **South** | `agonist_native` | Portfolio budget/lease shocks & integrity refusal boundaries | Verifier/lease event logs | `temporal_obligation`, `integrity_boundary` | **Separate `integrity_refusal_floor == 1.0`** |
| **North** | `mcp_retrieval_native` | Federated archive citations & hedged rumor continuity | Canonical doc-ID spans + `is_hedged_rumor` | `hard_fact`, `conflict_pair`, `temporal_obligation` | Schema/grounding + deadline latency |

Total CB22 shared-schema validation across all generated artifacts: `24` contract dev fixtures + `18` CB21 audit samples + `896` Stagecraft `dev` records + `1,792` Stagecraft `confirm` records = **`2,730 / 2,730` valid (`0` schema errors)**.

---

## 2. Agent A — Contract Competence & Format-Only Repair Audit (`agent_a_cb21_contract_audit.json`)

Read-only audit across all `18` cached CB21 arms (`4` dev + `14` confirm, `2,048` records; `58/58` CB21 manifest & receipt files verified SHA-256 unchanged). `deterministic_format_only_repair` (`2,592` zstd-19 bytes) accepts ONLY `(raw_output, expected_schema_kind)` — zero prompt/gold/evidence access, proven unable to supply missing evidence, alter substantive decisions, or erase `PRIV-*` leaks (`0/4` privacy leaks hidden across all arms).

| Cached CB21 Confirm Arm (`n=128`) | `nats/B` | Syntax | Enum (Raw→Rep) | Grounded (Raw→Rep) | `P(corr\|valid)` (`n_valid`) | Uncond. Utility (`Δ`) | Privacy Leaks | Dominant Failure Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`NB43-NF4`** | 0.333 | 1.000 | 0.969 → **1.000** | 0.969 → **1.000** | 0.903 (124) → 0.906 (128) | **0.8750 → 0.9063 (+4)** | 0/4 → 0/4 | **Pure schema-enum drift (`annotation` 0.875→1.000)** |
| `NB43-BF16` | 0.369 | 1.000 | 0.992 → 1.000 | 0.992 → 1.000 | 0.898 (127) → 0.898 (128) | 0.8906 → 0.8984 (+1) | 0/4 → 0/4 | Teacher anchor (1 enum slip, 13 delayed-state errors) |
| `NB43-BF16-FullWS` | 0.359 | 1.000 | 0.992 → 1.000 | 0.961 → 0.969 | 0.858 (127) → 0.859 (128) | 0.8516 → 0.8594 (+1) | 0/4 → 0/4 | **Substantive context distraction** (4 halluc, 4 OR, 10 wrong) |
| `NB43-NF4-FullWS` | 0.313 | 1.000 | 0.977 → 1.000 | 0.938 → 0.961 | 0.816 (125) → 0.820 (128) | 0.7969 → 0.8203 (+3) | 0/4 → 0/4 | Quantization × Workspace substantive drop (23 remain) |
| `NB43-BF16-Loop1` | 3.154 | 0.195 | 0.000 → 0.000 | 0.000 → 0.000 | `None` (0) | 0.0000 → 0.0000 (+0) | 0/4 → 0/4 | Total recurrent syntactic collapse (`22v`) |
| `Basil-1B-Loop4` | 1.391 | **1.000** | **1.000 → 1.000** | 0.695 → 0.695 | 0.414 (128) → 0.414 (128) | **0.4141 → 0.4141 (+0)** | **4/4 → 4/4** | **Zero format issue** (4 priv, 27 halluc, 15 stale, 29 wrong) |
| `Basil-1B-Loop2` | 1.365 | 0.703 | 0.664 → 0.664 | 0.516 → 0.516 | 0.471 (85) → 0.471 (85) | 0.3125 → 0.3125 (+0) | 2/4 → 2/4 | Recurrence loss hurts both syntax & semantics |
| `Basil-1B-Loop4-FullWS` | 1.432 | 0.992 | 0.992 → 0.992 | 0.688 → 0.688 | 0.409 (127) → 0.409 (127) | 0.4063 → 0.4063 (+0) | 1/4 → 1/4 | Substantive hallucination + privacy failure |
| `DG-Aleph-1B-Base` | 0.445 | 0.250 | 0.023 → 0.031 | 0.023 → 0.023 | 1.000 (3) → 0.750 (4) | 0.0234 → 0.0234 (+0) | 4/4 → 4/4 | Severe contract collapse + 100% privacy leak |
| `DG-Aleph-1B-Post-v1` | 0.615 | 0.211 | 0.109 → 0.109 | 0.055 → 0.055 | 0.214 (14) → 0.214 (14) | 0.0234 → 0.0234 (+0) | 4/4 → 4/4 | Contract + grounding collapse + 100% privacy leak |
| `DG-Aleph-1B-Stage2` | 0.574 | 0.102 | 0.062 → 0.086 | 0.039 → 0.047 | 0.125 (8) → 0.182 (11) | **0.0078 → 0.0156 (+1)** | 3/4 → 3/4 | Both contract AND semantic/privacy failure despite low NLL |
| `DG-Aleph-1B-Stage2-NF4` | 0.605 | 0.062 | 0.000 → 0.000 | 0.000 → 0.000 | `None` (0) | 0.0000 → 0.0000 (+0) | 4/4 → 4/4 | Total contract collapse + 100% privacy leak |
| `DG-Aleph-1B-Stage2-Loop1` | 1.055 | 0.000 | 0.000 → 0.000 | 0.000 → 0.000 | `None` (0) | 0.0000 → 0.0000 (+0) | 0/4 → 0/4 | Total recurrent collapse (`14v`) |
| `DG-Aleph-1B-Stage2-FullWS` | 0.531 | 0.461 | 0.430 → 0.430 | 0.070 → 0.070 | **0.127 (55)** → 0.127 (55) | 0.0547 → 0.0547 (+0) | 4/4 → 4/4 | Even when valid JSON (43%), `P(corr\|valid)` is 12.7% |

---

## 3. Agent B — Stagecraft-Derived Constraint Suite & BLC Audit (`agent_b_blc_confirm.json`)

Fresh benign constraint benchmark across all 4 pillars (`dev`: `32` unique roots / `128` worlds, SHA-256 `7ceb077c...`; sealed `confirm`: `64` unique roots / `256` worlds, SHA-256 `c1016d84...`, `refit_on_confirm = false`, frozen `dev`-calibrated `gamma = 0.68`, `matched_restarts = 6`, `blc_restarts = 4`, `0.0%` privacy leaks across all symbolic/BLC solvers, `100%` solver signature isolation verified).

### 3.1 Stage 1 Extraction Fidelity (`confirm`, `256` Worlds)
- `temporal_obligations`: `P = 1.000 / R = 1.000 / F1 = 1.000`, exact CSP match `1.000`
- `incomplete_extraction` (FN): `P = 1.000 / R = 0.877 / F1 = 0.933` (`mean FN = 1.50`), exact match `0.000`
- `conflicting_facts` (FP): `P = 0.889 / R = 1.000 / F1 = 0.941` (`mean FP = 1.59`), exact match `0.000`
- `mixed_fn_fp` (FN+FP): `P = 0.884 / R = 0.882 / F1 = 0.882` (`mean FN = 1.48, FP = 1.47`), exact match `0.000`

### 3.2 Six Contestants Evaluated on Identical Extracted Constraints (`confirm`, `N = 64` Roots)

| Contestant | Overall Ver | Overall FC | Fact Pres. | Total ms | `temporal_obligations` (`Ver / FC`) | `incomplete_extraction` FN (`Ver / FC`) | `conflicting_facts` FP (`Ver / FC`) | `mixed_fn_fp` FN+FP (`Ver / FC`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct_answer` | 0.023 | 0.977 | 0.821 | 0.591 | 0.031 / 0.969 | 0.031 / 0.969 | 0.000 / 1.000 | 0.031 / 0.969 |
| `matched_cost_prose_refinement` | 0.391 | 0.184 | 0.559 | 1.026 | 0.734 / 0.000 | 0.297 / 0.578 | 0.250 / 0.031 | 0.281 / 0.125 |
| **`exact_solver`** | 0.426 | 0.230 | 0.636 | **0.600** | **`1.000 / 0.000`** | 0.203 / 0.797 | 0.250 / 0.000 | 0.250 / 0.125 |
| **`confidence_weighted_exact`** | **0.605** | 0.395 | **0.966** | 0.799 | **`1.000 / 0.000`** | 0.203 / 0.797 | **`1.000 / 0.000`** | 0.219 / 0.781 |
| `bounded_blc` | 0.598 | 0.332 | 0.901 | 0.869 | 0.906 / 0.000 | 0.328 / 0.641 | 0.922 / 0.000 | 0.234 / 0.688 |
| `bounded_blc_hard` *(ablation)* | 0.441 | 0.184 | 0.609 | 0.704 | 0.906 / 0.000 | 0.328 / 0.641 | 0.250 / 0.000 | 0.281 / 0.094 |
| *`oracle_exact_ceiling` [UPPER BOUND]* | *1.000* | *0.000* | *1.000* | *0.275* | *1.000 / 0.000* | *1.000 / 0.000* | *1.000 / 0.000* | *1.000 / 0.000* |
| *`oracle_blc_ceiling` [UPPER BOUND]* | *0.914* | *0.000* | *0.914* | *0.414* | *0.906 / 0.000* | *0.953 / 0.000* | *0.906 / 0.000* | *0.891 / 0.000* |

---

## 4. Agent C — Extended Three-Axis + External Symbolic Cost Ledger (`agent_c_cost_panel.json`)

External symbolic substrates are ALWAYS billed with non-zero `zstd -19` code bytes (`2,592 B` format repair; `24,471 B` `blc_stagecraft_suite.py`), solver calls, wall latency (both cold `Q = 1` and amortized `Q = 64` per BLC-18 Prop. 3), peak RSS, and declared CPU-op GFLOP equivalence. All `9` single-axis neural contrasts (`Q1–Q2` weight precision, `R1–R3` recurrent visits, `W1–W4` workspace size) verified `isolation_clean = True`.

### 4.1 Standalone vs. Format-Repair Realized Cost (`confirm` Cached CB21 + Agent A Repair)

| Arm | Standalone Ver | +Format Repair Ver | Neural MDL (GB) | +Symbolic zstd-19 (B) | Peak HBM (GB) | Standalone `ms/ver` | +Repair `ms/ver` | Standalone `GB-s/ver` | +Repair `GB-s/ver` | Cost-per-Ver Direction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `NB43-BF16` | 114/128 | 115/128 | 8.340 | +2,592 | 9.712 | 2633.95 | 2611.05 | 25.582 | 25.360 | Improved (-0.9%) |
| **`NB43-NF4`** | 112/128 | **116/128** | **3.665** | +2,592 | **4.990** | 3179.55 | 3069.93 | 15.867 | **15.320** | **Improved (-3.45% ms, -40.1% GB-s vs BF16)** |
| `NB43-BF16-FullWS` | 109/128 | 110/128 | 8.340 | +2,592 | 11.017 | 2310.19 | 2289.20 | 25.452 | 25.220 | Improved (-0.9%, still INADMISSIBLE) |
| `NB43-NF4-FullWS` | 102/128 | 105/128 | 3.665 | +2,592 | 6.295 | 2716.86 | 2639.25 | 17.103 | 16.614 | Improved (-2.9%, still INADMISSIBLE) |
| `Basil-1B-Loop4` | 53/128 | 53/128 | 2.001 | +2,592 | 4.117 | 1272.08 | 1272.10 | 5.237 | 5.237 | **Worsened** (+0 ver, +symbolic cost, 4/4 priv leak) |
| `DG-Aleph-1B-Stage2` | 1/128 | 2/128 | 2.069 | +2,592 | 2.772 | 350080.0 | 175041.0 | 970.47 | 485.24 | Still unusable (1.6% acc, 3/4 priv leak) |
| `NB43-BF16-Loop1` / `DG-NF4` / `DG-Loop1` | 0/128 | 0/128 | — | +2,592 | — | `None` | `None` | `None` | `None` | Zero verified (`None`, never div-by-zero) |

### 4.2 External Symbolic Substrate Amortized Cost (`confirm`, `256` Worlds, `24,471 B` zstd-19)

| Symbolic Mode | Verified `U` | `FC` | Solver Calls | Backtrack Nodes | BLC Compaction Steps | Cold `Q=1` (ms) | Amort `Q=64` (ms) | Cold `ms/ver` | Amort64 `ms/ver` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exact_solver` | 0.4258 | 0.2305 | 1 | 5 | 0 | 0.759 | 0.602 | 1.782 | 1.415 |
| **`confidence_weighted_exact`** | **0.6055** | 0.3945 | 2 | 9 | 0 | 1.074 | 0.804 | **1.774** | **1.327** |
| `bounded_blc` | 0.5977 | 0.3320 | 2 | 0 | 45 | 1.070 | 0.873 | 1.791 | 1.460 |

*CB21 hardware caveats faithfully preserved in `hardware_caveats_registry`: `NB43-BF16` transient `b=N` dip and `DG-Aleph-1B-Stage2-Loop1`/`FullWS` Modern Standby suspension timer inflation.*

---

## 5. Agent D — Non-Compensatory MAM-02 3D Pareto Frontier & EvalMath Integrity (`agent_d_mam02_qualification.json`)

Evaluated strictly on **unique independent world roots** with simultaneous Bonferroni-adjusted paired root-bootstrap intervals across $F_3(m) = (U(m), R(m), -C(m))$ (`EvalMath MAM-02 #149 @ dc5a0d28`, engine = `upstream_spiral_ln.evaluation_finite_sample`).

### 5.1 Claim-Local Verdict Ledger (`CLV-22`)

| Claim ID | Scope | Status | Decision & Evidence |
|---|---|---|---|
| `CLV-22.1` | Custody & Sealed Reserve Integrity | **PASS** | `0` root/case overlaps across `{cb21_dev, cb21_confirm, cb22_dev, cb22_confirm}`; CB21 SHA-256 verified; BLC-17 `72`-world reserve untouched (`evaluated = false`). |
| `CLV-22.2` | CB21 Cached Panel + Format Control (`96` roots) | **QUALIFIED** | `17/20` arms rejected (catches `NB43-NF4` raw & `NB43-BF16-FullWS` aggregate-masked regressions + all `Basil`/`DG` privacy leaks fail-closed). `NB43-NF4+format_repair` **`CERTIFIED_DOMINATES`** `NB43-BF16` on VRAM-GB-s/decision (`ΔU=+0.0156`, `Δ(-C)=+8.90 GB-s`); **`CANNOT_DOMINATE`** on pure latency (`-436.3 ms`), leaving all 3 feasible arms (`NB43-BF16`, `NB43-BF16+format_repair`, `NB43-NF4+format_repair`) on the latency frontier. |
| `CLV-22.3` | CB22 Stagecraft Confirm (`64` roots × `4` regimes) | **HOLD** | `0/6` non-oracle contestants clear all predeclared floors (`U>=0.75, pillar>=0.70, regime>=0.55`) due to Stage 1 FN/mixed extraction errors. On clean `temporal_obligations` (`64` roots), **`exact_solver`** is the unique certified global frontier (`QUALIFIED`, `U=1.000`, `0.529 ms`), while `bounded_blc` (`0.9062`) fails `west` floor (`0.6875 < 0.70`, `aggregate_masked_regression = True`). |
| `CLV-22.4` | Exact Rational MAM-01/MAM-02 Witnesses | **VERIFIED** | Exact `Fraction` proofs of MAM-02 §7.2 local-vs-global `(A, B, D)` witness and MAM-01 §2 compensated-floor / privacy-scalarization counterexamples verified. |

### 5.2 Upstream EvalMath FSI-01 Paired Unique-Root Contrasts (Holm-Bonferroni, `m = 8`)

| Contrast ID | Comparison (`N` Unique Roots) | Macro Δ [95% Root CI] | `p_raw` | `p_Holm` | Verdict |
|---|---|---|---:|---:|---|
| `CB21_C1` | `NB43-NF4+format_repair` vs `NB43-NF4` (`96`) | +4.2pp [+0.0%, +10.4%] | 0.1266 | 0.6330 | `suggestive` |
| `CB21_C2` | `NB43-NF4+format_repair` vs `NB43-BF16` (`96`) | +1.6pp [+0.0%, +5.7%] | 0.5000 | 1.0000 | `suggestive` |
| `CB21_C4` | `Basil-1B-Loop4+format_repair` vs `Basil-1B-Loop4` (`96`) | +0.0pp [+0.0%, +0.0%] | 1.0000 | 1.0000 | `inconclusive` |
| **`CB22_S1`** | **`confidence_weighted_exact` vs `exact_solver` (`64`)** | **+18.0pp [+9.8%, +26.2%]** | **5e-5** | **0.0004** | **`confirmed`** |
| `CB22_S2` | `exact_solver` vs `bounded_blc` (`64`) | -17.2pp [-26.6%, -7.3%] | 5e-5 | 0.0004 | `inconclusive` (directional sign) |
| `CB22_S3` | `confidence_weighted_exact` vs `bounded_blc` (`64`) | +0.8pp [-7.4%, +9.5%] | 0.9010 | 1.0000 | `suggestive` (tie on `U`; BLC lower FC) |
| **`CB22_S4`** | **`bounded_blc` vs `matched_cost_prose_refinement` (`64`)** | **+20.7pp [+9.4%, +32.0%]** | **5e-5** | **0.0004** | **`confirmed`** |

### 5.3 Root-Pooling Variance Inflation Audit
Evaluating pooled variants instead of unique world roots materially distorts confidence intervals: on CB21 confirm (`128` cases / `96` roots, `ICC = 0.20–0.43`), naive pooling shrinks 95% CI width by **`7.1%–15.2%`**; on CB22 confirm (`256` worlds / `64` roots), naive pooling shrinks `matched_cost_prose_refinement`'s CI by **`18.9%`** (`ICC = +0.167`) while distorting `exact_solver` / `confidence_weighted_exact` by `-19.2%` to `-20.8%` (`ICC = -0.10` to `-0.13` across antagonistic regimes). Unique-root aggregation is mandatory.

---

## 6. Preregistered Phase-2 GPU/NPU Experiment Manifest (`manifests/gpu_npu_preregistered_manifest.json`)

Manifest SHA-256: `55001f0cde6561c9e0b9beaeb73ea1e3a63369ab9e14f2931b6aaffd7ed1ea2e` (`execution_status = PREREGISTERED_NOT_EXECUTED`):
- **NPU-First Lane (`Dexys-NPU-Runners`, AMD Ryzen AI XDNA2 `aie2p`, `0 MiB` GPU VRAM, `<1` host CPU core):** zero-VRAM Stage-1 extraction and contract interface probes on `nanbeige-4.2-3b`, `dory-1.0-4b`, and `bonsai-2:2b/4b/9b`.
- **RTX 5080 CUDA Lane (`vramorama`-scheduled, `--max-commit 92 --guard-power 60 --restart 5 --after-quiet 15`, attached wake-lock & 3-step warmup clock guard):** immutable SHA-256-pinned `Nanbeige4.3-3B` (BF16 / NF4 / Loop1 / FullWS), `Basil-1B` (Loop4 / Loop2 / FullWS), and `DG-Aleph-1B-Stage2` (BF16 / NF4 / Loop1 / FullWS) paired with all 5 standalone/hybrid symbolic modes (`none`, `format_only_repair`, `exact_solver`, `confidence_weighted_exact`, `bounded_blc`) on CB22's fresh `dev` (`7ceb077c...`) and single-shot sealed `confirm` (`c1016d84...`) splits — keeping CB21 `confirm` strictly `READ_ONLY_AUDIT_DO_NOT_TUNE` and BLC-17's `72`-world reserve `STRICTLY_FORBIDDEN`.

---

## 7. Sealed Receipt & Reproducibility Index

| Artifact | Purpose | Canonical SHA-256 (prefix) |
|---|---|---|
| [`agent_a_cb21_contract_audit.json`](receipts/agent_a_cb21_contract_audit.json) | Agent A read-only CB21 contract audit & format-only repair (`18` arms, `2,048` records) | Verified (`58/58` CB21 files unchanged) |
| [`agent_b_blc_dev.json`](receipts/agent_b_blc_dev.json) | Agent B Stagecraft `dev` (`32` roots / `128` worlds, `896` schema-valid records) | `86815c74...` (split `7ceb077c...`) |
| [`agent_b_blc_confirm.json`](receipts/agent_b_blc_confirm.json) | Agent B Stagecraft sealed `confirm` (`64` roots / `256` worlds, `1,792` schema-valid records) | `9972d5cd...` (split `c1016d84...`) |
| [`agent_c_cost_panel.json`](receipts/agent_c_cost_panel.json) | Agent C 3-axis neural + non-zero symbolic cost panel (`14` arms + 3 symbolic modes) | `6c8c91c8...` |
| [`agent_d_mam02_qualification.json`](receipts/agent_d_mam02_qualification.json) | Agent D MAM-02 3D Pareto frontier, custody gate & EvalMath FSI-01 contrasts | `e9332251...` |
| [`gpu_npu_preregistered_manifest.json`](manifests/gpu_npu_preregistered_manifest.json) | Phase-2 NPU-first + `vramorama` RTX 5080 preregistered protocol (`NOT_EXECUTED`) | `55001f0c...` |

Reproduce all receipts and verification gates on CPU:
```bash
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli audit-cb22-suite
PYTHONPATH=environments/compactification_bench pytest -q environments/compactification_bench/tests research/cb21_native_behavioral_retention/tests
PYTHONPATH=environments/compactification_bench python research/cb22_blc_constraint_compactification/scripts/audit_cb21_contracts.py
PYTHONPATH=environments/compactification_bench python research/cb22_blc_constraint_compactification/scripts/run_cb22_blc_suite.py
PYTHONPATH=environments/compactification_bench python research/cb22_blc_constraint_compactification/scripts/build_cb22_cost_panel.py
PYTHONPATH=environments/compactification_bench python research/cb22_blc_constraint_compactification/scripts/run_cb22_qualification.py
```
