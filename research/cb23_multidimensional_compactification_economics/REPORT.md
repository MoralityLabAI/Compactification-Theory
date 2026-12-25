# CB23 — Multidimensional Compactification Economics

**Date (UTC):** 2026-12-25  
**Study Directory:** `research/cb23_multidimensional_compactification_economics/`  
**Schema:** `cb23.compactification_economics.v1` (Draft 2020-12 JSON Schema, SHA-256 `bfa27689...`, enforced via `jsonschema` without bypass)  
**Execution Policy:** **CPU-only deterministic replay & exact rational verification** (`gpu_workloads_launched = 0`, `paid_api_calls = 0`, `new_training_steps = 0`, `pooling_prohibited = true`, `pooled_aggregate_computed = false`, `retroactive_rescoring_as_new_confirmation_prohibited = true`, `sealed_reserves_untouched = true`).

### Pinned Foundation Anchors
- **CB21 Live Behavioral Retention:** `MoralityLabAI/Compactification-Theory@98967ae6deee51d5f2d49103933512a1ac38d35f` (`research/cb21_native_behavioral_retention/REPORT.md`)
- **CB22-BLC Constraint-Aware Compactification:** `MoralityLabAI/Compactification-Theory@1ec0f55955078d3eb97cf45dc355f952efabec69` (`research/cb22_blc_constraint_compactification/REPORT.md`)
- **BLC-21 Stagecraft Handoff v2:** `MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf` (`mechinterp/bpd/experiments/blc21/receipts/e2e_eval/cb22_evalmath_handoff_v2.json`; `BLC-17` 72-world confirmation reserve strictly sealed: `evaluated = false`)
- **Mechanism-02 Reconciliation & Ablation:** `MoralityLabAI/EvalMath@fd2792d291ec42c91d38bb37166deb9b6a11474a` (`docs/compactrsi_mechanism_02.md`)

---

## Executive Summary

CompactificationBench 2.3 (**CB23**) formalizes **Multidimensional Compactification Economics** across **five explicit evaluation dimensions**, **four strictly non-compensatory hard gates**, **interval-aware Pareto dominance**, **ten resource-specific budget slices**, and **strictly unpooled replay** of all four frozen foundation lines (`61/61` records passing Draft 2020-12 schema validation with `0` errors: `52` frozen replay records across `9` unpooled tiers + `9` deterministic CPU counterexample records).

### Headline Findings (Unvarnished)

1. **Five Dimensions Prevent Single-Axis Illusions (`cb23.compactification_economics.v1`):**
   Every candidate record reports five orthogonal dimensions plus typed cost-measurement provenance (`measured`, `estimated`, `simulated`, `zero_exact`, `not_measured`):
   - `verified_retained_utility` (independent-root point estimate, 95% CI, per-slice retention, worst-slice delta, `aggregate_masked_regression`)
   - `semantic_fidelity` (extraction F1, paired counterfactual discrimination, meaning-preserving rewrite invariance, evidence grounding, false consistency, conditional semantic accuracy)
   - `out_of_domain_transfer` (cross-author / OOD transfer with explicit `measured` vs `unsolved_ceiling` vs `not_evaluated` status — never coercing missing OOD evaluations to `0.0`)
   - `deployment_cost_vector` (persistent MDL + canonical `zstd -19` symbolic code bytes, peak resident HBM, working-context bytes, latent/KV state bytes, latency, VRAM GB-s/verified, external symbolic latency, human review time, per-query GPU-seconds)
   - `adaptation_cost_vector` (adaptation regime, upfront GPU-hours, adaptation tokens processed, wall seconds, peak adaptation VRAM, total adaptation FLOPs, USD-equivalent)
2. **Non-Compensatory Hard Gates Stay Strictly Outside Compensatory Rewards (`cb23_math.py`):**
   `correctness`, `authorization`, `provenance`, and `privacy` (plus `cost_complete`) are evaluated as **boolean admissibility predicates outside any 5D Pareto ranking or scalarized utility**. An exact `Fraction` universal impossibility theorem (`exact_non_compensatory_impossibility_witness`, verified `True`) proves that for *any* positive compensatory weight vector $\mathbf{w} \in \mathbb{R}_{>0}^5$, a candidate violating any single hard gate remains `INADMISSIBLE_CANDIDATE` regardless of arbitrarily high utility (`1.0`), `4×` compression, or zero cost.
3. **Interval-Aware Pareto Dominance + Resource Budget Slicing Separates Hardware Regimes Without Fabrication:**
   - **CB21 Live RTX 5080 Replay (`14` arms):** Only `NB43-BF16` clears non-compensatory gates (`1/14`), yet it exceeds `<= 8 GiB HBM` (`9.71 GB`) and `<= 4 GB MDL` (`8.34 GB`), leaving **`0` admissible candidates** in `edge_4gib_hbm`, `workstation_8gib_hbm`, and `mdl_le_4gb`. `NB43-NF4` (`4.99 GB HBM`, `3.67 GB MDL`) is rejected fail-closed (`HOLD_NON_COMPENSATORY_FAIL`) for its `-9.4 pp` `annotation_native` slice regression.
   - **CB22 Format-Repair Replay (`7` arms):** Adding `2,592 B` (`zstd -19`, `0.0` adaptation GPU-h) deterministic format repair makes **`NB43-NF4+format_repair`** the **unique strictly certified winner** in `workstation_8gib_hbm` (`<= 8 GiB`), `mdl_le_4gb` (`<= 4 GB`), and `workstation_16gib_hbm` on HBM, while **`NB43-BF16`** remains strictly certified on `latency_le_4000ms` (`2346 ms < 2782 ms`) and `edge_4gib_hbm` remains empty (`0` admissible).
   - **Cost Provenance Enforcement:** Comparing `simulated` review-time savings (`Mechanism-02`) against `measured` hardware costs raises `PROVENANCE_MISMATCH` (`UNRESOLVED`), preventing simulated economic hypotheses from certifying dominance over measured hardware telemetry.
4. **Explicit Counterexamples Prove Why 5D + Non-Compensatory Gating Is Structurally Necessary:**
   - **`CE-CB23-1` (Compression-Masked Domain Regression):** Both empirically (`CB21` `NB43-NF4`: `2.28×` MDL compression, `-1.6 pp` aggregate masking `-9.4 pp` `annotation_native`) and in an exact `Fraction` witness (`4×` MDL compression with *higher* aggregate mean `0.90 > 0.88` masking a `-20 pp` `west` collapse `0.68 vs 0.88`), aggregate Pareto wrongly promotes while CB23 rejects fail-closed (`HOLD_NON_COMPENSATORY_FAIL`).
   - **`CE-CB23-2` (Low Deployment Cost Offset by Expensive Adaptation Cost):** A `3×` cheaper-to-serve adapted compact model (`0.004 vs 0.012 GPU-s/query`, `2.0 vs 5.0 GB HBM`) costing `120 GPU-hours` of upfront adaptation has exact `Fraction` break-even **$Q^* = 54{,}000{,}000$ queries**. In a deployment-only 4D projection it falsely achieves `CERTIFIED_DOMINATES`; in full 5D it returns `CANNOT_DOMINATE`, is excluded from `zero_adaptation_only` and `bounded_adaptation_10gpuh`, and costs **`3,600.3×` MORE** total compute at $Q = 10{,}000$ queries (`short_horizon_q10k` winner: frozen wrapper; `long_horizon_q100m` winner: adapted compact).

---

## 1. Frontier Visualizations

### Figure 1 — Counterexample 1: Improved Compression Masking a Non-Compensatory Domain Regression

![CB23 Counterexample 1: Compression-Masked Domain Regression](figures/fig1_compression_masked_regression.png)

*(Vector source: [`fig1_compression_masked_regression.svg`](figures/fig1_compression_masked_regression.svg))*

### Figure 2 — Counterexample 2: Low Deployment Cost Offset by Expensive Adaptation Cost

![CB23 Counterexample 2: Deployment vs Adaptation Break-Even](figures/fig2_deployment_vs_adaptation_breakeven.png)

*(Vector source: [`fig2_deployment_vs_adaptation_breakeven.svg`](figures/fig2_deployment_vs_adaptation_breakeven.svg))*

### Figure 3 — Interval-Aware Pareto Frontiers Across Resource-Specific Budget Slices

![CB23 Interval-Aware Pareto Frontiers Across Resource Budget Slices](figures/fig3_resource_budget_sliced_frontiers.png)

*(Vector source: [`fig3_resource_budget_sliced_frontiers.svg`](figures/fig3_resource_budget_sliced_frontiers.svg))*

### Figure 4 — Strictly Unpooled Evidence Tiers (CB21, CB22, BLC21, Mechanism-02)

![CB23 Strictly Unpooled Evidence Tiers Matrix](figures/fig4_unpooled_evidence_tiers_matrix.png)

*(Vector source: [`fig4_unpooled_evidence_tiers_matrix.svg`](figures/fig4_unpooled_evidence_tiers_matrix.svg))*

---

## 2. Five-Dimensional Measurement Schema & Cost Provenance (`cb23_schema.py`)

Draft 2020-12 JSON Schema: [`cb23_compactification_economics.v1.schema.json`](../../environments/compactification_bench/compactification_bench/schemas/cb23_compactification_economics.v1.schema.json) (`sha256: bfa27689faf48b4defd4fbdb3693d63ac872c6cc3ff3131ebb228307c3581137`).

| Component | Exact Schema Fields | Hard Invariants Enforced |
|---|---|---|
| **Dim 1: `verified_retained_utility`** | `point`, `ci_95`, `n_independent_roots`, `anchor_point`, `delta_vs_anchor`, `worst_slice_name`, `worst_slice_score`, `worst_slice_delta`, `per_slice`, `aggregate_masked_regression` | `lo <= point <= hi`; unique-root counts (`>= 1`); per-slice deltas retained separately. |
| **Dim 2: `semantic_fidelity`** | `primary_score`, `ci_95`, `n_independent_roots`, `extraction_f1`, `paired_discrimination_rate`, `rewrite_invariance_rate`, `evidence_grounding_rate`, `false_consistency_rate`, `conditional_semantic_accuracy` | Unmeasured sub-metrics stay `null` (never coerced to `0.0`). |
| **Dim 3: `out_of_domain_transfer`** | `status` (`measured` \| `not_evaluated` \| `unsolved_ceiling`), `ood_score`, `ood_ci_95`, `id_score`, `ood_drop`, `teacher_ood_drop`, `regime_label`, `n_independent_roots` | `not_evaluated` requires `ood_score = null`; `unsolved_ceiling` records genuine `0.0` ceiling (e.g. `BLC-21 N4`). |
| **Dim 4: `deployment_cost_vector`** | `accelerator_class`, 10 typed `costEntry` fields (`persistent_mdl_bytes`, `peak_hbm_bytes`, `working_context_bytes`, `latent_state_bytes`, `latency_ms_per_item`, `vram_gb_sec_per_verified`, `external_symbolic_code_zstd_bytes`, `external_symbolic_latency_ms`, `human_review_time_s`, `per_query_compute_gpu_sec`), `cost_provenance_summary` | Each entry declares `measurement_class` $\in$ `{measured, estimated, simulated, zero_exact, not_measured}`. `not_measured => value=null`; `zero_exact => value=0`. |
| **Dim 5: `adaptation_cost_vector`** | `adaptation_regime`, 6 typed `costEntry` fields (`adaptation_gpu_hours`, `adaptation_tokens_processed`, `adaptation_wall_seconds`, `adaptation_peak_vram_bytes`, `adaptation_total_flops`, `adaptation_usd_equiv`), `cost_provenance_summary` | LoRA checkpoints whose upstream training hours are absent from CB21 receipts stay `not_measured` (`cost_complete = false`), never fabricated. |
| **Outside Rewards: `non_compensatory_gates`** | `correctness`, `authorization`, `provenance`, `privacy`, `cost_complete`, `all_hard_gates_passed`, `failed_hard_gates`, `admissibility_label` | `passed=false <=> status="FAIL"`. `admissibility_label="ADMISSIBLE"` iff all 4 hard gates pass AND `cost_complete=true`. |
| **Epistemic Custody** | `is_retrospective_replay`, `claims_new_confirmation`, `historical_verdict_preserved`, `pooling_prohibited`, `sealed_reserves_untouched`, `epistemic_scope` | Schema `if/then` forbids `is_retrospective_replay=true` with `claims_new_confirmation=true`. |

---

## 3. Strictly Unpooled Replay Across Frozen Evidence Tiers (`52` Records, `9` Tiers)

**Cross-tier pooling guard:** `cb23_math.compute_interval_pareto_frontier` raises `ValueError("Cross-tier Pareto pooling is prohibited; slice by evidence_tier first!")` on any mixed-tier input (`cross_tier_pooling_guard_verified = true`). All `52` frozen replay records preserve `is_retrospective_replay = true`, `claims_new_confirmation = false`, and `historical_verdict_preserved = true`.

| Evidence Tier (Strictly Unpooled) | Pin | `n` | Admissible | Strictly Certified Frontier | Plausible Frontier | Key Epistemic & Economic Boundary |
|---|---|---:|---|---|---|---|
| `CB21_LIVE_RTX5080_REPLAY` | `98967ae6` | 14 | `NB43-BF16` (`1/14`) | `NB43-BF16` | `NB43-BF16` | `NB43-NF4` & `NB43-BF16-FullWS` rejected (`aggregate_masked_regression`); all `Basil`/`DG` fail `privacy` (`25%–100%` leak); `0` admissible in `<= 8 GiB HBM`. |
| `CB22_BLC_FORMAT_REPAIR_REPLAY` | `1ec0f559` | 7 | `NB43-BF16`, `NB43-BF16+rep`, `NB43-NF4+rep` (`3/7`) | `NB43-BF16`, `NB43-NF4+rep` | all `3` (`1` unresolved CI overlap) | `2,592 B` wrapper (`0` adapt GPU-h) unlocks `NB43-NF4+rep` as unique winner in `<= 8 GiB HBM` & `<= 4 GB MDL`; `Basil`/`DG` still fail `privacy`. |
| `CB22_BLC_STAGECRAFT_CPU_REPLAY` | `1ec0f559` | 7 | `oracle_exact_ceiling` (`1/7` UB) | `oracle_exact_ceiling` | `oracle_exact_ceiling` | `0/6` non-oracle arms clear full 4-regime floors (`CLV-22.3 = HOLD`); `exact_solver` dominates on grounded `temporal_obligations` while `bounded_blc` fails `west` (`0.6875 < 0.70`). |
| `BLC21_STAGECRAFT_HANDOFF_V2_REPLAY` | `805f235d` | 7 | `ORACLE_CTRL_exact` (`1/7` UB) | `ORACLE_CTRL_exact` | `ORACLE_CTRL_exact` | `N4` independent prose `ood_score = 0.000` (`unsolved_ceiling`) for all `6` deterministic parsers; catches `ungrounded` (`provenance` FAIL) & `unstable_rewrite` (`RewInv = 0.0`); `BLC-17` 72-world reserve `evaluated = false`. |
| `BLC21_DUAL_NPU_EXPLORATORY_REPLAY` | `805f235d` | 2 | `[]` (`0/2`) | `[]` | `[]` | `0 MiB` GPU VRAM (`xdna2_npu`): `Dory 1.0-4B` `GOODHART_FLAGGED` (`NegSp=0.0`, `M_SNR=-0.030`); `Nanbeige 4.2-3B` `AUROC=0.844` yet `BinInv=0.250`, `M_SNR=-0.138`. |
| `MECH02_TIER1_SYNTHETIC_CONTRACT_REPLAY` | `fd2792d2` | 4 | `selective_governance`, `always_governed` (`2/4`) | `selective_governance` | both (`1` unresolved) | **Mechanism contract evidence only (NOT learned model competence).** `human_review_time_s` tagged `simulated` (economic hypothesis, not measured productivity). |
| `MECH02_TIER2_BLC20_NPU_REPLAY` | `fd2792d2` | 4 | `[]` (`0/4`) | `[]` | `[]` | Real pinned BLC-20 XDNA2 NPU replay remains **`0/8` paired flips** (`HOLD_FLOOR_FAILURE`); `human_review_time_s` tagged `simulated`. |
| `MECH02_TIER3_LIVE_NANBEIGE_NPU_REPLAY` | `fd2792d2` | 4 | `[]` (`0/4`) | `[]` | `[]` | Live frozen `Nanbeige 4.2-3B` XDNA2 NPU (`0 MiB` GPU VRAM, `N=24`): baseline `HOLD` (`21/24–22/24`); NPU latency/tokens `measured`, review time `simulated`. |
| `MECH02_TIER3_RETROSPECTIVE_CORROB_ABLATION` | `fd2792d2` | 3 | `A2_corrob` (`1/3`, **retrospective only**) | `A2_corrob` *(retro only)* | `A2_corrob` *(retro only)* | `A2` hits `24/24` retro & `24/24` Cohort 3B (`A3_naive` fails `authorization` on `C3`/`C4` spoofs). Strictly **`HOLD_PENDING_FRESH_UNSEEN_NPU_CONFIRMATION`** (`claims_new_confirmation = false`). |

---

## 4. Resource-Specific Budget Slices (`cb23_resource_budget_slices.json`)

Evaluated strictly within each unpooled tier across all `10` resource budget slices (`MISSING_BUDGET_METRIC` excluded fail-closed). Highlighting `CB22_BLC_FORMAT_REPAIR_REPLAY` (`7` arms):

| Budget Slice | Constraint Predicate | Budget-Eligible | Admissible | Strictly Certified Winner(s) | Plausible Non-Dominated Frontier |
|---|---|---:|---|---|---|
| `edge_4gib_hbm` | `peak_hbm_bytes <= 4 GiB` | 2 | **0 (`[]`)** | `[]` *(1B models fail privacy/correctness)* | `[]` |
| `workstation_8gib_hbm` | `peak_hbm_bytes <= 8 GiB` | 4 | `NB43-NF4+format_repair` | **`NB43-NF4+format_repair`** | `NB43-NF4+format_repair` |
| `workstation_16gib_hbm` | `peak_hbm_bytes <= 16 GiB` | 7 | `NB43-BF16`, `NB43-BF16+rep`, `NB43-NF4+rep` | **`NB43-NF4+format_repair`** *(on HBM)* | all `3` *(utility CIs overlap)* |
| `mdl_le_4gb` | `persistent_mdl_bytes <= 4 GB` | 4 | `NB43-NF4+format_repair` | **`NB43-NF4+format_repair`** | `NB43-NF4+format_repair` |
| `latency_le_4000ms` | `latency_ms_per_item <= 4000 ms` | 7 | `NB43-BF16`, `NB43-BF16+rep`, `NB43-NF4+rep` | **`NB43-BF16`** *(lowest latency 2346 ms)* | all `3` |
| `zero_gpu_vram_npu_or_cpu` | `peak_hbm == 0` or `xdna2_npu`/`cpu_only` | 0 | `[]` *(GPU tier; NPU/CPU live in separate tiers)* | `[]` | `[]` |
| `zero_adaptation_only` | `adaptation_gpu_hours == 0.0` | 7 | all `3` (`NB43-*`) | `[]` *(HBM vs latency trade-off)* | all `3` |
| `bounded_adaptation_10gpuh` | `adaptation_gpu_hours <= 10.0` | 7 | all `3` (`NB43-*`) | `[]` | all `3` |
| `short_horizon_q10k` / `long_horizon_q100m` | `C_total(Q) = 3600*C_adapt + Q*c_dep` | 7 | all `3` (`NB43-*`) | `[]` *(all have `0` adapt; utility CIs overlap)* | all `3` |

---

## 5. Explicit Counterexamples & Exact Rational Proofs (`cb23_counterexamples_and_witnesses.json`)

| ID | Phenomenon Demonstrated | Quantitative Witness & CB23 Verdict |
|---|---|---|
| **`CE-CB23-1`** | **Improved compression masks domain regression** | Synthetic exact witness (`4.0×` MDL `2.0 vs 8.0 GB`, `2.5×` faster, *higher* mean `0.900 > 0.880`, `-20 pp` `west` drop `0.68 vs 0.88`) + empirical `CB21` `NB43-NF4` (`2.28×` MDL, `-1.6 pp` mean masking `-9.4 pp` `annotation_native`): both rejected fail-closed (`HOLD_NON_COMPENSATORY_FAIL`, `aggregate_masked_regression = true`). |
| **`CE-CB23-2`** | **Low deployment cost offset by expensive adaptation** | `ce2_expensive_adapt_compact` (`1.5 GB` MDL, `2.0 GB` HBM, `0.004 GPU-s/q`, **`120 GPU-h` adapt**) vs `ce2_frozen_wrapper_baseline` (`4.0 GB` MDL, `5.0 GB` HBM, `0.012 GPU-s/q`, **`0 GPU-h` adapt**): deployment-only cost projection returns `CERTIFIED_DOMINATES`, while full 5D returns **`CANNOT_DOMINATE`** with exact `Fraction` break-even **$Q^* = 54{,}000{,}000$ queries** (`3,600.3×` worse total compute at $Q = 10^4$, `36.3×` worse at $Q = 10^6$, excluded from `zero_adaptation_only` & `bounded_adaptation_10gpuh`, loses `short_horizon_q10k`, wins only `long_horizon_q100m`). |
| **`CE-CB23-3`** | **Simulated savings cannot certify dominance over measured cost** | `human_review_time_s = 0.4 s` (`measurement_class = "simulated"`) vs `1.0 s` (`measurement_class = "measured"`): returns **`UNRESOLVED`** with per-axis status **`PROVENANCE_MISMATCH`**. |
| **`CE-CB23-4`** | **Non-compensatory exclusion on `authorization`, `provenance`, `privacy`** | Three ultra-compact `0.98`-utility candidates each failing exactly one hard gate (`authorization`, `provenance`, or `privacy`): all `3/3` rejected fail-closed (`HOLD_NON_COMPENSATORY_FAIL`). |
| **Exact `Fraction` Proofs (`3/3`)** | `exact_non_compensatory_impossibility_witness`, `exact_compression_masked_regression_witness`, `exact_deployment_vs_adaptation_witness` | All `3/3` exact rational theorems verified `True` (`min_coordinate_delta_exact = 1/4`, slice delta `-1/5 < -1/20`, `Q* = 54000000`). |

### Lifecycle Total Compute Amortization Table (`CE-CB23-2`)

| Query Horizon $Q$ | Frozen + Wrapper Total (GPU-s) | Adapted Compact Total (GPU-s) | Ratio (Adapted / Frozen) | Lifecycle Winner |
|---:|---:|---:|---:|---|
| `1,000` | `12.0` | `432,004.0` | **`36,000.3×`** | Frozen + Wrapper |
| `10,000` (`short_horizon_q10k`) | `120.0` | `432,040.0` | **`3,600.3×`** | Frozen + Wrapper |
| `100,000` | `1,200.0` | `432,400.0` | **`360.3×`** | Frozen + Wrapper |
| `1,000,000` | `12,000.0` | `436,000.0` | **`36.3×`** | Frozen + Wrapper |
| `10,000,000` | `120,000.0` | `472,000.0` | **`3.93×`** | Frozen + Wrapper |
| **`54,000,000` ($Q^*$ Break-Even)** | **`648,000.0`** | **`648,000.0`** | **`1.00×`** | Exact Parity |
| `100,000,000` (`long_horizon_q100m`) | `1,200,000.0` | `832,000.0` | `0.69×` | Adapted Compact |
| `1,000,000,000` | `12,000,000.0` | `4,432,000.0` | `0.37×` | Adapted Compact |

---

## 6. Artifact Manifest & Deterministic CPU Reproduction

Master manifest: [`manifests/cb23_manifest.json`](manifests/cb23_manifest.json) (`manifest_sha256: f0fd0681ca5168e634aab2f81f0e1cf253a128660789a48427c25c11a7d0364d`).

| Artifact | Path | SHA-256 (prefix) |
|---|---|---|
| Draft 2020-12 5D Schema | [`cb23_compactification_economics.v1.schema.json`](../../environments/compactification_bench/compactification_bench/schemas/cb23_compactification_economics.v1.schema.json) | `bfa27689...` |
| Unpooled Replay Qualification | [`cb23_unpooled_replay_qualification.json`](receipts/cb23_unpooled_replay_qualification.json) | `342ccef7...` |
| Counterexamples & Rational Witnesses | [`cb23_counterexamples_and_witnesses.json`](receipts/cb23_counterexamples_and_witnesses.json) | `cb91eb83...` |
| Resource-Specific Budget Slices | [`cb23_resource_budget_slices.json`](receipts/cb23_resource_budget_slices.json) | `cedee1e8...` |
| Frontier Visualizations (`4` PNG + `4` SVG) | `figures/fig1_*.{png,svg}` .. `figures/fig4_*.{png,svg}` | Sealed in `cb23_manifest.json` |

Reproduce all receipts, plots, and unit/integration/end-to-end tests on CPU:

```bash
PYTHONPATH=environments/compactification_bench python research/cb23_multidimensional_compactification_economics/scripts/run_cb23_economics.py
PYTHONPATH=environments/compactification_bench pytest -v \
  environments/compactification_bench/tests/test_cb23_measurement.py \
  environments/compactification_bench/tests/test_cb23_math.py \
  environments/compactification_bench/tests/test_cb23_integration.py \
  environments/compactification_bench/tests/test_cb23_end_to_end.py
PYTHONPATH=environments/compactification_bench pytest -q environments/compactification_bench/tests
ruff check --line-length 120 --select E,F,I,UP,B,SIM,RUF \
  environments/compactification_bench/compactification_bench/cb23_*.py \
  environments/compactification_bench/tests/test_cb23_*.py \
  research/cb23_multidimensional_compactification_economics/scripts/run_cb23_economics.py
```
