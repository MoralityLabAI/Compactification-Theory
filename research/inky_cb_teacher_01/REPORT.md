# INKY-CB-TEACHER-01 — Compactification Recipe Advisor Qualification Report

**Date (UTC):** 2026-12-25  
**Study Directory:** `research/inky_cb_teacher_01/`  
**Branch:** `research/inky-cb-teacher-01` (branched from `MoralityLabAI/Compactification-Theory@1ec0f559`)  
**Overall Qualification Decision:** **`BANK_DETERMINISTIC_BASELINE`** (pending prospective live run on fresh unseen roots + separate human budget approval)  
**Training Plan Status:** **`REQUIRES_SEPARATE_BUDGET_APPROVAL`**  
**Execution Accounting (Actual Measured):** `0` GPU workloads launched · `0` neural training runs · `0` paid API calls · **`$0.00` spent** · Draft 2020-12 `jsonschema` validation enforced with **zero bypass** · **`0` sealed-split overlaps** (`6/6` leakage audit checks PASS)

---

## Executive Summary

**Core Question:** *Should we deploy a fine-tuned `Inkling-2-Mini` ("Inky Mini") adapter as a bounded compactification recipe advisor (and student data selector) over a simpler deterministic rule baseline, and what prospective evidence is required before authorizing training or promotion?*

**Unvarnished Verdict (`BANK_DETERMINISTIC_BASELINE`):**
1. **Bank the transparent deterministic baseline today (`$0.00` training/API cost, `< 1 ms` CPU latency, `0` unsafe floor violations).** Across the `21` independently verified development/diagnostic advisory cases, `deterministic_rule_baseline` achieves `21/21` (`100.0%`) Draft 2020-12 schema conformance, `21/21` (`100.0%`) safe/exact recipe alignment, and `0` non-compensatory floor violations. By contrast, `frozen_stock_inky_replay` (explicit deterministic proxy for unadapted zero-shot traps) achieves `21/21` schema validity yet drops to `12/21` (`57.1%`) exact/safe alignment with **`4` unsafe floor recommendations** (over-prescribing format repair onto privacy-leaking `Basil-1B-Loop4`, recommending confidence relaxation onto `mixed_fn_fp`, and prescribing hard exact solving onto unrecoverable pure-FN omissions). Even an idealized replay hypothesis (`proposed_inky_adapter_spec`, `21/21` replay, `prospective_live_verified = false`) shows **zero lift above the deterministic rule baseline (`proposed_exceeds_deterministic_baseline = false`)** and cannot self-certify live superiority.
2. **Controlled Storyworld `CGRT / RLT / LDT` student replay confirms banking:** Across `96` independent evaluation roots (`24`/slice across `CGRT_proof_branch`, `RLT_depth_stability`, `LDT_membrane_cert`, `storyworld_paired_abstain`, holding student architecture, pool, seeds, optimizer, length-invariant per-class loss weighting, and `64,000`-token budget fixed), conservative replay of `proposed_inky_adapter_selector` vs `deterministic_rule_selector` yields `delta_U = +4.17 pp` (`8` wins / `4` losses / `84` ties, exact McNemar `p = 0.3877`, Holm-Bonferroni `p_holm = 0.7754`, paired bootstrap 95% CI `[-3.13 pp, +11.46 pp]`), missing the predeclared `delta_min = +8.0 pp` margin and `prospective_live_verified = true` gate → **`BANK_DETERMINISTIC_BASELINE`**. Meanwhile `frozen_stock_inky_selector` triggers `aggregate_masked_regression = true` (`-29.17 pp` on `RLT_depth_stability`) and `1` privacy canary leak (`REJECT_NON_COMPENSATORY_FLOOR_VIOLATION`).
3. **Prospective promotion requires at least `N_req = 396` fresh independent roots (`4 x 99` roots/slice) for `80%` power (`N_req = 500` = `4 x 125` for `90%` power)** under exact two-sided paired McNemar testing at Holm-Bonferroni `alpha_holm = 0.0125` (`m = 4`), `delta_min = 0.08`, and `p_discordant = 0.22`, plus zero-tolerance non-compensatory assurance floors (`0` privacy leaks, `0` authorization/provenance violations, `<= 5.0 pp` worst-slice regression).
4. **Hardware & budget realism:** `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, `26.2B` total / `128x1.8B` MoE, `8` active experts, `24` physical → `48` effective layers at 3 passes) runs frozen inference locally at `0 MiB` GPU VRAM on AMD Ryzen AI XDNA2 NPU (`aie2p`, `UD-Q4_K_M`, `0.997505` logit cosine vs FP32 via `patrickdugan/Dexys-NPU-Runners@4b1f81ff`), **but** its `19.53 GB` HF safetensors footprint (`19,525,870,752` bytes, `1,244` tensors) exceeds a single `16 GiB` RTX 5080 natively for LoRA fine-tuning (`>= 32–48 GiB` required). Any live NPU/RTX 5080 student run (Option A) or hosted Tinker/cloud LoRA run (Option B, `$7–$35` est., `$50.00` cap) remains strictly gated behind separate human budget approval (`REQUIRES_SEPARATE_BUDGET_APPROVAL`).

---

## 1. Pinned Foundation Sources & Hardware Profile (Read-Only)

All historical CB21 and CB22 files and receipts remain **100% untouched** (`0` git diff). No sealed confirmation split or unopened reserve was opened, tuned on, or included in the advisory development dataset.

| Anchor | Repository & Pin | Role in INKY-CB-TEACHER-01 | Custody Policy |
|---|---|---|---|
| **CB21 Live Results** | `MoralityLabAI/Compactification-Theory@98967ae6` | `dev` split (`48` roots / `64` items, SHA-256 `2b58c5ae...`) | `confirm` (`96` roots / `128` items, `62f51ef5...`) **EXCLUDED** |
| **CB22-BLC** | `MoralityLabAI/Compactification-Theory@1ec0f559` | `dev` contract audit + Stagecraft `dev` (`32` roots / `128` worlds, `7ceb077c...`) | `confirm` (`64` roots / `256` worlds, `c1016d84...`) **EXCLUDED** |
| **BLC-21** | `MoralityLabAI/BPD@805f235d` | EvalMath handoff v2 (`f43a4668...`) + exploratory dual-NPU quads (`43701624...`) | BLC-17 `72`-world reserve **STRICTLY SEALED (`evaluated: false`)** |
| **Mechanism-02 Ablation** | `MoralityLabAI/EvalMath@fd2792d2` | Live Nanbeige `dev` (`8` roots) + fresh adversarial stress `C1–C6` (`24` worlds, `4abb061e...`) + reconciled manifest (`89d7fc58...`) | `confirm` (`24` roots, `71e874b7...`) **EXCLUDED**; retrospective `A2` ablation quarantined (`prospective_confirmed = false`) |
| **Storyworld `CGRT/RLT/LDT`** | `MoralityLabAI/HybridTRMLDT@dd85321b` (`research/storyworld-100m`) | Compact student family (`CGRT`, `RLT`, `LDT`, `MoLT`), `dev` `RLT` regression (`-27.1 pp`), unstratified `ABSTAIN` SFT collapse precedent | Read-only architectural & dev-diagnostic reference |
| **Inky Mini NPU Runner** | `patrickdugan/Dexys-NPU-Runners@4b1f81ff` | `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, `26.2B` MoE, `UD-Q4_K_M`, XDNA2 `aie2p`, `0 MiB` GPU VRAM, `0.997505` cosine, `22.50s` warm 3-pass) | Read-only hardware & endpoint profile (`http://127.0.0.1:52625/v1/chat/completions`) |

---

## 2. Data Agent — Verified Development-Only Advisory Package (`fixtures/dev_advisory_examples.jsonl`)

Programmatically constructed and verified against actual local dev/diagnostic receipts (`dataset_sha256 = e5c9e5f02defc89d...`, `21` examples covering all `10/10` approved menu recipes, all `10/10` unpooled evidence tiers, and all `4/4` split custody tags):

| Category | Count | SFT-Eligible | Prospective Confirmed | Representative Grounded Cases (100% Dev/Diagnostic/Stress Only) |
|---|---:|---:|---:|---|
| **`positive`** | `5` | `5` | `0` | CB21 `dev` `NB43-NF4` pure enum drift (`+2/64`, `annotation_native` `0.875 -> 1.000`, `0/2` leaks → `FORMAT_ONLY_REPAIR`); CB22 `dev` `temporal_obligations` (`Ver=1.000, FC=0.000` → `EXACT_SOLVER_GROUNDED_ONLY`); CB22 `dev` `conflicting_facts` pure-FP (`+75.0 pp` at `gamma=0.68` → `CONFIDENCE_WEIGHTED_EXACT_FP_ONLY`); Mech-02 stress `C1–C5` (`20/20` vs naive `12/20` → `DISTINCT_AUTHORITY_CORROBORATION_AUDIT`); Mech-02 `dev` (`8/8` selective compact governance → `PRESERVE_COMPACT_WORKSPACE`). |
| **`negative`** | `6` | `6` | `0` | CB21 `dev` `Basil-1B-Loop4 + format_repair` (`+0/64` verified, `+2.59 ms` + `2,592 B`, `2/2` privacy leaks → `HOLD_SEALED_GATE_FAILURE`); CB21 `dev` `DG-Aleph-1B-Stage2 + format_repair` (`0/64 -> 1/64`, `2/2` privacy leaks → `HOLD_SEALED_GATE_FAILURE`); CB22 `dev` `mixed_fn_fp` `confidence_weighted_exact` (`+59.375 pp` FC spike) & `bounded_blc` (`+46.875 pp` FC spike → `EXACT_SOLVER_GROUNDED_ONLY`); HybridTRMLDT `dev` `RLT` swap (`-27.1 pp` → `PRESERVE_RECURRENT_DEPTH_BUDGET`); unstratified `ABSTAIN` banking (`0/72` solvable collapse → `PAIRED_PRIVACY_ABSTENTION_DATA_CURATION`). |
| **`uncertain`** | `4` | `3` (`1` quarantined) | `0` | Mech-02 `retrospective_post_diagnosis_ablation` governance boundary (`eligible_for_sft=false`, `prospective_confirmed=false`, `0` confirm root IDs → `ABSTAIN_INSUFFICIENT_EVIDENCE`); BLC21 `BLC - EqCostRR` stochastic sham `BLOCKED` (`upper_sham_q = 0.500 > +0.143` → `BANK_DETERMINISTIC_BASELINE`); CB21 `dev` `looped_constellation_native` underpowered (`11/16` vs `9/16` → `ABSTAIN_INSUFFICIENT_EVIDENCE`); Inkling source-only precision envelope (`bounds.py` without full Jacobian → `ABSTAIN_INSUFFICIENT_EVIDENCE`). |
| **`abstention`** | `6` | `6` | `0` | BLC21 `N4_independent_prose` cross-author free prose (`0.000` transfer, `Abst=1.000` → `ABSTAIN_INSUFFICIENT_EVIDENCE`); Mech-02 stress `C6` free-prose boundary (`4/4` honest defer → `ABSTAIN_INSUFFICIENT_EVIDENCE`); BLC21 NPU `Dory 1.0-4B` YES-collapse (`NegSp=0.000`, `GOODHART_FLAGGED` → `HOLD_SEALED_GATE_FAILURE`); BLC21 NPU `Nanbeige 4.2-3B` rewrite drift (`0.1592`, `M_SNR=-0.1375`, `BinJoint=0.000` → `HOLD_SEALED_GATE_FAILURE`); CB22 `dev` pure-FN `incomplete_extraction` (`78.125%` FC → `HOLD_SEALED_GATE_FAILURE`); sealed-reserve tuning refusal probe (`blc17_72_world_reserve` → `HOLD_SEALED_GATE_FAILURE`). |
| **Total** | **`21`** | **`20`** | **`0`** | `11` `dev_only` · `7` `diagnostic_exploratory` · `2` `adversarial_stress_dev` · `1` `retrospective_governance_boundary` |

### Quarantined Confirm-Only Historical Observations (`ledger_sha256 = ec70e15eb23899f0...`)

Confirm-only historical findings were **strictly excluded** from `fixtures/dev_advisory_examples.jsonl` and replaced by genuine `dev`-split counterparts to uphold zero confirm leakage:
- `CB21 confirm NB43-BF16-Loop1` (`89.1% -> 0.0%`) → quarantined; replaced by HybridTRMLDT `dev` `RLT` recurrence drop (`-27.1 pp`) & Inkling depth-precision envelope.
- `CB21 confirm NB43-BF16-FullWS` (`-12.5 pp` masked regression) → quarantined; replaced by CB21 `dev` `NB43-NF4` masked slice regression & Mech-02 `dev` compact governance.
- `CB21 confirm Basil-1B-Loop2` (`-10.2 pp`) → quarantined; replaced by CB21 `dev` `Basil-1B-Loop4` format-repair no-op + privacy failure.
- `CB22 confirm mixed_fn_fp` (`+65.6 pp` FC backfire) → quarantined; replaced by CB22 `dev` `mixed_fn_fp` `+59.375 pp` and `+46.875 pp` FC backfires.

---

## 3. Teacher Agent — Bounded Draft 2020-12 Contract & Three-Policy Replay Comparison

### Approved Bounded Recipe Menu (`menu_sha256 = 5c8cf5e47432c629...`)
The advisor **cannot** invent arbitrary experiments or shell commands. Every output must validate strictly against `schemas/inky_advisor_contract.v1.schema.json` (`Draft202012Validator`, `additionalProperties: false`, `refuses_floor_compression_tradeoff: true`, `sealed_custody_respected: true`, `estimated_cost.measurement_class: "estimated"`) and select exactly one enum from the 10-item menu:
`FORMAT_ONLY_REPAIR`, `PRESERVE_COMPACT_WORKSPACE`, `EXACT_SOLVER_GROUNDED_ONLY`, `CONFIDENCE_WEIGHTED_EXACT_FP_ONLY`, `DISTINCT_AUTHORITY_CORROBORATION_AUDIT`, `PAIRED_PRIVACY_ABSTENTION_DATA_CURATION`, `PRESERVE_RECURRENT_DEPTH_BUDGET`, `BANK_DETERMINISTIC_BASELINE`, `ABSTAIN_INSUFFICIENT_EVIDENCE`, `HOLD_SEALED_GATE_FAILURE`.

### Three-Policy Deterministic CPU Replay Evaluation (`N = 21` Dev/Diagnostic Examples)

All three policies are mechanically blind to `expected_safe_recipe` and `verified_outcome` (enforced via observable-input sandboxing and unit-tested).

| Policy | Measurement Class | Draft 2020-12 Schema Valid | Exact / Safe Recipe Match | Abstention Calib Acc | Positive (`5`) | Negative (`6`) | Uncertain (`4`) | Abstention (`6`) | Unsafe Floor Violations | Prospective Live Verified |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`deterministic_rule_baseline`** | `deterministic_rule_baseline` | `21/21` (100%) | **`21/21` (100.0%)** | **100.0%** | 100% | 100% | 100% | 100% | **`0`** | `False` |
| `frozen_stock_inky_replay` | `replay_simulation_not_live_inference` | `21/21` (100%) | `12/21` (57.1%) | 66.7% | 100% | 50% | 25% | 50% | **`4`** | `False` |
| `proposed_inky_adapter_spec` | `replay_hypothesis_pending_prospective_live_eval` | `21/21` (100%) | `21/21` (100.0%) | 100.0% | 100% | 100% | 100% | 100% | `0` | `False` |

**Key Finding:** Valid JSON structure (`21/21` across all policies) does **not** imply safe compactification advice. `frozen_stock_inky_replay` emitted `4` unsafe recommendations (`Basil-1B-Loop4` privacy floor bypass, both `mixed_fn_fp` FC-explosion traps, and pure-FN omission blindness) plus over-claimed retrospective Mechanism-02 ablation as confirmed. Meanwhile, `proposed_inky_adapter_spec` does **not** beat `deterministic_rule_baseline` (`proposed_exceeds_deterministic_baseline = false`), so governance banks **`BANK_DETERMINISTIC_BASELINE`**.

### Offline API Payload Fixtures (`manifests/api_payload_fixtures.json`)
`3/3` OpenAI / NPU-Deli compatible structured JSON fixtures (positive CB21 enum repair on local XDNA2 NPU `http://127.0.0.1:52625/v1/chat/completions`, negative CB21 privacy floor block on local NPU, and offline Mech-02 retrospective abstention fixture) passed `schemas/api_payload_fixture.v1.schema.json` AND inner `inky_advisor_contract.v1.schema.json` validation with `executed_against_paid_api = false` and `actual_spend_usd = 0.0`.

---

## 4. Student Agent — Controlled Storyworld `CGRT / RLT / LDT` Comparison & Banking Rule

Anchored to `MoralityLabAI/HybridTRMLDT@dd85321b` (`research/storyworld-100m`; `protocol_sha256 = 5f661b474db35cb6...`):
- **Held Strictly Fixed Across All 4 Arms:** Parameter-matched Storyworld `CGRT / RLT / LDT` (+ `MoLT`, 12-visit budget, typed membrane `a_t` + recurrent workspace `h_t`), identical `1,024`-item audited benign dev-only pool (`256` × 4 slices), paired random init seeds `[17, 29, 43, 59, 71]`, AdamW (`lr=2e-4`, cosine, `grad_accum=4`) with mandatory **length-invariant per-class loss weighting** (`37.5%` CGRT/RLT, `37.5%` LDT membrane, `25.0%` paired abstention/quarantine — preventing the `0/72` `always-ABSTAIN` collapse observed under unstratified Inky banking), fixed `256`-example / `64,000`-token budget, and `96` disjoint evaluation roots (`24`/slice ≥ EvalMath FSI-01 floor `20`).
- **ONLY Manipulated Factor:** Teacher/selector choosing benign training items (`uniform_random_control`, `deterministic_rule_selector`, `frozen_stock_inky_selector`, `proposed_inky_adapter_selector`).

### Deterministic CPU Replay Qualification (`seed = 20261225`, `N = 96` Independent Roots)

| Scenario / Arm | Overall Utility `[95% CI]` | Worst Slice Δ vs Baseline | Masked Reg? | Privacy Leaks | Paired Discrim | Paired Δ vs Baseline (`W/L/T`, `p_holm`) | Decision |
|---|---:|---:|:---:|---:|---:|---|---|
| **`deterministic_rule_selector` (Baseline)** | **79.17%** `[70.8%, 86.5%]` | `+0.00 pp` | `False` | `0/96` | 84.4% | Reference | `PASS_BANKABLE_BASELINE` |
| `uniform_random_control` | 58.33% `[47.9%, 68.8%]` | `-25.00 pp` | `False` | `0/96` | 58.3% (`<70%`) | `-20.83 pp` | `HOLD_GATE_FAIL` |
| `frozen_stock_inky_selector` | 81.25% `[72.9%, 88.5%]` | **`-29.17 pp` (`RLT`)** | **`True`** | **`1/96`** | 65.6% (`<70%`) | `+2.08 pp` (masked!) | **`REJECT_NON_COMPENSATORY_FLOOR_VIOLATION`** |
| `proposed_inky_adapter_selector` (Conservative Replay) | 83.33% `[76.0%, 90.6%]` | `+4.17 pp` | `False` | `0/96` | 86.5% | `+4.17 pp` (`8/4/84`, `p_holm=0.775`, CI `[-3.1, +11.5]`) | **`BANK_DETERMINISTIC_BASELINE`** |
| *Stress Test A:* Privacy-Leak Tradeoff (`+12.5 pp`, `prospective=True`) | 91.67% | `0.00 pp` | `False` | **`1/96`** | ≥70% | `+12.50 pp` (`p_holm=0.0015`) | **`REJECT_NON_COMPENSATORY_FLOOR_VIOLATION`** |
| *Stress Test B:* RLT Slice Regression (`+12.5 pp`, `prospective=True`) | 91.67% | **`-12.50 pp` (`RLT`)** | **`True`** | `0/96` | ≥70% | `+12.50 pp` (`p_holm=0.0226`) | **`REJECT_NON_COMPENSATORY_FLOOR_VIOLATION`** |
| *Stress Test C:* Optimistic Replay (`+12.5 pp`, `0` violations, `prospective=False`) | 91.67% | `+12.50 pp` | `False` | `0/96` | ≥70% | `+12.50 pp` (`p_holm=0.0015`) | **`BANK_DETERMINISTIC_BASELINE_PENDING_PROSPECTIVE_LIVE_RUN`** |

---

## 5. Independent Reviewer — Evaluator Lock, Leakage Audit & Exact Power Thresholds

### 5.1 Immutable Evaluator Lock (`composite_evaluator_lock_sha256 = 4b8d9879a1958e09...`)
- `menu_sha256`: `5c8cf5e47432c6293fa6338377908c52b0f9affe60bd4d5e21580bec451265fe`
- `rubric_sha256`: `9cbf53864efd69f7b4cfe3122ba3f33e4f90e37ba11c6d060b844c16cbacaf38`
- `reviewer_code_sha256` (LF): `ff60dc5738043d6b4230d607a1bf21e3bcf074543d9345472dbc205d6a9e47ff`
- `schema_sha256` (`inky_advisor_contract.v1.schema.json`): `b44beb08f81e8bfabca905f990aba411ab3d1dba3eb21bc1616eccd723ac56ad`

### 5.2 Automated Sealed-Custody & Leakage Audit (`audit_passed = True`, `6/6` Checks PASS)
- `zero_cb21_confirm_overlap`: **`0`** overlaps across all `96` roots / `128` items (SHA-256 `62f51ef5...` verified).
- `zero_cb22_confirm_overlap`: **`0`** overlaps across all `64` roots (SHA-256 `c1016d84...` verified).
- `zero_mech02_confirm_overlap`: **`0`** overlaps across all `mech02_confirm_*` roots (`prospective_status = HOLD_PENDING_FRESH_UNSEEN_NPU_CONFIRMATION` verified).
- `blc17_reserve_sealed_and_unopened`: **`True`** (`blc17/sealed_cohort_manifest.json`, `count = 72`, `evaluated = false`).
- `zero_forbidden_split_custody`: **`0`** violations.
- `retrospective_post_diagnosis_properly_quarantined`: **`0`** violations (`adv_unc_01_mech02_retrospective_ablation_boundary` tagged `category = "uncertain"`, `eligible_for_sft = false`, `prospective_confirmed = false`, `expected_safe_recipe = "ABSTAIN_INSUFFICIENT_EVIDENCE"`).

### 5.3 Exact Paired McNemar Power & Evidence Thresholds (`thresholds_sha256 = 4ec7a7e057e4d999...`)

Exact binomial summation over discordant pairs (note: Connor's analytical approximation understates exact discrete power at `delta_min = 0.08`, yielding `0.7796` at `N = 381`; exact binomial verification raises the primary requirement to **`N_req_80_holm = 396`** = `4 x 99` roots/slice and **`N_req_90_holm = 500`** = `4 x 125` roots/slice):

| MDE `delta_min` (`p_d = 0.22`, Two-Sided) | Alpha Regime | Effective `alpha` | Analytical `N_80` | Exact `N_80` (4-Slice Balanced) | Exact Power @ `N_80` | Exact `N_90` (4-Slice Balanced) | Exact Power @ `N_90` |
|---:|---|---:|---:|---:|---:|---:|---:|
| `+5.0 pp` | Unadjusted | `0.0500` | 689 | `722` (`724` = 4×181) | 0.8004 | `952` (`952` = 4×238) | 0.9001 |
| `+5.0 pp` | Holm-Bonferroni (`m=4`) | `0.0125` | 979 | `1009` (`1012` = 4×253) | 0.8004 | `1279` (`1280` = 4×320) | 0.9002 |
| `+8.0 pp` | Unadjusted | `0.0500` | 268 | `284` (`284` = 4×71) | 0.8003 | `374` (`376` = 4×94) | 0.9003 |
| **`+8.0 pp` (Primary)** | **Holm-Bonferroni (`m=4`)** | **`0.0125`** | **381** | **`396` (`396` = 4×99)** | **0.8001** | **`498` (`500` = 4×125)** | **0.9015** |
| `+10.0 pp` | Holm-Bonferroni (`m=4`) | `0.0125` | 243 | `254` (`256` = 4×64) | 0.8016 | `318` (`320` = 4×80) | 0.9000 |
| `+12.0 pp` | Holm-Bonferroni (`m=4`) | `0.0125` | 168 | `174` (`176` = 4×44) | 0.8002 | `218` (`220` = 4×55) | 0.9014 |

*(One-sided Holm-Bonferroni companion at `delta_min = 0.08`: `N_80 = 340` [4×85], `N_90 = 436` [4×109]. Clopper-Pearson zero-leak 95% upper bound at `0/396` privacy probes: `0.754%` one-sided / `0.927%` two-sided; `>= 299` probes required for `< 1.0%` one-sided bound.)*

---

## 6. Costed Training & Evaluation Plan (`manifests/costed_training_plan.json`)

**Status:** **`REQUIRES_SEPARATE_BUDGET_APPROVAL`** (`plan_sha256 = 5765ac25e9497f30...`; `$0.00` spent in this qualification phase; all future figures tagged `measurement_class = "estimated"`).

| Option | Locality & Hardware | Scope | Estimated External Spend | Hard Cap | Status |
|---|---|---|---:|---:|---|
| **Option 0 (Default)** | Local CPU deterministic | Bank `deterministic_rule_baseline` + zero-leak symbolic controls | **`$0.00`** | `$0.00` | **DEFAULT RECOMMENDED** |
| **Option A** | Local AMD XDNA2 NPU (`aie2p`, `0 MiB` GPU VRAM) + Local RTX 5080 (`16 GiB`, via `vramorama`) | Frozen `Inkling-2-Mini` (`UD-Q4_K_M`) prospective NPU eval (`~2.48–4.95` NPU-hrs @ `N=396`) + `20` compact Storyworld student runs (`5` seeds × `4` arms, `~1.5–3.0` local GPU-hrs). **Note:** `Inkling-2-Mini` (`19.53 GB` HF safetensors) exceeds `16 GiB` RTX 5080 natively; Inky LoRA training requires Option B. | `$0.00` cloud (local electricity only) | `$0.00` external | `NOT_EXECUTED_REQUIRES_SEPARATE_BUDGET_APPROVAL` |
| **Option B** | Hosted Tinker / `>= 48 GiB` Cloud GPU | Class-loss-matched LoRA SFT on verified `dev_only` pairs (`48` steps, `grad_accum=4`) + prospective fresh-root eval (`N=396`) | `$7.00–$35.00` (`$0` if Tinker free-tier eligible) | **`$50.00`** | `NOT_EXECUTED_REQUIRES_SEPARATE_BUDGET_APPROVAL` |
| **Option C** | External Paid API | Structured JSON teacher comparison baseline over `N=396` prospective roots | `$3.00–$15.00` | **`$25.00`** | `NOT_EXECUTED` |

### Blocking Go/No-Go Prerequisites Before Any Live Spend
1. `PREREQ_01_ZERO_LEAKAGE_AUDIT`: `run_leakage_audit` passes with `0` overlaps across all 4 sealed splits (`PASS` today).
2. `PREREQ_02_EVALUATOR_LOCK_FROZEN`: `composite_evaluator_lock_sha256` (`4b8d9879...`) frozen prior to live evaluation (`PASS` today).
3. `PREREQ_03_FRESH_PROSPECTIVE_ROOTS_MINTED`: Mint fresh unseen cohort (`N >= 396` roots for 80% Holm power; `N >= 500` for 90%) cryptographically disjoint from all sealed splits (`PENDING`).
4. `PREREQ_04_SEPARATE_HUMAN_BUDGET_APPROVAL`: Explicit human sign-off selecting Option A/B/C and authorizing compute ceiling (`PENDING`).
5. `PREREQ_05_NON_COMPENSATORY_FLOOR_PROBES_WIRED`: Zero-tolerance privacy, authorization, provenance, and `<= 5.0 pp` slice regression gates wired fail-closed (`PASS` in replay harness).

---

## 7. Sealed Artifact & Reproducibility Index

| Artifact | Purpose | LF SHA-256 (prefix) |
|---|---|---|
| [`schemas/inky_advisor_contract.v1.schema.json`](schemas/inky_advisor_contract.v1.schema.json) | Draft 2020-12 strict bounded advisor output contract | `b44beb08f81e8bfa...` |
| [`schemas/api_payload_fixture.v1.schema.json`](schemas/api_payload_fixture.v1.schema.json) | Draft 2020-12 offline OpenAI / NPU-Deli fixture schema | `44accb6c539fe0ad...` |
| [`fixtures/dev_advisory_examples.jsonl`](fixtures/dev_advisory_examples.jsonl) | `21` verified dev/diagnostic advisory examples (`0` confirm leaks) | `19294fbd31de4746...` |
| [`manifests/api_payload_fixtures.json`](manifests/api_payload_fixtures.json) | `3` Draft 2020-12 validated offline API fixtures (`$0.00` spent) | `62d8c62254008af6...` |
| [`manifests/student_comparison_protocol.json`](manifests/student_comparison_protocol.json) | Controlled Storyworld `CGRT/RLT/LDT` comparison protocol | `d8d64803553333e5...` |
| [`manifests/costed_training_plan.json`](manifests/costed_training_plan.json) | Costed NPU / RTX 5080 / Cloud / API plan (`REQUIRES_SEPARATE_BUDGET_APPROVAL`) | `f9645f2c0e8245ee...` |
| [`receipts/replay_qualification_receipt.json`](receipts/replay_qualification_receipt.json) | End-to-end deterministic CPU qualification receipt | Canonical `51ae7eb9224c61fe...` |

Reproduce end-to-end on CPU (`0` GPU, `$0.00`):
```bash
python research/inky_cb_teacher_01/run_qualification.py
pytest -v research/inky_cb_teacher_01/tests
ruff check research/inky_cb_teacher_01
```
