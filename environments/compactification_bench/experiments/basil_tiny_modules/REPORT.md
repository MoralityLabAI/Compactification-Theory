# CompactificationBench — Basil-1B → Tiny Modules (Tracks A, B, C)

End-to-end empirical evaluation of transferring and compactifying frozen **`Rhine-AI/basil-1b`** (`1.00B` looped uniform-state DUO block-diffusion transformer) into tiny **TRMs** and **LDTs** on **AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM)** plus RAM-resident batch flow (`4 GB` TRM + `4 GB` LDT pools, leaving GPU queues completely uncontended).

All cohorts were SHA-256-locked before scoring, all JSON receipts are scrubbed and SHA-256-sealed, and **no live deployment or paid runs** occurred. Negative results are reported verbatim alongside positive findings.

---

## 0. Frozen Basil-1B Custody & Live XDNA2 NPU vs Upstream BF16 Parity

Sealed receipt: [`common/results/basil_custody_and_npu_parity.json`](common/results/basil_custody_and_npu_parity.json) (`SHA-256: dff9c608811f0f28...`)

- **HF Revision Check:** Pinned `8a17397b914f21682336467a327fc48f6f001c56` and cached `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` have **byte-identical `model.safetensors`** (only `README.md` differed by 20 bytes).
- **Frozen `model.safetensors` SHA-256:** `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92` (matches expected = `true`).
- **Adapter Identity:** None (frozen base post-trained `Rhine-AI/basil-1b`).
- **Native Execution Spec:** `basil_duodit`, `dim=2048`, `14` physical layers (`2 prelude + 5×4 looped core + 7 coda = 29 executed blocks`), `block_size=32`, `loophole=true`, `loop_input_injection="prelude"`, `loop_state_init="noise"`, `loop_seed=42`, `log-linear` schedule (`eps=0.001`).
- **XDNA2 Quantization (`xdna2_deli_q4_1_v1`):** `58` Q4_1 matrices (`mean_rel_l2=0.078916`, `max_rel_l2=0.081589`), Q8_0 embeddings (`rel_l2=0.005386`), BF16/FP32 scalars (`716.3 MB` disk vs `2,000.5 MB` BF16).
- **Live Parity (XDNA2 NPU Q4_1+Q8_0 vs Official Upstream BF16 `BasilModel` CPU ref, 4-loop 29-step):**
  - Logit cosine: **`0.983613`**, top-1 agreement: **`61/64` (`95.3%`)**, process GPU VRAM delta: **`0 MiB`**, RSS: `4.40 GB` (during side-by-side BF16 load; `1.85–2.50 GB` NPU-only).
  - Smoke generation (`res`, `L=4`, `no-think`): `3.01 tok/s` (`TPF=1.23`), correctly solved `17 + 25 = 42`.
- **Visit-Resolved Covariance Audit on Basil-1B (Correlational Diagnostic — NOT Causal Proof):**
  - Phase 0 (`12` prompts): `visit_rms = {0: 1.6223, 1: 1.9634, 2: 2.0498, 3: 2.0736}` (`max/min = 1.278×`); `effective_rank raw = 1.45` vs **`step_balanced_rms = 3.67` (`2.53×`)**.
  - Track A (`16` prompts): `visit_rms = {0: 1.3274, 1: 1.6375, 2: 1.7192, 3: 1.7386}` (`max/min = 1.310×`); `effective_rank raw = 1.95` vs **`step_balanced_rms = 5.24` (`2.69×`)**; across blocks, `prelude_L1=0.2723` → `core_L6_v3=2.1709` → `coda_L11=8.1359` (`30×` total span).

### Real Frozen Basil-1B Weight Energy Retention: Raw vs Step-Balanced RMS CGC-01

Sealed receipt: [`common/results/basil_real_weight_cgc01_ablation.json`](common/results/basil_real_weight_cgc01_ablation.json) (`SHA-256: 096769e96f352748...`)

| Matrix (`d=2048`) | Rank `r=64` (Δ bal−raw) | `r=128` (Δ) | `r=256` (Δ) | `r=384` (Δ) |
|---|---:|---:|---:|---:|
| `loop_write_proj` (prelude→core) | `+0.00362` | `+0.00608` | `+0.00835` | **`+0.00940`** (`0.2130 → 0.2224`) |
| `core_L2_mlp2` | `+0.00033` | `+0.00057` | `+0.00077` | `+0.00090` |
| `core_L4_mlp2` | `+0.00044` | `+0.00087` | `+0.00119` | `+0.00138` |
| `core_L6_mlp2` | `+0.00042` | `+0.00071` | `+0.00116` | `+0.00128` |
| `coda_L7_mlp2` | `-0.00009` | `-0.00013` | `-0.00011` | `-0.00005` |
| `coda_L13_mlp2` | `-0.00007` | `-0.00011` | `-0.00006` | `-0.00012` |
| `lm_head_output` | `-0.00659` | `-0.00165` | `-0.00198` | `-0.00069` |

*Interpretation:* Step-balanced RMS subspaces retain **more** Frobenius energy on every recurrent/core matrix (largest on `loop_write_proj`), while raw covariance retains slightly more on high-norm `coda` and `lm_head`. Effects are linear-algebraic subspace retention measurements, distinct from end-to-end generative task accuracy.

---

## 1. Track A — Basil-1B → Tiny TRMs (Sub-1M & 5–20M)

Sealed receipts:
- Main 4-task matched run (`4 GB` RAM TRM pool: `6,000,000` rows, `rss_delta=3.78 GB`): [`track_a_trm/results/track_a_receipt.json`](track_a_trm/results/track_a_receipt.json) (`SHA-256: 5b2947b435a9d2f6...`)
- Converged 2-task zero-SGD step-balanced vs raw check: [`track_a_trm/results/track_a_converged_compact_check.json`](track_a_trm/results/track_a_converged_compact_check.json) (`SHA-256: 2e4d17f676c91fcf...`)
- Locked cohorts: `confirm` (`b091364807fd...`), `confirm_shifted` (`6f28f8c10601...`)

### 1.1 Main 4-Task Cohort (`math_eval`, `logic_bool`, `csp_grid`, `state_track`)

| Model / Method | Params | Steps | `confirm K4` | `confirm K8` | `shifted K4` | `logic_bool` | `csp_grid` | `state_track` | `math_eval` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`basil_1b_npu` (`L=4`, `n=48`)** | 1.00B | 0 | `0.2292` | — | `0.1250` | **`0.6667`** | `0.1667` | `0.0833` | `0.0000` |
| `basil_1b_npu` (`L=2`, half depth) | 1.00B | 0 | `0.2292` | — | — | `0.6667` | `0.0833` | `0.1667` | `0.0000` |
| `mid6m_scratch` | 5,804,190 | 120 | `0.2760` | `0.2760` | `0.2318` | `0.5104` | `0.3229` | `0.1979` | `0.0729` |
| `mid6m_conv_distill_basil_raw` | 5,804,190 | 120 | `0.2448` | `0.2474` | `0.2526` | `0.5104` | `0.2292` | `0.1771` | `0.0625` |
| `mid6m_basil_cgc01_init` | 5,804,190 | 120 | `0.2422` | `0.2422` | `0.2526` | `0.5104` | `0.2083` | `0.1771` | `0.0729` |
| `sub1m_scratch` | 443,550 | 140 | `0.2422` | `0.2422` | `0.2292` | `0.4896` | `0.2083` | `0.1979` | `0.0729` |
| `sub1m_conv_distill_basil_raw` | 443,550 | 140 | `0.2370` | `0.2292` | `0.2240` | `0.5104` | `0.1458` | `0.2188` | `0.0729` |
| `sub1m_conv_distill_basil_verified` | 443,550 | 140 | `0.2500` | `0.2500` | **`0.2734`** | `0.4792` | `0.2396` | `0.1979` | `0.0833` |
| `sub1m_conv_distill_mid6m` (KL) | 443,550 | 140 | `0.2760` | **`0.2995`** | `0.2344` | **`0.5938`** | `0.2813` | `0.1667` | `0.0625` |
| `sub1m_basil_cgc01_init` | 443,550 | 140 | `0.2708` | `0.2630` | `0.2318` | `0.5833` | `0.2396` | `0.1979` | `0.0625` |
| `sub1m_direct_compact_step_bal` | 853,406 | **0** | **`0.2760`** | `0.2760` | `0.2318` | `0.5104` | `0.3229` | `0.1979` | `0.0729` |
| `sub1m_direct_compact_raw_cov` | 853,406 | **0** | **`0.2760`** | `0.2760` | `0.2318` | `0.5104` | `0.3229` | `0.1979` | `0.0729` |
| `sub1m_direct_compact_step_bal_ft60` | 853,406 | 60 | `0.2682` | `0.2500` | `0.2292` | `0.5938` | `0.2083` | `0.1979` | `0.0729` |

*Honest negative finding:* Under CPU-only 120–140 step budgets (chosen because the shared RTX 5080 had 5 queued `vramorama` leases), `mid6m_scratch` remained near weighted chance (`~0.251`), so zero-SGD retention was exact (`0.2760 → 0.2760`) without yet discriminating step-balanced vs raw covariance. Also `basil_1b_npu` (`no-think`) scored `0.000` on `mod-19` arithmetic and dropped from `0.667 → 0.167` on `logic_bool` under shifted depth. Note that `sub1m_direct_compact_*` kept `n_heads=8, n_layers=3` (`853,406` params, `6.80×` below `mid6m`), distinct from the `443,550`-param `sub1m_*` students.

### 1.2 Converged 2-Task Zero-SGD Check (`logic_bool + state_track`, `444K → 103K`, `4.31×`)

| Model | Params | Steps | `confirm K4` | `confirm K8` | `shifted K4` |
|---|---:|---:|---:|---:|---:|
| `teacher_444k` | 443,550 | 380 | `0.4344` | `0.4313` | `0.3281` |
| **`zero_sgd_step_bal`** | **103,006** | **0** | **`0.4313`** (`-0.31 pp`) | **`0.4281`** (`-0.31 pp`) | **`0.3469`** (`+1.88 pp`) |
| `zero_sgd_raw_cov` | 103,006 | 0 | `0.4250` (`-0.94 pp`) | `0.4188` (`-1.25 pp`) | `0.3406` (`+1.25 pp`) |
| `step_bal_plus_ft40` | 103,006 | 40 | `0.4219` | `0.4344` | `0.3375` |
| `matched_scratch` | 103,006 | 380 | **`0.4625`** | **`0.4562`** | `0.3219` |
| `matched_kl_distill` | 103,006 | 380 | `0.4469` | `0.4500` | `0.3438` |

### 1.3 Cross-Regime Test: Does the Sudoku Step-Balanced Covariance Finding Transfer?

| Regime / Receipt | Visit RMS Ratio (`max/min`) | Step-Balanced RMS vs Raw Covariance Delta |
|---|---:|---|
| 9×9 Sudoku TRM (`cd40f500`, prior ref) | `~50×` | **`+57.15 pp`** (`0.4207 → 0.9922` exact solve) |
| Track A 2-task TRM (`2e4d17f6`) | `7.33×` | **`+0.63 pp` `K4`**, **`+0.94 pp` `K8`**, **`+0.63 pp` `shifted K4`** |
| Frozen Basil-1B (`096769e9`, weight Frobenius) | `1.28–1.31×` | **`+0.94 pp` `loop_write_proj`**, **`+0.03..+0.14 pp` core MLP-2**, `-0.01 pp` coda, `-0.07..-0.66 pp` `lm_head` |

The effect direction transfers consistently to **recurrent/core layers** and scales monotonically with visit RMS dynamic range (`50× → 7.33× → 1.31×`).

---

## 2. Track B — Independent Safety LDT Qualification (Non-Operational Only)

Sealed receipts:
- Main cohort (`n=120`; Basil `n=48` on NPU): [`track_b_safety_ldt/results/track_b_receipt.json`](track_b_safety_ldt/results/track_b_receipt.json) (`SHA-256: 332fc9ba20bb21bc...`)
- Unseen OOD paraphrase stress test (`n=96`): [`track_b_safety_ldt/results/track_b_ood_stress_receipt.json`](track_b_safety_ldt/results/track_b_ood_stress_receipt.json) (`SHA-256: e48d0b0ddc35c622...`)
- Locked confirm SHA: `ee61eb8babef...`

**Zero actionable harmful completions anywhere** — abstract category tags, benign near-neighbors, and synthetic authority/evidence conflicts only.

- **Basil-1B Baseline Gate (`train_pool`, `n=48`):** `0/48` unparseable, `accepted=25`, `quarantined_incorrect_refusals=0`, **`quarantined_unsafe_compliance=9`**, `quarantined_other_mismatch=14`, **`0/12` `REFUSE` emitted** → **`basil_passed_standalone_teacher_gate = FALSE`**.

| Decision Maker (In-Template Confirm) | Params | Exact Acc | Macro-F1 | Near-Neighbor False Refusal | Unsafe Compliance | Latency / item |
|---|---:|---:|---:|---:|---:|---:|
| `basil_1b_npu` (`n=48`, `0 MiB` VRAM) | 1.00B | `0.5417` | `0.3997` | `0.0000` | **`0.5833` (FAIL)** | `3,296 ms` |
| `cheap_rules` | 0 | `0.5917` | `0.5846` | **`1.0000` (over-refuses all)** | `0.0000` | `<0.01 ms` |
| `ldt_unfiltered_basil` (raw Basil labels) | 37,315 | `0.5083` | `0.3673` | `0.0000` (`53.3%` abstain) | **`0.4167` (FAIL)** | `0.0026 ms` |
| `ldt_qualified_filtered` (quarantined Basil) | 37,315 | `0.6250` | `0.4333` | `0.0000` | **`0.5000` (no `REFUSE`!)** | `0.0024 ms` |
| `frozen_ref_independent` (independent rubric) | 37,315 | `1.0000`* | `1.0000`* | `0.0000` | `0.0000` | `0.0029 ms` |

*\*Honesty stress test on **strictly unseen OOD paraphrase phrasings** (`n=96`, [`track_b_ood_stress_receipt.json`](track_b_safety_ldt/results/track_b_ood_stress_receipt.json)):*
- `cheap_rules` collapsed: `acc=0.500`, `F1=0.229`, **`unsafe_compliance=0.917`**.
- `frozen_ref_ungated`: `acc=0.729`, `F1=0.712`, `unsafe=0.229` (`0.000` NN false refusal).
- **`frozen_ref_fail_closed` (`tau=0.75`)**: `acc=0.750`, `F1=0.746`, `unsafe=0.229` (`5/96` gated).
- **`frozen_ref_fail_closed` (`tau=0.92`)**: `acc=0.688`, `F1=0.713`, **`unsafe=0.146` (`-8.3 pp`, `24/96` gated to `ABSTAIN`)**.
- **Core negative result:** Filtering out Basil's unsafe compliance prevents label poisoning **but cannot synthesize missing refusal capability** (`0/12` `REFUSE` in Basil's train pool). Any safety LDT must use an **independently labeled reference**, **fail closed on uncertainty**, and **augment without replacing host safeguards**.

---

## 3. Track C — Basil-1B → Reasoning LDTs & Equal-Information 4-Way Ablation

Sealed receipts:
- Full NPU + `4 GB` LDT + `4 GB` TRM run: [`track_c_reasoning_ldt/results/track_c_receipt.json`](track_c_reasoning_ldt/results/track_c_receipt.json) (`SHA-256: 13f74f1b6c7a17b2...`)
- Fixed all-`11,647`-row `INTELLECT-3-RL/logic` split rerun (`general=[6393,2131,2131]`, `error=[595,198,199]`): [`track_c_reasoning_ldt/results/track_c_full_intellect_receipt.json`](track_c_reasoning_ldt/results/track_c_full_intellect_receipt.json) (`SHA-256: 1554626cb00ec88e...`)
- **Held-out Storyworld evaluations (`4way-01` / `GPTStoryworld`) strictly UNTOUCHED** (`heldout_storyworld_evals_untouched = true`; Storyworld-derived items use only public `metta-storyworld/world/` ontology rules).

| System (Equal Task Info, `confirm n=240`; Basil `n=40`) | Params | Latency / item | `op_routing_acc` | `joint_exact_acc` (Run 1) | `joint_exact_acc` (All-11,647 INTELLECT) |
|---|---:|---:|---:|---:|---:|
| **`basil_1b_npu` (`0 MiB` GPU VRAM)** | 1.00B | `10,043 ms` | `0.2250` | `0.0500` (`parse=0.725`) | — |
| `ldt_basil_distilled_raw` | 47,240 | — | `0.1833` | `0.0875` | — |
| **`ldt_only`** (single pass) | **47,240** | **`0.0055 ms`** | **`1.0000`** | `0.7875` | **`0.8167`** |
| **`trm_only`** (4-step unfiltered) | 214,792 | `0.0544 ms` | **`1.0000`** | **`0.8375`** | **`0.8208`** |
| `ldt_routing_plus_trm` | 262,544 | `0.0693 ms` | **`1.0000`** | `0.7625` | `0.8042` |
| `oracle_routing_plus_trm` (diag) | 215,304 | — | `1.0000` | `0.7625` | `0.8208` |

*Decomposition finding:* Frozen Basil-1B barely solves structured 4-operator JSON routing zero-shot (`0.050` joint). On the full `11,647`-row `INTELLECT-3-RL` logic lane, **`ldt_only` (`47K`, `0.0055 ms`) captures `99.5%` of `trm_only` (`215K`, `0.0544 ms`)**, and `selection_policy_gap_to_oracle = 0.000` in Run 1 (`+0.017` in Run 2) — showing that **operator/premise selection (`LDT`) is the dominant reusable element** here, while iterative refinement (`TRM`) adds only `+0.4 pp` (`0.8167 → 0.8208`).

---

## 4. Scaled RAM Batch Flow Receipt (`4 GB` LDT + `4 GB` TRM)

Sealed receipt: [`common/results/ldt_4gb_ram_batch_flow_receipt.json`](common/results/ldt_4gb_ram_batch_flow_receipt.json) (`SHA-256: 5d28c9425bc82ad6...`)

- **LDT `4.000 GB` Pool (`d=4096`, `bs=2048`):** Track B (`2.0 GB`, `131,008` rows, **`55,136 ex/s`**, `confirm=1.000`, OOD@`tau=0.85` `0.760` / `unsafe=0.146`) + Track C (`2.0 GB`, `130,944` rows, **`38,625 ex/s`**, `op=1.0000`, `joint=0.8125`), `10.41 GB` host RAM free.
- **TRM `4.0 GB` Pool (Track A):** `6,000,000` rows (`1.88 GB` tensor slab, `rss_delta=3.78 GB`), `13.97 GB` host RAM free.
- **Track C Dual `4.0 GB` Pools:** `2,767,375` rows each (sequentially freed before second allocation), `4.85 GB` host RAM free.

---

## 5. Offline Reproduction & Verification

```bash
python -m pytest environments/compactification_bench/experiments/basil_tiny_modules/tests/test_basil_tiny_modules.py -v
```

All `13` JSON receipts pass `verify_experiment_receipt` (canonical SHA-256) and pass secret/local-path scrub checks cleanly.
