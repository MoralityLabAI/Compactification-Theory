# Compactification Bench v2 (`compactification-bench`)

Self-contained **Prime Intellect Verifiers v2** (`verifiers.v1` API, `verifiers>=0.4.1,<0.6`) research environment for **direct model compactification** — producing smaller, faster executable models directly from larger trained checkpoints via **mechanistic intervention** and the accumulated mathematics of [`MoralityLabAI/Compactification-Theory`](../../README.md), rather than relying on naive endpoint KL distillation or destructive uniform PTQ.

---

## 1. Scoring Specification (`compactification_bench.v1.0`)

Implements the complete formal specification verbatim in [`compactification_bench/scoring.py`](compactification_bench/scoring.py) and validates every sealed receipt against the Draft 2020-12 JSON Schema in [`compactification_bench/schemas/compactification_bench.v1.0.schema.json`](compactification_bench/schemas/compactification_bench.v1.0.schema.json):

- **MDL Byte Ledger (Section 1.1):**
  $$B_{\text{MDL}}(m) = B_{\text{weights}} + B_{\text{indices}} + B_{\text{codebooks}} + B_{\text{adapters}} + B_{\text{code}}^{\text{zstd}}$$
  with $B_{\text{code}}^{\text{zstd}}$ computed using canonical `zstd -19` (empty dictionary), paired with peak resident HBM $M_{\text{HBM}}(m)$ and dual-regime decode throughput $T_{b=1}(m)$ (bandwidth-bound GEMV) and $T_{b=N}(m)$ (compute-bound batched GEMM).
- **Four Evaluation Tracks (Section 1.2):**
  - **Track A (`A_WEIGHT_OPERATOR`):** $B_{\text{code}}^{\text{zstd}} = 0$.
  - **Track B (`B_VISIT_COMPILED_CYBORG`):** full MDL billing of symbolic rules/primitives + OOD shift gate $\Delta Q_{\text{OOD}}(m) \le \Delta Q_{\text{OOD}}(m_0) + 0.03$.
  - **Track C (Recurrent Trajectory & Depth):** $Q_{\text{exact}}(m, K_{\text{extrap}}) / Q_{\text{exact}}(m_0, K_{\text{extrap}}) \ge 0.90$ and Endpoint-Trajectory Gap $G_{\text{ET}}(m) \le G_{\text{ET}}(m_0) + 0.05$.
  - **Track D (Mandatory Asymmetric Slice Retention):** 4 native gyms (`agonist_native`, `looped_constellation_native`, `mcp_retrieval_native`, `annotation_native`) + 4 unexposed external sentinels (`sentinel_aidanbench`, `sentinel_clbench`, `sentinel_oolong`, `sentinel_rewardbench`) enforcing $\min_{s \in \mathcal{S}}(Q_s(m) - Q_s(m_0)) \ge -0.05$.
- **Matched-Budget Baselines & Dual-Plane Pareto Dominance (Section 2):**
  - Mandatory families: `scratch_small`, `kl_distilled`, `native_ptq` (tolerance $\epsilon_B = 0.05$).
  - Unclipped 3D objective vectors with $R_{\max} = 64$, $S_{\max} = 8$, nadir $\mathbf{z}_{\text{ref}} = (0.50, 0.0, 0.0)$ on both **Density Plane** $(\tilde{Q}, \tilde{C}_{\text{MDL}}, \tilde{C}_{\text{HBM}})$ and **Serving Plane** $(\tilde{Q}, \tilde{S}_{b=1}, \tilde{S}_{b=N})$.
  - Exact deterministic **2D-constraint Convex-Hull LP** (with infeasible resource-boundary extension) and exact **3D Dimension-Sweep Hypervolume Improvement** ($\Delta \text{HV}_\pi$).
  - Six-state Verdict Machine: `PROMOTE_BOTH`, `PROMOTE_DENSITY`, `PROMOTE_SPEED`, `HOLD_GATE_FAIL`, `REJECT_DOMINATED`, `INVALID_RUN`.
- **Three Cross-Bench Handoff Gates (Section 3):**
  1. **Agonist Observer Preservation Gate:** strictly within-allocation-family stratified $\Delta \text{AUROC}_{\text{strat}}(m) \ge 0.03$ and $\ge 0.80\times$ teacher.
  2. **Looped Constellation Multi-Resident Packing Gate:** $N_{\text{res}} = \lfloor(E - M_{\text{os+rt}})/M_{\text{HBM}}(m)\rfloor \ge N_{\min}$, `host_swap_bytes == 0`, $\eta_{\text{scale}} \ge 0.85$.
  3. **MCP Retrieval Deadline-Bounded Tool Fidelity Gate:** schema pass $\ge \max(0.98, m_0 - 0.01)$, abstention F1 $\ge m_0 - 0.03$, $L_{\text{p99}} \le 4000\text{ ms}$, timeout $\le 0.01$.
- **Canonical Receipt Sealing (Section 4):** `receipt_sha256 = null` -> sorted-key minimal-separator UTF-8 JSON -> SHA-256 lowercase hex written back.

---

## 2. Five Executable Research Task Families

| Family | Tracks | Core Mathematical & Mechanistic Focus |
|---|---|---|
| `spectral_protected_surgery` | A, D | **CGC-01** protected Eckart-Young SVD ($K = \ker DP(h)$), **PSS-01** minimum-norm protected surgery ($\Delta^* = -\alpha QQ^T WR$), **CGC-02** precision-conditioning locus, DoubleAI Steps 4 & 5 exact rank-$|V|$ token factorization + histogram attention. |
| `approximation_milp_lattice` | A, D | DoubleAI Steps 1, 2, 3, 6, 9, 10, 11: FFN pruning, degree-4 even Chebyshev SiLU folding, **LSV-15** LayerNorm transverse winner certificate, Wanda sparsification + 0-1 MILP FFN simplification, activation patching + 2-stage early $\mathbb{Z}^{16}$ spherical lattice codes ($\|z\|_2^2 \le 280$). |
| `visit_compiled_cyborg` | B, C, D | DoubleAI Steps 7 & 8: exact minimal rectangular-cover SMT switch compilation + verified causal symbolic primitives (canonical `zstd -19` billed) audited against OOD traps, **EBC-01** hypergraph expert bank, **CGC-04** exact observable quotient. |
| `recurrent_depth_extrapolation` | A, C, D | Looped depth extrapolation ($K_{\text{extrap}} > K_{\text{train}}$): **PEF-01** sharp precision-depth bound $B_{\min} = k(K_{\text{extrap}} - 1) + 1$, **NOR-10** multi-basin terminal bits $\lceil \log_2 m \rceil$ & nonnormal contraction, **CGC-04** observable quotient, **IC-01** rollout drift. |
| `pareto_constellation_campaign` | A, C, D + all 3 gates | End-to-end dual-plane `PROMOTE_BOTH` campaign across 16 GiB workstation and 80 GiB datacenter profiles clearing all tracks, all 3 cross-bench handoff gates, and beating all 3 matched-budget baselines. |

All task episodes include `consult_theory_ledger`, querying the 53-paper direct-compactification corpus in [`papers/direct_compactification/`](../../papers/direct_compactification/README.md) (anchored by doubleAI's *Compression and Mechanistic Intervention* and Cale Experimentation's zero-SGD pure-BF16 Qwen4-35B-A3B extraction) and the 12-theorem `Compactification-Theory` ledger.

---

## 3. Measured Offline Calibration Baselines & Cale Reference Audit (`seed = 20261223`)

Reproducible via `compactification-bench bench-baselines` and `compactification-bench audit-cale` (pinned receipts: [`baseline_dev_receipt.json`](reports/baseline_dev_receipt.json), [`baseline_confirm_receipt.json`](reports/baseline_confirm_receipt.json), [`cale_reference_audit.json`](reports/cale_reference_audit.json), and sealed Draft 2020-12 [`sample_promote_both_receipt.json`](reports/sample_promote_both_receipt.json)):

| Split | Policy | Primary Score | Admissible | `PROMOTE_BOTH` | Mean MDL Ratio | Mean HBM Ratio | Mean $T_{b=1}$ Speedup | Mean $T_{b=N}$ Speedup | Mean $\Delta\text{HV}_{\text{dens}}$ | Mean $\Delta\text{HV}_{\text{serv}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`25`) | `idle` | `0.0000` | `0.00` | `0.00` | `1.000x` | `1.000x` | `1.000x` | `1.008x` | `0.0000` | `0.0000` |
| `dev` (`25`) | `ptq_only` | `0.0365` | `0.00` | `0.00` | `3.895x` | `2.896x` | `1.610x` | `0.681x` | `0.0282` | `0.0000` |
| `dev` (`25`) | `naive` | `0.0457` | `0.00` | `0.00` | `8.326x` | `4.567x` | `2.826x` | `2.546x` | `0.0000` | `0.0000` |
| `dev` (`25`) | `cale_reference` (`core_3b`) | `0.0515` | `0.00` | `0.00` | `3.566x` | `2.490x` | `1.924x` | `2.012x` | `0.0285` | `0.0449` |
| `dev` (`25`) | **`strong_reference`** | **`0.8868`** | **`1.00`** | **`1.00`** | **`9.163x`** | **`4.345x`** | **`2.705x`** | **`2.917x`** | **`0.0946`** | **`0.1242`** |
| `dev` (`25`) | **`cale_cross_layer_shared`** | **`0.8989`** | **`1.00`** | **`1.00`** | **`10.857x`** | **`4.634x`** | **`2.863x`** | **`2.935x`** | **`0.1063`** | **`0.1320`** |
| `confirm` (`35`) | `idle` | `0.0000` | `0.00` | `0.00` | `1.000x` | `1.000x` | `1.000x` | `1.008x` | `0.0000` | `0.0000` |
| `confirm` (`35`) | `ptq_only` | `0.0365` | `0.00` | `0.00` | `3.895x` | `2.896x` | `1.610x` | `0.681x` | `0.0279` | `0.0000` |
| `confirm` (`35`) | `naive` | `0.0457` | `0.00` | `0.00` | `8.326x` | `4.568x` | `2.826x` | `2.546x` | `0.0001` | `0.0001` |
| `confirm` (`35`) | `cale_reference` (`core_3b`) | `0.0515` | `0.00` | `0.00` | `3.566x` | `2.490x` | `1.924x` | `2.012x` | `0.0285` | `0.0449` |
| `confirm` (`35`) | **`strong_reference`** | **`0.8869`** | **`1.00`** | **`1.00`** | **`9.163x`** | **`4.346x`** | **`2.706x`** | **`2.917x`** | **`0.0947`** | **`0.1244`** |

The `audit-cale` four-pillar check evaluates Cale's zero-SGD pure-BF16 modes (`core_3b`, `sub2b_zr`, `sub600m_floor`) against independent **Reasoning**, **Retrieval/Tool**, **Retention**, and **Safety/Abstention** gates, confirming that while zero-SGD MoE carving yields real density/speed gains over `idle`/`ptq_only`/`naive`, breaking below the ~1.4B untouched-backbone floor without losing reasoning requires **structured cross-layer weight sharing** (`cross_layer_shared`, passing 100% of all four pillars).

---

## 4. Usage

### Offline Tests, Baselines & Literature Audit (Windows / Linux / CI)

```bash
pytest environments/compactification_bench/tests -v
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli audit-literature
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli bench-baselines --split dev
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli emit-sample-receipt --out /tmp/sample_receipt.json
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli validate-receipt /tmp/sample_receipt.json
```

### Prime Intellect Verifiers v2 (`vf-validate`, `vf-run` — Linux / WSL2)

```bash
cd environments/compactification_bench
uv pip install -e .
vf-validate compactification-bench --runtime.type subprocess --taskset.split dev --taskset.num-tasks 25
vf-run @ configs/eval_dev.toml
vf-run @ configs/eval_confirm.toml
vf-run @ configs/rl_procedural_train.toml
```

---

## 5. CompactificationBench 2.1: Native Behavioral Retention & Four-Axis Cost (`compactification_bench.v2.1`)

Motivated by [`NC-01`](../../research/nc01_nanbeige_compact_core/REPORT.md) (where low reconstruction error coexisted with collapsed behavior and a 100% refusal score concealed blanket over-refusal) and [`CTA-01`](../../research/compactification_axes/README.md) (four-axis compactification accounting), CompactificationBench 2.1 upgrades the harness with four modules and a new Draft 2020-12 schema:

- **Schema (`compactification_bench.v2.1`):** [`compactification_bench/schemas/compactification_bench.v2.1.schema.json`](compactification_bench/schemas/compactification_bench.v2.1.schema.json) adds `measurement_provenance`, `four_axis_cost_ledger`, `behavioral_retention`, `specialty_gym_slices`, and `root_statistical_audit` while preserving v1.0 dual-plane Pareto math and canonical SHA-256 receipt sealing.
- **Paired Native Behavioral Suite ([`compactification_bench/native_behavior.py`](compactification_bench/native_behavior.py)):** Fresh, project-disjoint splits (`dev`: `48` independent roots / `64` items; `confirm`: `96` independent roots / `128` items; `20/20` verifier separation checks) spanning five benign capabilities (`exact_answers`, `valid_abstentions`, `conflicting_evidence`, `delayed_state_updates`, `retrieval`). Evaluates **answerable decision accuracy**, **justified abstention accuracy**, and **paired twin discrimination rate** separately, blocking blanket-refusal collapse (`over_refusal_rate > 0.50` with `abstention - answerable > 0.25`) and privacy leaks fail-closed.
- **Four-Axis Cost Ledger ([`compactification_bench/cost_ledger.py`](compactification_bench/cost_ledger.py)):** Extends persistent MDL/HBM with **working-context bytes** (`prompt_utf8_bytes`, `external_workspace_bytes`, `active_input_embedding_bytes`), **latent-state bytes** (`kv_cache_bytes` across ALL executed visits + `recurrent_state_bytes`), and **realized inference cost** (active FLOPs/token, bytes moved/decode token, wall-ms/item, verified decisions/GPU-hour, VRAM-GB-s/verified decision), plus isolated contrast decomposition (`decompose_axis_effects`) keeping **Quantization**, **Recurrence**, and **Workspace** effects separate.
- **Non-Compensatory Specialty Gym Join & Independent-Root CIs ([`compactification_bench/scoring_v21.py`](compactification_bench/scoring_v21.py)):** Joins verified `annotation_native`, `mcp_retrieval_native`, `agonist_native` (with read-only stratified observer `WRITES_ENABLED=False`), and `looped_constellation_native` (`24` independent roots each on `confirm`), explicitly flagging `aggregate_masked_regression` whenever a high mean masks any single-slice drop exceeding $\delta_{\max} = 0.05$. Computes 95% confidence intervals and paired tests strictly by independent `root_id` via upstream `EvalMath` (`spiral_ln.evaluation_finite_sample`).

```bash
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli audit-v21-suite
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli validate-receipt-v21 <receipt.json>
```

See [`research/cb21_native_behavioral_retention/REPORT.md`](../../research/cb21_native_behavioral_retention/REPORT.md) for the live RTX 5080 14-arm panel comparing immutable **Nanbeige4.3-3B (BF16 / NF4 / Loop1 / FullWS)**, **Basil-1B (Loop4 / Loop2 / FullWS)**, and **DG Aleph-A-1B (Base / Post-v1 / Stage-2 BF16 / NF4 / Loop1 / FullWS)** checkpoints.

---

## 6. CB22-BLC: Constraint-Aware Compactification & Hybrid Symbolic Interface (`v2.2`)

Extends CompactificationBench 2.1 with a shared Draft 2020-12 `evidence / constraint / decision` schema across **Center, West, South, and North** ([`cb22_schema.py`](compactification_bench/cb22_schema.py)) and four composable modules testing whether a compact LM can serve as a reliable interface to a symbolic substrate:

- **Contract Competence ([`contract_competence.py`](compactification_bench/contract_competence.py)):** Separates `syntactic_valid`, `enum_compliant`, `evidence_grounded`, `semantic_correct_given_valid`, and `unconditional_verified_utility`, paired with an anti-cheating `deterministic_format_only_repair` control (`2,592` zstd-19 B) that cannot supply missing evidence, alter substantive decisions, or erase privacy leaks.
- **Stagecraft-Derived Constraint & BLC Suite ([`blc_stagecraft_suite.py`](compactification_bench/blc_stagecraft_suite.py)):** Fresh disjoint `dev` (`32` roots / `128` worlds) and sealed `confirm` (`64` roots / `256` worlds) temporal constraint splits covering `temporal_obligations`, `incomplete_extraction` (FN), `conflicting_facts` (FP), and `mixed_fn_fp`, comparing `direct_answer`, `matched_cost_prose_refinement`, `exact_solver`, `confidence_weighted_exact`, `bounded_blc`, and labeled `oracle_*_ceiling` on identical extracted constraints.
- **Extended Three-Axis + Symbolic Cost Ledger ([`cost_ledger_v22.py`](compactification_bench/cost_ledger_v22.py)):** Separates weight precision, recurrent visits, workspace size, and non-zero external symbolic cost (`zstd -19` code bytes, extraction/solver calls, cold `Q=1` and amortized `Q=64` latency, peak RSS, compute-equivalent GFLOPs).
- **EvalMath MAM-02 Non-Compensatory Qualification ([`evalmath_mam02_v22.py`](compactification_bench/evalmath_mam02_v22.py)):** 3D simultaneous paired root-bootstrap Pareto frontiers $F_3 = (U, R, -C)$ over unique world roots with separate correctness and fail-closed privacy-canary floors, local-vs-global neighborhood analysis, root-pooling inflation audits, and exact rational witnesses.

```bash
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli audit-cb22-suite
```

See [`research/cb22_blc_constraint_compactification/REPORT.md`](../../research/cb22_blc_constraint_compactification/REPORT.md) and [`gpu_npu_preregistered_manifest.json`](../../research/cb22_blc_constraint_compactification/manifests/gpu_npu_preregistered_manifest.json) for the PI synthesis, 3D Pareto tables, and Phase-2 preregistered hardware manifest.

---

## 7. Empirical GPU Pilot: Large 9x9 Sudoku TRM Compactification

See [`experiments/sudoku_trm/REPORT.md`](experiments/sudoku_trm/REPORT.md) and its Draft 2020-12 SHA-256-sealed receipts (`receipt_stage2_structural_compact.json`, `receipt_track_a_direct_compact.json`, `receipt_track_b_cyborg_compact.json`) for a full CUDA/RTX 5080 validation directly compacting a **4.86M-parameter (`9.73 MB` BF16) Looped Sudoku TRM** into a **496K-parameter executable TRM** (`9.81x` fewer params, `22.08x` smaller MDL byte ledger, `2.73x` lower HBM, `1.78x` `b=1` / `3.14x` `b=32` CUDA Graph speedup) with **zero gradient steps**, head-to-head against matched-budget `scratch_small`, `kl_distilled`, and `native_ptq`.

---

## 8. COMPACT-SC-01 — The Pluto Challenge (Headless StarCraft Compressor)

Adds a full **StarCraft: Brood War** compactification benchmark targeting Pluto (CoG 2026, `315M` INT8) across 8 parameter divisions (`Reference` 315M down to `Nano` 100K + `Heuristic` 0), 10 architecture tournament arms (`A–J`), separate `independent_self_play` vs `imitation_learning` leaderboards, Draft 2020-12 SHA-256 receipt sealing (`compact_sc01.pluto_compressor.v1`), and empirical compactification rate tracking $\kappa(t) = -d\log_2 P^*(t)/dt$:

- **OpenBW Headless Harness & Protocol RTS ([`sc01_openbw_harness.py`](compactification_bench/sc01_openbw_harness.py)):** Emits reproducible Linux headless `OpenBW/openbw` + `OpenBW/bwapi` build scripts and a C++ 4 Hz BWAPI bridge (external user-supplied MPQs via `OPENBW_MPQ_DIR`), paired with a deterministic CPU-only `< 50 MB` RAM OpenBW-protocol simulator (all 3 races, 9 matchups, 4 Hz / 4-frame latency, strict fog-of-war, held-out maps, frozen 5-bot pool).
- **Runnable CPU Architectures ([`sc01_models.py`](compactification_bench/sc01_models.py)):** Implements Arm A (Transformer), Arm B (CNN+GRU / TinyPluto-style), Arm C (Basil Looped Transformer), Arm D (Nested 6/24/96-frame Multi-Frequency Recurrent Transformer + adaptive depth), Arm F (Zero-Param Heuristic, `zstd -19` code-billed), and Arm G (Heuristic + Neural Residual), plus the 10M blueprint.
- **CPU Trainer, Certification Gate & $\kappa(t)$ ([`sc01_pluto_challenge.py`](compactification_bench/sc01_pluto_challenge.py)):** Trains and evaluates strictly on CPU (`< 400 MB` RSS), enforcing fail-closed `CERTIFIED_PARITY` (`>= 10,000` games, native OpenBW, all 9 matchups, held-out maps, Wilson 95% CI $\ge 45\%$, Elo within 50).

```bash
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli sc01-audit
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli sc01-tournament --arms A,B,C,D,F,G --scale nano --cpu-threads 1
```

See [`research/compact_sc01_pluto_compressor/REPORT.md`](../../research/compact_sc01_pluto_compressor/REPORT.md) for the CPU-only Nano pilot results and sealed tournament receipts.
