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

## 5. Empirical GPU Pilot: Large 9x9 Sudoku TRM Compactification

See [`experiments/sudoku_trm/REPORT.md`](experiments/sudoku_trm/REPORT.md) and its Draft 2020-12 SHA-256-sealed receipts (`receipt_stage2_structural_compact.json`, `receipt_track_a_direct_compact.json`, `receipt_track_b_cyborg_compact.json`) for a full CUDA/RTX 5080 validation directly compacting a **4.86M-parameter (`9.73 MB` BF16) Looped Sudoku TRM** into a **496K-parameter executable TRM** (`9.81x` fewer params, `22.08x` smaller MDL byte ledger, `2.73x` lower HBM, `1.78x` `b=1` / `3.14x` `b=32` CUDA Graph speedup) with **zero gradient steps**, head-to-head against matched-budget `scratch_small`, `kl_distilled`, and `native_ptq`.

For **Basil-1B → Tiny Modules** (AMD XDNA2 NPU `0 MiB` GPU VRAM, Tracks A/B/C: TRMs, independent safety LDT qualification, reasoning LDTs + `INTELLECT-3-RL/logic` 4-way routing ablation, and real Basil-1B weight CGC-01 raw vs step-balanced RMS tests), see [`experiments/basil_tiny_modules/REPORT.md`](experiments/basil_tiny_modules/REPORT.md).
