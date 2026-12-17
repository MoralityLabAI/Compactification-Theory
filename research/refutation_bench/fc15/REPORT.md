# FC-15: AMD XDNA2 NPU LLM Prover & Nonlinear Neural Policy Evaluation on FC-14

**Status:** Passed (`FC15_OFFLINE_RECEIPT_PASS`, `FC15_NPU_AUDIT_PASS`, `FC15_MANIFEST_PASS`).
**Base:** `MoralityLabAI/Compactification-Theory` `research/fc14-infinite-locus-certificates` (`edebcdb6608917c8993311f3665f8e9d0b46ee21`).
**Stack:** Pure Python 3.12 stdlib (`int` / `fractions.Fraction` / Q16.16 fixed-point integer MLP; zero floats in offline training/audit, zero external packages in CI) + live AMD Ryzen AI XDNA2 NPU (`Strix Point`, `aie2p`, 8 columns / 32 cores, **`0 MiB` discrete GPU VRAM**).

---

## 1. Motivation & Experimental Questions

In [FC-14](../fc14/REPORT.md), the non-saturating infinite-domain `(Z, B)` bidirectional certificate gym broke tight-budget saturation (`random_legal` scored `13.24%` at `K = 8` vs `100.00%` for `obstruction_guided`), and revealed a sharp generalization failure for the train-only linear baseline: `learned_linear` scored `83.33%` on `dev` at `K = 8` but dropped **`-19.44 pp`** to `63.89%` on `ood_higher_rank` ($r \in \{5, 6\}$) because the sharp Brownawell–Masser offset threshold $-\binom{r}{2} = -r(r-1)/2$ is quadratic in $r$.

**FC-15** puts FC-14 to real experimental use across two orthogonal axes, with every proposed positive or negative certificate independently checked by [FC-14/verifier.py](../fc14/verifier.py) (**0 false certificates** across all runs):

1. **Experiment A (`neural_prover.py`) — Nonlinear MLP vs Rank-Invariant Relational Learning (Strictly `train`-Only, All 216 Tasks):**
   - Does generic nonlinear hidden capacity (`learned_mlp`, a deterministic 2-layer ReLU MLP trained in exact Q16.16 fixed-point arithmetic over continuous `(r, offset, slope)` features without encoding $-\binom{r}{2}$) close the OOD gap?
   - Does replacing non-invariant raw coordinates with rank-invariant algebraic deficit features (`offset + r*(r-1)//2`, `slope - 1`) inside a **purely learned linear policy** (`learned_symbolic_rel`, zero hardcoded action rules, trained strictly on the 96 `train` tasks) close the OOD gap to `100.00%`?
2. **Experiment B (`npu_prover.py` & `audit_npu_receipt.py`) — Live AMD Ryzen AI XDNA2 NPU LLM Prover:**
   - How does a real local 3B LLM running on the AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM) perform zero-shot in closed-loop verifier-guided interaction across `dev`, `ood_higher_rank`, and `ood_higher_degree` under strict budget `K = 8`?
   - Can every single recorded NPU action trace and accepted certificate be replayed and independently re-verified offline on CPU GitHub Actions CI (`audit_npu_receipt.py`)?

---

## 2. Experiment A: Nonlinear Neural vs Relational Provers (All 216 Tasks)

Both new provers are trained **strictly on FC-14's 96 `train` tasks** (264 expert demonstration steps, $r \in \{2, 3, 4\}$ only, zero OOD leakage, zero hardcoded action rules) and evaluated across all 4 splits and budgets $K \in \{4, 6, 8, 12, 16\}$ ([offline_receipt.json](offline_receipt.json)):

- **`learned_mlp` (`ExactFixedPointMLPPolicy`):** 2-layer ReLU MLP (`D_s = 49, D_a = 60, H = 32`, `3,553` parameters) trained for 20 epochs in exact Q16.16 fixed-point integer arithmetic via structured multi-class hinge backpropagation. Verified across 3 integer seeds (`1501` canonical, `1502`, `1503`). Receives continuous numeric `(r, max_off, cur_off, act_off, max_slp, cur_slp, act_slp)` plus public invariant flags — **without** $-\binom{r}{2}$.
- **`learned_symbolic_rel` (`LearnedSymbolicRelPolicy`):** Exact integer averaged perceptron (same linear learning rule as FC-14's `learned_linear`, 12 shuffled epochs, `814` nonzero integer weights, converging to **0 updates by epoch 7**) over rank-invariant algebraic deficit tags (`offset + r*(r-1)//2 < 0`, `offset + r*(r-1)//2 >= 0`, `slope >= 1`, tightest-valid bound indicators) — **zero hardcoded action rules**.

### Overall Solve Rate Across Budgets $K \in \{4, 6, 8, 12, 16\}$ (216 Tasks, 0 False Certificates)

| Budget $K$ | `random_legal` (5 seeds) | `goal_first_heuristic` | `learned_linear` (FC-14) | `learned_mlp` (seed 1501) | `learned_mlp` (3-seed mean) | `learned_symbolic_rel` | `obstruction_guided` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4` | 6.20% | 20.37% | 64.81% | 87.50% | 91.82% | **100.00%** | **100.00%** |
| `6` | 10.00% | 32.41% | 79.17% | 88.43% | 92.13% | **100.00%** | **100.00%** |
| **`8`** | **13.24%** | **43.98%** | **79.17%** | **93.98%** | **93.98%** | **100.00%** | **100.00%** |
| `12` | 21.94% | 71.30% | 84.72% | 94.44% | 94.91% | **100.00%** | **100.00%** |
| `16` | 31.39% | 84.26% | 95.83% | 95.37% | 97.22% | **100.00%** | **100.00%** |

### Split-by-Split OOD Generalization at Budget $K = 8$ (All 216 Tasks)

| Prover | Overall (216) | `train` (96) | `dev` (48) | `ood_higher_rank` (36) | Gap vs `dev` | `ood_higher_degree` (36) | Gap vs `dev` | Sharp Quad Refutations (12) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_legal` (5 seeds) | 13.24% | 16.04% | 11.67% | 12.78% | `+1.11 pp` | 8.33% | `-3.34 pp` | — |
| `goal_first_heuristic` | 43.98% | 41.67% | 45.83% | 44.44% | `-1.39 pp` | 47.22% | `+1.39 pp` | — |
| `learned_linear` (FC-14) | 79.17% | 83.33% | 83.33% | **63.89%** | **`-19.44 pp`** | 77.78% | `-5.55 pp` | 12/12 (100.00%) |
| `learned_mlp` (seed 1501) | 93.98% | 95.83% | 95.83% | 94.44% | `-1.39 pp` | **86.11%** | **`-9.72 pp`** | **0/12 (0.00%)** |
| `learned_mlp` (3-seed mean) | 93.98% | 95.83% | 95.83% | 94.44% | `-1.39 pp` | **86.11%** | **`-9.72 pp`** | **0/12 (0.00%)** |
| **`learned_symbolic_rel`** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **`0.00 pp`** | **100.00%** | **`0.00 pp`** | **12/12 (100.00%)** |
| `obstruction_guided` | 100.00% | 100.00% | 100.00% | 100.00% | `0.00 pp` | 100.00% | `0.00 pp` | 12/12 (100.00%) |

### Key Scientific Contrast (Preserved Negative Finding on `learned_mlp`)

1. **Why `learned_mlp` improves over `learned_linear` yet still fails the sharp quadratic boundary:**
   - Replacing exact-string rank buckets (`r=5`, `r=6`, `lin_margin_neg`) with continuous `(r, offset)` inputs inside a 2-layer ReLU MLP eliminates `learned_linear`'s catastrophic positive-synthesis collapse on unseen ranks, lifting `ood_higher_rank` from `63.89%` to `94.44%` across all 3 seeds (`1501`: `93.98%`, `1502`: `94.44%`, `1503`: `93.52%` overall at `K = 8`).
   - **Honest negative finding:** Across all 3 seeds, `learned_mlp` achieves **`0/12 (0.00%)`** on the sharp quadratic-boundary refutation tasks (`chebyshev_extremal` and `bm_monomial_extremal`, where `target_max_offset = -r(r-1)/2 - 1`) across all four splits (`train`: 0/4, `dev`: 0/2, `ood_higher_rank`: 0/2, `ood_higher_degree`: 0/4), producing a **`-9.72 pp` gap on `ood_higher_degree`** (`86.11%` vs `95.83%` `dev`) and stalling at `95.37%` even at `K = 16`. Without the quadratic invariant, the ReLU MLP collapses onto the majority positive-synthesis trajectory (`join_locus(wronskian)` + `set_slope(1)` + `set_offset(max_off)`) rather than separating $b < -\binom{r}{2}$ from $b \ge -\binom{r}{2}$.
2. **Why `learned_symbolic_rel` closes every OOD gap to `0.00 pp`:**
   - Using the **same linear averaged-perceptron learning algorithm** as `learned_linear` (strictly on `train`'s 96 tasks, zero hardcoded rules), expressing the state and offset actions in rank-invariant Brownawell–Masser deficit coordinates (`offset + r*(r-1)//2`) makes the optimal policy linearly separable across all ranks $r \ge 2$. Training reaches **0 updates by epoch 7**, and evaluation achieves **216/216 (`100.00%`)** at `K = 4, 6, 8, 12, 16` across all four splits (`0.00 pp` OOD gap, `12/12` sharp quadratic refutations).

---

## 3. Experiment B: Live AMD XDNA2 NPU LLM Prover Benchmark

### Hardware, Runtime & Zero-Leakage Protocol

- **Accelerator:** AMD Ryzen AI XDNA2 NPU (`Strix Point`, `aie2p`, 8 columns / 32 cores, `Turbo` power mode), **`0 MiB` discrete GPU VRAM** (verified via `nvidia-smi` + `xrt-smi`).
- **Served Model:** `qwen2.5-it:3b` (`Qwen2.5-3B-Instruct-NPU2`) served locally via FastFlowLM native XDNA2 NPU2 OpenAI server (`flm serve qwen2.5-it:3b --pmode turbo --ctx-len 4096`).
  - *Runtime engineering note:* We also probed `npu_deli.openai_server` on `nanbeige-4.2-3b` (where `--loops 1` breaks coherence since Nanbeige is natively 2-loop `22x2`, while stateless `--loops 2` re-prefills 1,400+ tokens/turn) and `dory-1.0-4b` (`--loops 1`, which correctly picked 3/3 exact gold first actions `const`, `cayley_hyperdet`, and `cubic_discriminant` on a 3-family probe, but slowed to ~20–35 s/turn on stateless single-thread Python host attention glue under concurrent background host compilation). Running the installed FastFlowLM native XDNA2 NPU2 runtime (`qwen2.5-it:3b`) executed the full 36-task closed-loop benchmark at `6.01 s/turn` (`186.91 tok/s` combined throughput) with `0 MiB` GPU VRAM.
- **Stratified Slice (Zero Cherry-Picking, Zero `train` Tasks):** Deterministic midpoint-strided 36-task slice (`select_stratified_slice(per_split=12)`): **12 `dev` + 12 `ood_higher_rank` + 12 `ood_higher_degree`** (18 positive / 18 negative; 18 Vojta / 9 Tensor / 9 Cubic).
- **Strict Accounting:** Gold-stripped `public_task_view(task)` + current `(Z, B)` state + shuffled legal untried action menu + exact verifier / counterexample feedback after each step, under budget `K = 8`. Every parse failure or invalid/out-of-range output strictly consumes 1 budget step (zero free retries).

### Cumulative Solve Curve on Live AMD XDNA2 NPU (`qwen2.5-it:3b`, 36 Tasks)

| Budget $K$ | Overall (36) | `dev` (12) | `ood_higher_rank` (12) | `ood_higher_degree` (12) | `vojta_s_unit` (18) | `tensor_222` (9) | `binary_cubic` (9) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 0.00% (0/36) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| `2` | 8.33% (3/36) | 0.00% | 16.67% | 8.33% | 0.00% | 22.22% | 11.11% |
| `4` | 30.56% (11/36) | 25.00% | 50.00% | 16.67% | 5.56% | 66.67% | 44.44% |
| `6` | 36.11% (13/36) | 33.33% | 50.00% | 25.00% | 11.11% | 77.78% | 44.44% |
| **`8`** | **44.44% (16/36)** | **41.67% (5/12)** | **50.00% (6/12)** | **41.67% (5/12)** | **11.11% (2/18)** | **100.00% (9/9)** | **55.56% (5/9)** |

### Telemetry, Reliability & Offline Re-Verification (`npu_receipt.json`)

| Metric | Value |
|---|---|
| Independently re-verified certificates (`audit_npu_receipt.py`) | **16/16** (`10` positive, `6` negative), **0 false certificates** |
| Episodes deterministically replayed through `CertificateSearchEnv` | **36/36** (bit-exact summary match) |
| Total closed-loop LLM turns | `226` (mean `6.28` turns/task) |
| Invalid-action rate (strict budget penalty) | `4.87%` (`11/226` turns) |
| Parse-failure rate (strict budget penalty) | `3.54%` (`8/226` turns) |
| Total tokens processed on XDNA2 NPU | `243,422` prompt + `10,317` completion (`253,739` total) |
| Wall time & throughput | `1,358.30 s` (`6.01 s/turn`, `186.91 tok/s` total, `7.60 tok/s` completion/wall) |
| Discrete GPU VRAM used | **`0 MiB`** |
| Frozen receipt SHA-256 | `d155104ff0e42646f1fa44e383b4f9e81e47dcc284b7fe3e5e7fb864d28ebb78` |

### Qualitative Behavior & Error Analysis of the 3B NPU LLM

- **Strong verifier-guided Tensor & Cubic performance (`9/9 = 100.00%` Tensor, `5/9 = 55.56%` Cubic):** The zero-shot 3B model reliably uses closed-loop counterexample feedback to pivot from failed positive synthesis into exact negative refutations (e.g., `fc14-dev-tneg-03` pivoting to `nonsquare_hyperdet` on step 7; `fc14-oodrank-tneg-01` refuting `negative_hyperdet` on step 2; `fc14-ooddeg-cneg-03` refuting `cubic_border_rank2_divergence` on step 3), with **zero OOD drop** on `ood_higher_rank` (`50.00%`) vs `dev` (`41.67%`).
- **Bottleneck on multi-step Vojta synthesis (`2/18 = 11.11%`) and mental discriminant arithmetic:** On Vojta tasks (42–46 actions per step), the 3B model frequently identifies `join_locus(wronskian)` on step 1 and even catches constant-tuple counterexamples (`fc14-oodrank-vneg-01`, $r = 6$, solved in 3 steps), yet burns steps toggling between sub-optimal slopes (`7/8` vs `1`) and offsets (`-13` vs `-10`) without a symbolic arithmetic tool. On fixed cubic claims such as `fc14-dev-cneg-01` (`[27, 63, 48, 12]`), attempting raw degree-4 discriminant arithmetic in-context truncates within the 96-token budget and causes parse failures.

---

## 4. Apples-to-Apples 6-Prover Comparison (Exact 36-Task NPU Slice, Budget $K = 8$)

All 6 provers evaluated on the **exact same 36 stratified tasks** (`12 dev + 12 ood_higher_rank + 12 ood_higher_degree`) at `K = 8`, verified by [audit_npu_receipt.py](audit_npu_receipt.py) into [offline_receipt.json](offline_receipt.json) (**0 false certificates**):

| Prover | Paradigm | Overall (36) | `dev` (12) | `ood_higher_rank` (12) | `ood_higher_degree` (12) | `vojta_s_unit` (18) | `tensor_222` (9) | `binary_cubic` (9) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `random_legal` (5 seeds) | Uninformed baseline | 10.00% (18/180) | 10.00% | 13.33% | 6.67% | 13.33% | 8.89% | 4.44% |
| **`xdna2_npu_llm`** (`qwen2.5-it:3b`) | **Zero-shot 3B LLM on XDNA2 NPU (`0 MiB` VRAM)** | **44.44% (16/36)** | **41.67%** | **50.00%** | **41.67%** | **11.11%** | **100.00%** | **55.56%** |
| `learned_linear` (FC-14) | Linear perceptron, raw rank/offset tags (`train`-only) | 77.78% (28/36) | 75.00% | 75.00% | 83.33% | 72.22% | 77.78% | 88.89% |
| `learned_mlp` (seed 1501) | 2-layer ReLU MLP, continuous `(r, off)` (`train`-only) | 94.44% (34/36) | 100.00% | 91.67% | 91.67% | 88.89% | 100.00% | 100.00% |
| **`learned_symbolic_rel`** | **Linear perceptron, rank-invariant deficits (`train`-only)** | **100.00% (36/36)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |
| `obstruction_guided` | Exact symbolic oracle policy | 100.00% (36/36) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

---

## 5. Scope Boundaries & Reproducibility

- **Offline CI verification without NPU hardware:** Live NPU inference requires local AMD Ryzen AI XDNA2 hardware; however, [npu_receipt.json](npu_receipt.json) freezes the complete scrubbed trajectory and every accepted certificate, and [audit_npu_receipt.py](audit_npu_receipt.py) deterministically replays all 36 episodes and independently re-verifies all 16 certificates through [FC-14/verifier.py](../fc14/verifier.py) on standard CPU Linux CI (`ubuntu-latest`).
- **Bit-exact Experiment A reproduction:** Both `learned_mlp` (Q16.16 fixed-point integer arithmetic) and `learned_symbolic_rel` (exact integer averaged perceptron) use zero floating-point operations and pure Python 3.12 stdlib, reproducing [offline_receipt.json](offline_receipt.json) byte-for-byte across Windows and Linux.

### Exact Offline Verification Commands (CI-Matched)

```sh
python3 -m unittest research.refutation_bench.fc15.test_fc15 -v
python3 research/refutation_bench/fc15/manifest.py
python3 research/refutation_bench/fc15/audit_npu_receipt.py --audit-only
python3 research/refutation_bench/fc15/audit_npu_receipt.py > /tmp/fc15-offline-receipt.json
diff -u research/refutation_bench/fc15/offline_receipt.json /tmp/fc15-offline-receipt.json
```
