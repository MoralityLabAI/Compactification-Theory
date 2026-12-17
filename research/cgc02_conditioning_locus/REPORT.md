# CGC-02: Precision-Conditioning Separation near Algebraic Exceptional Loci

**Source-only formal verification and exact-rational conditioning audit.** Bridges three lines of evidence inside `Compactification-Theory` and its companion formal program:

1. **`adapter_bits` empirical finding ([`README.md`](../../README.md)):** *"Precision goes to conditioning, not information."* Last-layer gate LoRA adapters on frozen Qwen3-0.6B (`results/sweep-1`) require 7–16 bits/weight to retain at most 0.015–0.063 bits/parameter, whereas moving the same parameter budget from layer 27 (low effective feature rank, high Hessian sharpness) to layer 24 lifts stored capacity from 106 to 2,048 bits while dropping top Hessian sharpness 25–250× and keeping the quantization knee at 7–8 bits.
2. **CGC-01 protected-kernel repair ([`research/causal_gauge_compactification/THEORY.md`](../causal_gauge_compactification/THEORY.md)):** Theorem CGC-03 requires the restricted future-public Jacobian $J|_K = DP_U(h+d) Q_0$ to have full row rank and bounded inverse $\sigma_{\min}(J|_K) \ge \gamma > 0$ so that minimum-norm public-output repair $s = -Q_0 J^\dagger e$ stays bounded and its quadratic Newton remainder $\frac{M_U}{2}\|s\|^2 \le \frac{M_U}{2\gamma^2}\|e\|^2$ remains controlled.
3. **CHS-01 algebraic exceptional loci $Z = V(\det), V(\operatorname{Det})$ and `(Z, B)` tube bounds:** Height and factor blowup occur specifically along border-rank / singular-Jacobian sequences approaching proper hypersurfaces $Z$, while outside any explicit tube $\{|\det| \ge \delta\}$ or $\{|\operatorname{Det}| \ge \delta\}$ uniform height and bit-precision ceilings hold.

> **Honest Scope Statement:** All proofs and numerical audits in CGC-02 are **source-only exact mathematics and deterministic exact-rational (`fractions.Fraction`) synthetic controls**. **No Qwen3-0.6B retraining, pretrained checkpoint execution, or learned compression claim is executed here.** References to `adapter_bits` (`results/sweep-1`, `results/deep-2`, `results/deep-3`) cite frozen, already-published measurements in the repository root `README.md`.

---

## 1. Lean 4.34.1 Formal Core (`ConditioningLocus.lean`)

Compiled standalone in pure **Lean 4.34.1** (`commit 5045d0056413266e57c625dcd7c365b10e377c52`), zero Mathlib, zero placeholders, standard axioms only (`Classical.choice`, `Quot.sound`, `propext`). Audited by [`formal_audit.py`](formal_audit.py) with machine-readable receipts in [`formal_receipt.json`](formal_receipt.json) and [`formal_axioms.txt`](formal_axioms.txt).

- **Verified theorem count:** `47` theorems (`status: CGC02_FORMAL_CORE_PASS`)
- **Source SHA-256 (`ConditioningLocus.lean`):** `457d19f1341716238072e6bbe17537e69a836e76d09f50050b6da0d8fe502a7f`

### Summary of Formalized Pillars

| Pillar | Key Theorems in `CGC02` | Exact Mechanized Result |
|---|---|---|
| **1. Bilinear / LoRA Rank-Drop Conditioning** | `mat22_solution_height_exact`, `mat22_singular_unsolvable`, `borderMat_margin_height_lower_bound`, `borderMat_quant_bits_lower_bound`, `borderMat_quant_bits_achievable`, `lora_rank1_factor_quant_obstruction` | Exact identity $\|\det(A)\| \cdot \|x\|_\infty = \|q\| \cdot \|\operatorname{adj}(A) b\|_\infty$; exact unsolvability on $V(\det)$. Along $A_M = \begin{pmatrix}1 & 1 \\ 1 & 1 + 1/M\end{pmatrix} \to V(\det)$, unit-margin height obeys $\|w\|_\infty / q \ge M$, and **every** symmetric $2^b$-level uniform quantizer (for any scale $S > 0$, even under optimal QAT!) separating $(-1, +1)$ requires $2^b \ge 2M + 4$ (sharp: achieved at $k_1 = 0, k_2 = 2^b - 2$), inherited directly by rank-1 LoRA factor $v$ — while stored information stays constant at 2 bits. |
| **2. CGC-01 Protected-Kernel Jacobian Obstruction** | `cgc_jacobian_rank_drop_obstruction`, `cgc_singular_limit_unreachable`, `cgc_repair_l2_sq_exact`, `cgc_near_singular_repair_blowup`, `cgc_newton_remainder_quadratic_blowup`, `cgc_repair_quant_bits_lower_bound` | On $V(\det(J|_K))$, any residual $e$ with $\operatorname{adj}(J|_K) e \neq 0$ has no rational repair in $K$. Away from $V(\det)$, $\det(J)^2 \|z\|_2^2 = q^2 \|\operatorname{adj}(J) e\|_2^2$; along $J_M \to V(\det)$ on $e=(0,1)$, exact repair obeys $\|z\|_\infty = M$, $\|z\|_2^2 = 2M^2$, and Newton remainder $M_U \|z\|_2^2 / 2 = M_U M^2 = \Omega(1/\det^2)$. Quantized sign-correcting repair on $e=(1,-1)$ obeys $2^b \ge 2M + 4$. |
| **3. Trilinear / SwiGLU $2\times 2\times 2$ Border-Rank Blowup** | `hyperdet_eq_slice_discriminant`, `hyperdet_gl2_u/v/w`, `rank2_hyperdet_formula`, `rank2_slice_minor_identities`, `w_tensor_not_rank2_scaled`, `border_rank2_family_exact`, `border_tensor_universal_height_blowup` | Exact Cayley slice-pencil discriminant identity $\operatorname{Det}(T) = c_1^2 - 4 c_0 c_2$ and rank-2 factorization $\operatorname{Det}(R) = (d_u d_v d_w)^2$; W-state $T_W \in V(\operatorname{Det})$ has no rank-2 decomposition over $\mathbb{Q}$. **Universal gauge-independent theorem:** for **every** exact fixed-point rank-2 decomposition of $S_M = T_M / M^2$ with arbitrary per-factor denominators $Q = q_u q_v q_w \ge 1$, we prove $Q \ge M^2$, exact cancelling summand amplitude $\|(R_1)_{000}\| / Q = M = 1/\sqrt{\operatorname{Det}(S_M)}$, and integer grid height $H \ge M$ ($\ge \log_2(2M+1)$ bits/weight), while rank stays 2 and ambient dimension stays 8. |
| **4. Explicit `(Z, B)` Tube Bounds & Orthogonal Control** | `mat22_outside_tube_height_bound`, `mat22_outside_tube_precision_ceiling`, `cgc_outside_tube_repair_l2_bound`, `tensor_outside_tube_summand_bound`, `tensor_hyperdet_tube_separates_mode_det`, `tube_candidate_monotone`, `orthogonal_control_1bit_all_labels`, `precision_conditioning_separation` | Outside $\{|\det| < \delta\}$, uniform height ($\delta \|x\|_\infty \le 2 q R R_b$), L2 repair ($\delta^2 \|z\|_2^2 \le 8 q^2 R^2 R_e^2$), and quantization-bit ceilings ($\delta (2^b-1) \|A\hat{w}-qb\|_\infty \le 4 q R^2 R_b$) hold; outside $\{|\operatorname{Det}| < \delta\}$, mode determinants obey $16 B_f^8 d_w^2 \ge \delta$ and Vandermonde slices stay bounded. Conversely, orthogonal $I_n$ ($\det = 1$) realizes all $2^n$ binary labelings ($n$ stored bits) at $b = 1$ bit/weight for every $n$. |

---

## 2. Exact-Rational Quantization-Knee Sweeps (`audit.py`, `receipt.json`)

All sweeps run in exact rational arithmetic (`fractions.Fraction`) across $M \in \{1, 2, 4, \dots, 4096\}$ using the exact symmetric $2^b$-level uniform quantizer matching [`src/adapter_bits.py`](../../src/adapter_bits.py).

### Combined Near-Locus Scaling Table ($M = 1 \dots 4096$)

| $M$ | $\log_2 M$ | $\det(A_M)$ | M1 $\|w^*\|_\infty$ | M1 Knee = LoRA = Lean LB (bits) | M1 Worst-Case $\ell_\infty$ Pred | M1 Tube Cap $B(\delta)$ | M2 $\sigma_{\min}(J_M)$ | M2 $\|z_{\text{unit}}\|_2^2$ | M2 Newton Rem ($M_U=1$) | M2 Gen Res $\le 0.1$ Knee | M3 $\operatorname{Det}(S_M)$ | M3 Shared Err $\le 0.1$ Knee | M3 Shared $\operatorname{Det}>0$ Knee | M3 Per-Factor Err $\le 0.1$ Knee |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 3 | 3 | 4 | 5 | 0.381966 | 2 | 1 | 5 | 1 | 4 | 2 | 4 |
| 2 | 1 | 1/2 | 5 | 3 | 4 | 6 | 0.219224 | 8 | 4 | 4 | 1/4 | 7 | 4 | 5 |
| 4 | 2 | 1/4 | 9 | 4 | 5 | 7 | 0.117218 | 32 | 16 | 5 | 1/16 | 9 | 6 | 7 |
| 8 | 3 | 1/8 | 17 | 5 | 6 | 8 | 0.060549 | 128 | 64 | 6 | 1/64 | 11 | 8 | 8 |
| 16 | 4 | 1/16 | 33 | 6 | 7 | 9 | 0.030762 | 512 | 256 | 7 | 1/256 | 13 | 10 | 9 |
| 32 | 5 | 1/32 | 65 | 7 | 8 | 10 | 0.015503 | 2,048 | 1,024 | 8 | 1/1024 | 15 | 12 | 10 |
| 64 | 6 | 1/64 | 129 | 8 | 9 | 11 | 0.007782 | 8,192 | 4,096 | 9 | 1/4096 | 17 | 14 | 11 |
| 128 | 7 | 1/128 | 257 | 9 | 10 | 12 | 0.003899 | 32,768 | 16,384 | 10 | 1/16384 | 19 | 16 | 12 |
| 256 | 8 | 1/256 | 513 | 10 | 11 | 13 | 0.001951 | 131,072 | 65,536 | 11 | 1/65536 | 21 | 18 | 13 |
| 512 | 9 | 1/512 | 1,025 | 11 | 12 | 14 | 0.000976 | 524,288 | 262,144 | 12 | 1/262144 | 23 | 20 | 14 |
| 1024 | 10 | 1/1024 | 2,049 | 12 | 13 | 15 | 0.000488 | 2,097,152 | 1,048,576 | 13 | 1/1048576 | 25 | 22 | 15 |
| 2048 | 11 | 1/2048 | 4,097 | 13 | 14 | 16 | 0.000244 | 8,388,608 | 4,194,304 | 14 | 1/4194304 | 27 | 24 | 16 |
| 4096 | 12 | 1/4096 | 8,193 | 14 | 15 | 17 | 0.000122 | 33,554,432 | 16,777,216 | 15 | 1/16777216 | 29 | 26 | 17 |

### Key Measured Scaling Slopes

- **Model 1 (2×2 Bilinear & Rank-1 LoRA approaching $V(\det)$):** Stored information is strictly constant at **`2.0` bits** (Cover capacity 2), while exact quantization knee grows as $\log_2(M) + 2$ (**exact slope `1.000`** for $M \ge 2$), matching Lean's sharp lower bound $\lceil \log_2(2M+4) \rceil$ on all 13/13 points. Stored-bits efficiency collapses from `0.333` bits/param-bit ($M=1$) to `0.071` bits/param-bit ($M=4096$). On $V(\det)$ ($A_\infty$), rank drops to 1 and stored information collapses to `0.0` bits.
- **Model 2 (CGC-01 Restricted Jacobian $J|_K \to V(\det)$):** Unit-residual repair squared norm $\|z\|_2^2 = 2M^2$ and quadratic Newton remainder bound ($M_U=1$) $= M^2$ grow as $1/\det^2$ (`1` $\to$ `16,777,216`). Sign-correcting repair knee (`e = (1,-1)`) and non-dyadic residual knee (`e = (1/3,-1)`, tol $\le 0.1$) both scale with **exact slope `1.000`** for $M \ge 2$. On $V(\det(J|_K))$, exact rational rank drops to 1 and orthogonal least-squares leftovers remain strictly nonzero (`||leftover||_2^2 = 1/2` for $e=(0,1)$, `2` for $e=(1,-1)$).
- **Model 3 (2×2×2 Trilinear / Gated-Product Border-Rank Family $\to V(\operatorname{Det})$):** Exact rational Cayley slice-pencil decomposition verifies $\operatorname{Det}(S_M) = 1/M^2$, cancelling summand amplitude $|(R_1)_{000}| = M$, and factor dynamic range $M^2$. Shared-scale fixed-point knee grows as $2 \log_2(M) + 5$ (**exact slope `2.000`** for $M \ge 2$), and the $\operatorname{Det}(\hat{S}_M^{(b)}) > 0$ collapse threshold is exactly $2 \log_2(M) + 2$ (**exact slope `2.000`** across all $M$). Under per-factor scaling ($S_U, S_V, S_W$), the knee grows as $\log_2(M) + 5$ (**exact slope `1.000`** for $M \ge 4$), consistent with Lean's universal lower bound $H \ge M$. Meanwhile, rank remains fixed at `2` and ambient entries fixed at `8`. On $V(\operatorname{Det})$ ($T_W$), rank-2 decomposition fails identically (true rank 3); the well-conditioned GHZ control ($\operatorname{Det} = 1$) requires only `4` bits.

---

## 3. Well-Conditioned Orthogonal Negative Controls (Away from $Z$, $\det = 1$)

To separate genuine information growth from conditioning blowup near $Z$, Model 4 scales dimension $n \in \{2, 4, 8, 16, 32, 64, 128, 256\}$ on two exact-rational orthogonal families ($\det = +1$, maximally far from $V(\det)$): axis-aligned $I_n$ and non-axis-aligned special-orthogonal Householder blocks $Q_4^{\oplus(n/4)}$ where $Q_4 = \operatorname{diag}(-1, 1, 1, 1)(I_4 - \frac{1}{2}\mathbf{1}\mathbf{1}^T)$ satisfies $Q_4^T Q_4 = I_4$ and $\det(Q_4) = +1$.

| Dim $n$ | Stored Info (bits) | $I_n$ Knee (bits/wt) | $I_n$ Efficiency (bits/param-bit) | $Q_4^{\oplus(n/4)}$ Knee (bits/wt) | $Q_4$ Min Margin | $Q_4$ Efficiency (bits/param-bit) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.0 | 1 | 1.000 | — | — | — |
| 4 | 4.0 | 1 | 1.000 | 1 | 1 | 1.000 |
| 8 | 8.0 | 1 | 1.000 | 2 | 2/3 | 0.500 |
| 16 | 16.0 | 1 | 1.000 | 3 | 4/7 | 0.333 |
| 32 | 32.0 | 1 | 1.000 | 3 | 4/7 | 0.333 |
| 64 | 64.0 | 1 | 1.000 | 3 | 4/7 | 0.333 |
| 128 | 128.0 | 1 | 1.000 | 3 | 4/7 | 0.333 |
| 256 | 256.0 | 1 | 1.000 | 3 | 4/7 | 0.333 |

- **128× information growth (`2 -> 256` bits)** away from $Z$ produces **zero bit-precision blowup** ($I_n$ slope **`0.000`**; $Q_4$ plateau slope **`0.000`** for $n \ge 16$, hard ceiling `3` bits/weight verified exhaustively over all 16 sign patterns per block).
- Contrast with Model 1: approaching $Z = V(\det)$ at constant 2-bit capacity increases required precision from `3` to `14` bits/weight (`slope 1.000`); scaling orthogonal capacity away from $Z$ increases stored information 128× at flat `1–3` bits/weight (`slope 0.000`).

---

## 4. Bridge to Frozen `adapter_bits` Observations & CGC-01

| Empirical / Theoretical Track | Phenomenon | CGC-02 Algebraic Explanation |
|---|---|---|
| `adapter_bits` `results/sweep-1` (frozen) | Last-layer gate LoRA (rank 1–8) needs 7–16 bits/weight to store only 0.015–0.063 bits/param; layer-27 residual has effective rank $\approx 12$. | Low effective feature rank places the effective feature/gradient operator close to the singular locus $V(\det)$ (Model 1) and, through the SwiGLU gated product, near $V(\operatorname{Det})$ (Model 3): extra weight bits are consumed by cancellation height ($\Omega(\log_2 M)$ to $2\log_2 M$), not stored label bits. |
| `adapter_bits` `results/deep-2`, `deep-3` (frozen) | Moving rank-4 LoRA from layer 27 to layer 24 lifts stored bits 106 $\to$ 2,048, gradient rank 16 $\to$ 509, and drops top Hessian sharpness 1,297 $\to$ 5–20 while keeping knee at 7–8 bits. | Moving away from the near-singular locus into a higher-rank, better-conditioned tube $\{|\det| \ge \delta\}$ increases stored information without a precision-bit blowup (matching the `(Z, B)` tube bound and Model 4 orthogonal control). |
| `CGC-01` Theorem CGC-03 (`THEORY.md`) | Protected-kernel public repair fails without full row rank of $J|_K$ and suffers $\frac{M_U}{2\gamma^2}\|e\|^2$ quadratic blowup as $\sigma_{\min}(J|_K) \to 0$. | Model 2 and `cgc_near_singular_repair_blowup` / `cgc_outside_tube_repair_l2_bound` identify the exact failure boundary as $V(\det(J|_K))$, proving both exact $\Omega(1/\det^2)$ remainder divergence and $\Omega(\log_2(1/|\det|))$ repair quantization-bit cost. |

---

## 5. Reproduction & Verification

Pure Python 3.12 standard library (zero pip packages required) + Lean 4.34.1:

```bash
# 1. Run exact-rational unit tests (6 suites including exhaustive QAT & Householder checks)
python3 -m unittest discover -s research/cgc02_conditioning_locus -p 'test_*.py' -v

# 2. Recompute exact-rational receipt and diff against committed receipt.json
python3 research/cgc02_conditioning_locus/audit.py > /tmp/cgc02-receipt.json
diff -u research/cgc02_conditioning_locus/receipt.json /tmp/cgc02-receipt.json

# 3. Verify Lean 4.34.1 formal core (47 theorems, standard axioms only)
python3 research/cgc02_conditioning_locus/formal_audit.py > /tmp/cgc02-formal-receipt.json
diff -u research/cgc02_conditioning_locus/formal_receipt.json /tmp/cgc02-formal-receipt.json

# 4. Verify SHA-256 bundle manifest and LF integrity
python3 research/cgc02_conditioning_locus/manifest.py
```
