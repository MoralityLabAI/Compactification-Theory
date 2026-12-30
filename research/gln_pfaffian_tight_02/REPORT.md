# COMPACT-PFAFFIAN-TIGHT-02: Tightening Pfaffian Attractor Bounds into Practical Model Capacity Predictors

**Goal 3 (`COMPACT-PFAFFIAN-TIGHT-02`, building on `Compactification-Theory#345` / `GLN-PFAFFIAN-SPECTRUM-01`).**
Pure `Init`-only Lean 4.35.0 formalization (`41` public theorems, `44` total, `0` `sorry`, `0` `admit`, `0` custom axioms) paired with a deterministic CPU-only empirical tightening & census suite (`0 MiB` GPU VRAM, `$0` compute, `0` sealed-reserve reads) on the real frozen RRC-25 GRU checkpoint (`d = 12`) and archived `dev`-split activation trajectories of frozen `Nanbeige4.3-3B` (`d = 3072`) and `Basil-1B` (`d = 2048`).

---

## 1. Critique Addressed & Core Answer

> **Critique of `#345`:** *"Pfaffian bounds. Useful theory, especially for recurrent attractors, but presently too loose to predict practical model capacity."*

In `#345`, eliminating the strictly positive GRU update gate $(1 - z_i) > 0$ tightened RRC-25's 1-step Khovanskii fixed-point bound from `865 bits` ($2.19 \times 10^{260}$) to **`419 bits`** ($8.55 \times 10^{125}$), while `NOR-07/08` certified **`2` attractors** (**`1 bit`**). Why was that `418`-bit gap still present, and how far can it be closed rigorously?

This work decomposes the gap into **three formally proved mechanisms** and tests each on real frozen weights and activations:

1. **Dark-Fiber Contraction Reduction (Lyapunov–Schmidt / Banach Reduction):** Most hidden coordinates of trained models are uniformly contractive ($K_\perp < 1$). Splitting $F(u, w) = (F_{\text{act}}(u, w), F_\perp(u, w))$ proves an **exact bijection** between global fixed points in $\mathbb{R}^d$ and fixed points of the reduced $d_{\text{eff}}$-dimensional map $u \mapsto F_{\text{act}}(u, w^*(u))$, collapsing the ambient dimension $d \to d_{\text{eff}} \ll d$. On real RRC-25 (`d = 12`), a single fixed orthogonal basis gives uniform global dark-fiber contraction $K_\perp(D\tilde{h}) \le 0.9892 < 1$ across all `2,000` sampled cube states at **`d_eff = 3`** (`d_perp = 9` dark coordinates) and `d_eff = 2` on the step-50 orbit hull (`K_perp <= 0.9754`), cutting the active-subspace Pfaffian surrogate budget from **`419` bits down to `39` bits (`d_eff = 3`) and `20` bits (`d_eff = 2`)**.
2. **Local Contractive-Cell Covering & Basin-Ball Packing (`ContractionCovering`):** Even after active-subspace reduction, universal Pfaffian bounds at $d_{\text{eff}} \ge 3$ remain loose (`39` bits = $5.50 \times 10^{11}$) because Khovanskii quantifies over arbitrary weights in $\mathbb{R}^{d_{\text{eff}}}$. Partitioning the $d_{\text{eff}}$-dimensional active domain into $M$ convex contractive cells (`convex_contraction_at_most_one_fixed_point`) or packing disjoint contractive basin balls (`BallPackingCap`) gives an **exact practical upper bound $\le M$** ($\lceil \log_2 M \rceil$ bits). On real RRC-25, combining 3D dark-fiber reduction with empirical $F^{96}$ contractive basin radius $r = 2.0$ tightens the Minkowski packing bound to **`19` (`5 bits`)**, and on the step-50 orbit hull (`100%` contractive under $F^{48}$, `99.85%` inside two $r = 2.0$ basin balls) collapses the cover all the way to **`M = 2` (`1 bit`)** — matching `NOR-07/08` and our `2,000`-start empirical census **exactly**.
3. **Exact Finite-Precision Quantization Freezing (`QuantizedFreezing`):** Uniform grid rounding $Q_T(x) = \mathrm{round}(T x)/T$ snaps **every** grid point with $|F_j(x) - x_j| < \frac{1}{2T}$ into a spurious quantized fixed point, forcing **100% global grid freezing** whenever $T < 1/(2 \max |F(x) - x|)$. This explains both `#345`'s empirical `sigmoid(6x - 3)` INT4 `64/64 = 100%` freeze (exact critical threshold $T_{\mathrm{crit}} = 7.2273$, bracketing `T = 7 < 7.2273 < 8`) and the explosion of `158–772` spurious quantized fixed points on real RRC-25 across `INT4..FP16` (`0 / 36,000` violations of our Lean freezing/escape theorems).

---

## 2. Pure Lean 4.35.0 Formalization Summary

- **File:** [`formal/TightPfaffianCapacity.lean`](formal/TightPfaffianCapacity.lean)
- **Compiler:** `Lean (version 4.35.0, x86_64-w64-windows-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)`
- **Dependencies & hygiene:** Pure `Init`-only (`set_option autoImplicit false`, zero Mathlib imports, compiles cleanly with `0` errors and `0` warnings).
- **Theorem count:** **41 public theorems** (+ `3` private helper theorems = **44 total**).
- **Axiom & placeholder audit:** `0` `sorry`, `0` `admit`, `0` custom `axiom` declarations. Exhaustive `#print axioms` across all `41` public theorems observes **only standard Lean axioms**: `Classical.choice`, `Quot.sound`, `propext`.

### Section-by-Section Inventory

| Section / Namespace | Key Theorems | Mathematical Content |
| --- | --- | --- |
| **Shared** | `fin_injective_le`, `ceilLog2_le_iff`, `ceilLog2_two_pow_mul`, `ceilLog2_add_le_of_two_pow_mul_le`, `khovanskiiBound_gruReduced_eq`, `khovanskiiBound_rnn_eq` | Exact pigeonhole, zero-slack `ceilLog2 (2^s * a) = s + ceilLog2 a` shift identity, and closed-form Khovanskii bounds. |
| **Section 1: `DarkFiberReduction`** | `contraction_at_most_one_fixed_point`, `ratio_contraction_is_strict`, `banach_discrete_fixed_point_exists_unique`, `dark_fiber_fixed_point_injection`, `dark_fiber_fixed_point_bijection`, `split_pfaffian_capacity_collapse`, `active_subspace_multiplicative_compression`, `active_subspace_bit_savings`, `active_subspace_rnn_bit_savings`, `active_subspace_small_dim_exact_bits`, `active_subspace_ladder_benchmarks` | Arbitrary-metric dark-fiber uniqueness + constructive discrete Banach fixed-point convergence; exact global-to-reduced fixed-point bijection; symbolic bit-savings proof valid up to `d = 3072` (`≥ 18,883,540` bits saved at `d_eff = 4`) without giant-int kernel blowup. |
| **Section 2: `ContractionCovering`** | `convex_contraction_at_most_one_fixed_point`, `convex_cell_ratio_contraction`, `contractive_cover_capacity_bound`, `BallPackingCap`, `ball_packing_capacity_bound`, `euclidean_ball_packing_bound`, `active_ball_packing_capacity_bound`, `dark_fiber_plus_contractive_cover_bound`, `contractive_cover_rrc25_practical_bits` | Uniqueness of fixed points in convex contractive cells, $M$-cell cover bound $m \le M$ ($\lceil \log_2 M \rceil$ bits), volume & radius-ratio ball packing (`m * r^d ≤ R^d`), and joint dark-fiber + active-domain contractive-cover composition. |
| **Section 3: `QuantizedFreezing`** | `roundHalfUp_satisfies_half_ulp`, `quantized_grid_freezing_threshold`, `quantized_grid_escape_criterion`, `global_grid_freezing_threshold`, `lipschitz_drift_freezing_band`, `nd_quantized_grid_freezing_threshold`, `int4_vs_int8_sigmoid_freezing_cliff` | Constructive nearest-integer quantizer proof, exact half-ULP freeze & converse escape criteria, global 100% freezing threshold $2 T M < D$, Lipschitz residual-slope freezing band around continuous equilibria, $\ell_\infty$ $d$-dimensional product-grid freezing, and exact arithmetic witness for `#345`'s INT4/INT8 cliff. |

---

## 3. Empirical Results on the Real Frozen RRC-25 GRU (`d = 12`)

All computations use the source-locked RRC-25 GRU checkpoint (`research/rrc_compactification/results/rrc25_recurrent.json`, SHA-256 `54f225f2a61c52fee5a740576eaab3bcbc5280a595fc1ac1ac115ec8ac26c41b`, `1,000` parameters, `d = 12`), deterministically seeded (`seed = 20261230`), with machine-readable results frozen in [`receipts/gln_pfaffian_tight_02_receipt.json`](receipts/gln_pfaffian_tight_02_receipt.json).

### 3.1 Four-Tier Capacity-Bound Tightening Ladder

| Tier | Method / Bound | Upper Bound (Equilibria / Attractors) | Bit Budget (`ceil log2`) | Bits Saved vs `#345` (`419b`) | Scope & Honesty Status |
| --- | --- | ---: | ---: | ---: | --- |
| **1** | `constantterm/gln` uniform `tw 3 S` (`S = 36`, $z$-reduced) | $2^{2^{2^{36}}}$ | $2^{2^{36}}$ ($\approx 10^{2.07\times 10^{10}}$) | — | Universal formal finiteness tower |
| **2a** | `#345` ambient 1-step full GRU `(12, 36, 5, 2)` | $2.192 \times 10^{260}$ | `865` | `-446` | Worst-case over all 12D GRU weights |
| **2b** | `#345` ambient 1-step $z$-reduced GRU `(12, 24, 5, 1)` | $8.555 \times 10^{125}$ | **`419`** | `0` (baseline) | `#345` baseline |
| **3a** | Active-subspace Pfaffian surrogate (`d_eff = 3`, global cube `max K_perp(Dh~) = 0.9892 < 1`) | `549,755,813,888` ($2^{39}$) | **`39`** | **`380`** (`90.7%`) | Exact for active Pfaffian surrogate (affine fiber closure); bijection exact for full nonlinear map |
| **3b** | Active-subspace Pfaffian surrogate (`d_eff = 2`, step-50 orbit `max K_perp(Dh~) = 0.9754 < 1`) | `937,024` | **`20`** | **`399`** (`95.2%`) | Orbit-hull active Pfaffian surrogate |
| **4a** | Disjoint basin-ball Minkowski packing in 12D ($F^{96}$ empirical $r = 2.0$ in $B_{12}(0, \sqrt{12})$) | `172,927` *(interior: `729`)* | **`18`** *(int: `10`)* | **`401`** (`95.7%`) | Empirical $F^{96}$ contractive radius $r = 2.0$ |
| **4b** | Active-3D dark-fiber + Minkowski basin-ball packing (`d_eff = 3`, exact vertex $R_{\text{act}} = 3.3827$, $r = 2.0$) | **`19`** *(using $\sqrt{12}$: `20`)* | **`5`** | **`414`** (`98.8%`) | Practical few-bit capacity predictor |
| **4c** | Step-50 orbit-hull contractive-cell cover ($F^{48}$ `100%` contractive; 2 basin balls cover `99.85%`) | **`2`** | **`1`** | **`418`** (`99.8%`) | Empirical post-transient orbit cover |
| **5** | **2,000-start empirical census & `NOR-07/08` interval-certified attractors** | **`2`** attractors *(4 total equilibria incl. 2 saddles)* | **`1`** | **`418`** (`99.8%`) | Exact match (`1000/1000` basin split; dist `< 1e-12` to `NOR-04`/`NOR-07`) |

### 3.2 Jacobian Spectrum, Global Dark-Fiber Splitting & Banach Reconstruction

- **2,000-start forward-orbit census (3,000 steps in `[-1, 1]^12`):** Converges to **exactly `2` attracting fixed points** with an exact **`1,000` vs `1,000`** basin split (`50.0% / 50.0%`), matching `NOR-04`'s $p_1$ (distance $6.38 \times 10^{-13}$, $\rho(DF) = 0.98284$, $\|DF^{12}\|_2 = 0.92805$) and `NOR-07`'s $p_2$ (distance $5.11 \times 10^{-13}$, $\rho(DF) = 0.97873$, $\|DF^{24}\|_2 = 0.67776$), separated by $\|p_1 - p_2\|_2 = 5.020912$.
- **Multi-start Newton census (`600` seeds):** Discovers **`4` total nondegenerate equilibria** in `[-1, 1]^12`: the `2` certified attractors ($0$ unstable eigenvalues), an index-1 separatrix saddle ($\lambda_1 = 1.6132$), and an index-2 spiral saddle ($|\lambda_{1,2}| = 1.3536$).
- **Pointwise singular-value spectrum across `2,000` uniform cube states:**
  - `max sv(DF)` = `[2.813, 2.191, 1.672, 1.140, 0.940, 0.902, 0.872, 0.838, 0.730, 0.586, 0.449, 0.362]`: at **every** sampled state, $\sigma_5(DF) \le 0.940 < 1$ (`mean d_eff = 2.438`, `max = 4`, so `d_perp ≥ 8`).
  - `max sv(Dh~)` = `[3.333, 2.478, 1.795, 1.015, 0.887, 0.687, 0.530, 0.432, 0.309, 0.211, 0.128, 0.085]`: $\sigma_5(D\tilde{h}) \le 0.887 < 1$ everywhere (`mean d_eff = 2.317`, `max = 4`).
- **Global fixed orthogonal dark-fiber splitting (`Q = [Q_act | Q_perp]`):**
  - On $D\tilde{h}$ (same fixed points as $F$ by `#345` $z$-gate elimination): a single fixed **3D active / 9D dark split** satisfies $\max K_\perp(D\tilde{h}) = \mathbf{0.98916 < 1}$ across all `2,000` cube states (`p99 = 0.9112`, `mean = 0.7152`), dropping to **`0.6152`** along step-50 orbits (where even **`d_eff = 2`** achieves `max K_perp(Dh~) = 0.9754 < 1` and `max K_perp(DF) = 0.9912 < 1`!).
- **Direct dark-fiber Banach fixed-point reconstruction (`d_eff = 3`, `d_perp = 9`):**
  - Iterating $w_{t+1} = Q_\perp^\top \tilde{h}(Q_{\text{act}} u + Q_\perp w_t)$ from $w_0 = 0$ reconstructs both true attractors to machine precision (`p1` error $1.50 \times 10^{-14}$, `p2` error $1.54 \times 10^{-14}$; max dark residual across `200` random active coordinates $5.74 \times 10^{-14}$).
  - **`95.43%`** of the full 12D inter-attractor separation (`4.7915 / 5.0209`) lies inside this 3D active subspace!

### 3.3 Quantization Freezing Curves & Exact Verification of Lean Thresholds

- **Theorem audit:** Across `36,000` uniform-quantizer state evaluations (`6` quantizers `INT4_T7..INT8_T128` $\times$ `3` datasets $\times$ `2,000` states), we observe **`0` freeze violations and `0` escape violations** of `nd_quantized_grid_freezing_threshold` and `quantized_grid_escape_criterion`.
- **`#345` `sigmoid(6x - 3)` INT4 vs INT8 cliff explained exactly:** The exact continuous max drift on $[0, 1]$ is $M_{\max} = 0.069182$, yielding Lean's global 100%-freezing threshold $T_{\mathrm{crit}} = 1 / (2 M_{\max}) = \mathbf{7.2273}$. Since $T = 7 < 7.2273 < 8$, **INT4 (`T = 7`) must freeze `64/64 = 100%`**, whereas `T = 8` drops immediately to `49/81 = 60.49%`, `INT6 (T = 31)` to `3.52%`, and `INT8 (T = 127)` to `16/16384 = 0.0977%`.
- **Real RRC-25 GRU quantization curves (`2,000` states per dataset):**

| Quantizer | Half-ULP | Cube 1-step state freeze | Orbit-50 1-step state freeze | Orbit-200 1-step state freeze | Spurious unique quantized FPs (from 2,000 cube starts) | Lean violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `INT4_T7` | `0.071429` | `0.00%` | `73.55%` | **`100.00%`** (`2000/2000`) | `648` | `0` |
| `INT4_T8` | `0.062500` | `0.00%` | `79.50%` | **`100.00%`** (`2000/2000`) | `666` | `0` |
| `INT6_T31` | `0.016129` | `0.00%` | `82.25%` | `94.55%` | `772` | `0` |
| `INT6_T32` | `0.015625` | `0.00%` | `79.50%` | `94.35%` | `749` | `0` |
| `INT8_T127` | `0.003937` | `0.00%` | `67.95%` | `84.30%` | `621` | `0` |
| `INT8_T128` | `0.003906` | `0.00%` | `70.50%` | `78.70%` | `605` | `0` |
| `BF16` | `0.003906` | `0.00%` | `18.10%` | `79.45%` | `374` | `0` |
| `FP16` | `0.000488` | `0.00%` | `1.45%` | `71.00%` | `158` | `0` |
| `FP64` (true) | `~1e-16` | `0.00%` | `0.00%` | `0.00%` | **`2`** (true attractors) | — |

**Key dynamical insight (explained by `lipschitz_drift_freezing_band`):** Because RRC-25's slow update gate gives $\rho(DF) \approx 0.983$ ($L_{\text{drift}} = 1 - \rho \approx 0.017$), the half-ULP freezing band radius $r_{\text{freeze}} \sim 1/(2 T L_{\text{drift}})$ traps **hundreds of distinct spurious quantized lattice equilibria** around the `2` true attractors even in `BF16` (`374`) and `FP16` (`158`), and freezes `100%` of step-200 orbits instantaneously at `INT4` (`max_drift = 0.0706 < 0.0714`).

---

## 4. Real Frozen LLM `dev`-Split Effective-Rank & Transition Reduction

Analyzing archived `dev`-split activation trajectories (strictly zero test/sealed-reserve reads; file SHA-256 recorded in receipt):

| Model (`dev` split tensor) | Shape `(N, T, d)` | Raw $r_{\text{eff}}$ (Entropy / PR) | Raw SVD `90/95/99%` dims | RMSNorm Sphere `95%` pooled $R^2$ / `#sv ≥ 1` | Per-step Sphere $R^2$ / `#sv ≥ 1` (min–max) | Ambient GRU `ceil log2 K_Kh` | Active GRU `ceil log2 K_Kh` (`d_eff`) | Bit Compression |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Nanbeige4.3-3B`** (`H_6`) | `(400, 6, 3072)` | **`3.71`** / `2.35` | `3 / 6 / 17` | `0.9901` / **`3`** | `0.974–0.997` / `6–14` | `18,956,741` bits | `39` (`d=3`) / `64` (`d=4`) / `126` (`d=6`) / `551` (`d=14`) | **`99.997% – 99.9998%`** |
| **`Basil-1B`** (`prefill_last`) | `(72, 6, 2048)` | **`2.99`** / `2.03` | `3 / 4 / 7` | `0.3858` / **`3`** | `0.998–1.000` / **`1–2`** | `8,441,128` bits | `20` (`d=2`) / `39` (`d=3`) / `64` (`d=4`) | **`99.9992% – 99.9998%`** |

### Honest Scope & Predictive Boundary

1. **Where active-subspace reduction wins decisively:** On both frozen LLMs, `95%` of trajectory variance occupies just **`4–6` dimensions** out of `2,048–3,072` (`< 0.25%` of ambient width), and per-step RMSNorm-sphere transitions on `Basil-1B` achieve $R^2 = 0.9981\text{–}0.9997$ with only **`1–2`** non-contractive singular directions ($\sigma_i \ge 1$). Applying `active_subspace_bit_savings` compresses ambient Pfaffian bit budgets by **`> 99.997%`** (`> 8.39M` bits on `Basil-1B`, `> 18.88M` bits on `Nanbeige4.3-3B`, formally certified by `active_subspace_ladder_benchmarks`).
2. **Where Pfaffian bounds remain loose (and must hand off to local contractive covering):** Even after `99.999%` bit compression, reduced Pfaffian budgets for `d_eff = 4..14` still sit at **`64–551` bits** ($10^{19}\text{–}10^{165}$ equilibria) — far too loose to directly predict practical few-mode model capacity! Furthermore, these 6-step LLM tensors are layer/stage captures of frozen pretrained transformers, not autonomous fixed-weight recurrent loops, and for coupled nonlinear maps the exact implicit dark-fiber section $w^*(u)$ does not automatically reduce global Pfaffian chain length without affine/polynomial closure. **Practical `O(1)`-bit capacity prediction requires the two-stage pipeline proved in `dark_fiber_plus_contractive_cover_bound`**: use dark-fiber contraction to drop ambient $d \to d_{\text{eff}}$, then apply **local contractive-cell covering / basin-ball packing** inside the low-dimensional active manifold.

---

## 5. Reproduction Commands

```powershell
# 1. Verify pure Init-only Lean 4.35.0 module (0 errors, 0 warnings, 0 sorry, standard axioms only)
$env:PATH = "$env:USERPROFILE\.elan\bin;$env:PATH"
elan run leanprover/lean4:v4.35.0 lean research/gln_pfaffian_tight_02/formal/TightPfaffianCapacity.lean

# 2. Run deterministic CPU test suite (0 MiB GPU VRAM, 100% PASS)
python -m pytest research/gln_pfaffian_tight_02/tests/test_gln_pfaffian_tight_02.py -v

# 3. Regenerate frozen receipt (optionally passing --nb43-npz and --basil-npz for local dev captures)
python research/gln_pfaffian_tight_02/src/tight_pfaffian_census.py
```
