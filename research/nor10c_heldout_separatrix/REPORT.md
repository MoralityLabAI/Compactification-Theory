# NOR-10C: Unseen-Input Basin Classification & 12D Separatrix Curvature Audit on the Frozen RRC-25 GRU

**Status:** Pure Lean 4.34.1 formal core verified (**112 total theorem declarations**, **31 axiom-audited public theorems** — 28 with zero axioms, 3 using only standard `{Classical.choice, Quot.sound, propext}` — zero Mathlib, zero `sorry`/`admit`), **7/7** Python 3.12 regression and adversarial tests passed, 80-digit `Decimal` local saddle curvature solved to residual $1.47 \times 10^{-80}$, and **432 real unseen held-out trajectories** (**361 unique hidden states**) audited on the frozen 1,000-parameter RRC-25 trained GRU (SHA-256 `54f225f2a61c52fee5a740576eaab3bcbc5280a595fc1ac1ac115ec8ac26c41b`) with zero retraining and zero weight mutation.

---

## 1. Objective & Experimental Question

NOR-10B localized the codimension-1 hyperbolic saddle $s^*$ on the separatrix $Z$ separating NOR-04's Basin 1 ($B_1 = B(c_1, 10^{-11})$) from NOR-08's Basin 2 ($B_2 = B(c_2, 10^{-6})$) on the frozen zero-input RRC-25 GRU ($\mu_u = 1.613247127$, 11 stable modes with $\rho_s = 0.966624$).

**NOR-10C** puts $s^*$'s exact local geometric invariants to direct experimental use on **all 432 real unseen held-out public-input trajectories** in the repository:
- **NOR-08C held-out partition:** 72 cases (61 unique hidden states; 45 Basin 1, 27 Basin 2).
- **NOR-12B seed-separated confirmation splits (4 replicates):** 288 cases (241 unique hidden states; 203 Basin 1, 85 Basin 2).
- **NOR-11/12 original test split:** 72 cases (61 unique hidden states; 48 Basin 1, 24 Basin 2).

Every single trajectory (432/432, **0 unresolved**) is verified by rollout capture into the actual certified balls $B_1$ or $B_2$. We derive **two zero-training, parameter-free geometric separatrix classifiers** strictly from the frozen GRU's Jacobian $DF(s^*)$ and Hessian $D^2 F(s^*)$ at $s^*$, audit their accuracy, CHS-01 `(Z_tau, B)` tube-abstention thresholds, and entry-time scaling across depths $t \in \{0, 6, 12, 24, 48, 96, 192\}$, and document both the **strong local advantage** and **honest far-field breakdown** of the 2nd-order Taylor curvature jet.

---

## 2. Exact 80-Digit Local Saddle Geometry (`saddle_geometry.py`)

Computed in pure Python 3.12 stdlib using 80-digit `Decimal` arithmetic (zero BLAS/LAPACK dependencies, byte-identical across Windows and Linux) plus independent 32-digit exact-rational interval residual verification (`trained_gru_cert.gates`):

1. **Canonical Eigenvectors & Non-Normality:**
   - Right unstable eigenvector $J r_u = \mu_u r_u$ (residual $1.154 \times 10^{-79}$) and left unstable eigenvector $v_u^\top J = \mu_u v_u^\top$ (residual $9.990 \times 10^{-80}$), normalized so $\|v_u\|_2 = 1$, $v_u^\top r_u = 1$, and $v_u^\top (c_2 - c_1) > 0$.
   - Under this normalization, $\phi_1(h) = v_u^\top (h - s^*)$ is the **exact signed Euclidean perpendicular distance** to the 11D stable tangent hyperplane $T_{s^*} W^s(s^*) = \ker(v_u^\top)$, with $\phi_1(c_1) = -1.049705$ and $\phi_1(c_2) = +1.077760$.
   - The saddle is strongly **non-normal**: $\|r_u\|_2 = 1.540966$, meaning the unstable eigenvector meets the normal $v_u$ at angle $\theta = \arccos(1 / \|r_u\|_2) = 49.538^\circ$.
2. **Exact 2nd-Order Invariant-Manifold Sylvester Equation:**
   - Writing $h - s^* = \xi r_u + y$ with $y = (I - r_u v_u^\top)(h - s^*) = B w \in T_{s^*} W^s(s^*)$ ($B \in \mathbb{R}^{12 \times 11}$ exact Householder orthonormal basis of $\ker(v_u^\top)$), the 2nd-order stable manifold graph $W^s(s^*) = \{\xi = \frac{1}{2} w^\top Q_s w + O(\|w\|^3)\}$ satisfies invariance $\xi' = \mu_u \xi + \frac{1}{2} w^\top H_s w + O(\|w\|^3) = \frac{1}{2} (J_s w)^\top Q_s (J_s w) + O(\|w\|^3)$, yielding the **exact discrete Sylvester/Lyapunov equation**:
     $$\mu_u Q_s - J_s^\top Q_s J_s = -H_s \qquad (\text{equivalently } J_s^\top Q_s J_s - \mu_u Q_s = H_s),$$
     where $J_s = B^\top J B$ and $H_s = B^\top \bigl(\sum_{i=1}^{12} (v_u)_i \nabla^2 F_i(s^*)\bigr) B$ (analytical 3-tensor Hessian cross-checked against 80-digit central finite differences: max error $6.299 \times 10^{-51}$).
   - Uniquely solvable because $\rho(J_s)^2 / \mu_u = 0.966624^2 / 1.613247 = 0.579180 < 1$. Quadratically convergent **Smith doubling** solves it in **10 iterations** to Sylvester residual $1.470 \times 10^{-80}$ and symmetry error $1.400 \times 10^{-80}$.
3. **11 Euclidean Principal Curvatures & Nonlinear 1-Step Invariance Verification:**
   - 55-digit cyclic Jacobi diagonalization of $Q_s$ (residual $5.333 \times 10^{-46}$) gives all 11 principal curvatures of $W^s(s^*)$ at $s^*$:
     $$\kappa \in \{-0.332362,\ -0.099513,\ -0.059355,\ -0.014975,\ -0.006080,\ +0.000124,\ +0.011919,\ +0.025906,\ +0.039162,\ +0.074471,\ +0.110465\},$$
     with $\|Q_s\|_2 = |\kappa_{\max}| = 0.332362$, **local curvature radius** $R_{\text{curv}} = 1 / |\kappa_{\max}| = 3.008768$, and $\|Q_s\|_F = 0.379798$.
   - Direct evaluation on the **actual nonlinear frozen GRU map $F$** confirms exact $O(\|y\|^2) \to O(\|y\|^3)$ drift cancellation:

| Tangent Radius $\|y\|$ | 1-Step Flat Drift $|\phi_1(F(s^*+y))|$ | 1-Step Curved Drift $|\phi_2(F(s^*+y+\frac{1}{2}y^\top Q y\, r_u))|$ | Drift Reduction Factor |
| :---: | :---: | :---: | ---: |
| $10^{-3}$ | $2.648 \times 10^{-8}$ | $1.210 \times 10^{-12}$ | **21,895×** |
| $10^{-4}$ | $2.648 \times 10^{-10}$ | $1.209 \times 10^{-15}$ | **219,034×** |
| $10^{-5}$ | $2.648 \times 10^{-12}$ | $1.209 \times 10^{-18}$ | **2,190,419×** |

This yields two purely geometric, zero-training classifiers:
- **1st-order saddle tangent hyperplane:** $\phi_1(h) = v_u^\top (h - s^*) \gtrless 0$
- **2nd-order curved stable-manifold jet:** $\phi_2(h) = v_u^\top (h - s^*) - \frac{1}{2} w^\top Q_s w \gtrless 0$

---

## 3. Real Held-Out Evaluation Across 432 Unseen RRC-25 Trajectories (`heldout_audit.py`)

### 3.1 Pooled Summary Across All Three Held-Out Cohorts (432 Cases, 361 Unique Hidden States)

- **At $t = 0$ (zero rollout steps, zero training):** Naive nearest-attractor achieves **74.1%** (320/432), **$\phi_1$ achieves 88.9%** (384/432, **+14.8 pp**), and **$\phi_2$ achieves 87.5%** (378/432). For context only, the trained 13-parameter NOR-11 logistic probe (fitted on training rollouts, *not* zero-training) achieves 97.2% (NOR-08C), 95.1% (NOR-12B), and 95.8% (NOR-11/12 test) at $t = 0$.
- **Exact first depth $t^*$ where zero-training $\phi_1$ reaches 100.0% accuracy:** **$t^* = 8$** (`NOR-11/12 test`), **$t^* = 20$** (`NOR-12B fresh 288`), and **$t^* = 21$** (`NOR-08C held-out 72`).
- **By $t = 24$ (and all $t \ge 24$):** Zero-training **$\phi_1$ reaches 100.0% (432/432, $\tau_1^* = 0$, 100% coverage, 0 false-basin errors)** on every cohort, whereas both nearest-attractor (**95.6%** at $t=24$) and $\phi_2$ (**96.1%** at $t=24$) still misclassify long-latency Basin-1 trajectories even at $t = 192$!

### 3.2 NOR-08C Held-Out Partition (72 Cases / 61 Unique Hidden States; 45 B1, 27 B2)

| Depth $t$ | Near-Attr (`all` / `uniq`) | $\phi_1$ (`all` / `uniq`) | $\phi_2$ (`all` / `uniq`) | $\phi_1$ 0%-Err Tube $\tau_1^*$ / Cov | $\phi_2$ 0%-Err Tube $\tau_2^*$ / Cov | $\phi_1$ Scaling Slope / $r$ | $\phi_2$ Scaling Slope / $r$ | Med $\|y\|$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `75.0%` / `70.5%` | **`91.7%`** / `90.2%` | **`91.7%`** / `90.2%` | `0.5662` / `84.7%` | `1.2439` / `30.6%` | `48.99` / `+0.715` | `17.86` / `+0.152` | `1.653` |
| `6` | `90.3%` / `88.5%` | **`98.6%`** / `98.4%` | `94.4%` / `93.4%` | `0.1315` / `97.2%` | `0.9582` / `84.7%` | `61.35` / `+0.711` | `0.18` / `+0.001` | `1.656` |
| `12` | `91.7%` / `90.2%` | **`98.6%`** / `98.4%` | `95.8%` / `95.1%` | `0.2281` / `97.2%` | `0.9229` / `94.4%` | `87.80` / `+0.743` | `0.51` / `+0.002` | `1.041` |
| `24` | `97.2%` / `96.7%` | **`100.0%`** / `100.0%` | `97.2%` / `96.7%` | **`0.0000` / `100.0%`** | `0.9665` / `88.9%` | `82.09` / `+0.891` | `60.93` / `+0.166` | `0.898` |
| `48` | `97.2%` / `96.7%` | **`100.0%`** / `100.0%` | `97.2%` / `96.7%` | **`0.0000` / `100.0%`** | `0.9354` / `95.8%` | `87.20` / `+0.963` | `152.31` / `+0.350` | `0.850` |
| `96` | `97.2%` / `96.7%` | **`100.0%`** / `100.0%` | `97.2%` / `96.7%` | **`0.0000` / `100.0%`** | `0.9289` / `97.2%` | `83.08` / `+0.998` | `536.78` / `+0.922` | `0.840` |
| `192` | `97.2%` / `96.7%` | **`100.0%`** / `100.0%` | `97.2%` / `96.7%` | **`0.0000` / `100.0%`** | `0.8923` / `97.2%` | — ($n_{\text{act}}=2$) | — ($n_{\text{act}}=2$) | `0.833` |

### 3.3 NOR-12B Seed-Separated Fresh Confirmation Cohort (288 Cases / 241 Unique; 203 B1, 85 B2)

| Depth $t$ | Near-Attr (`all` / `uniq`) | $\phi_1$ (`all` / `uniq`) | $\phi_2$ (`all` / `uniq`) | $\phi_1$ 0%-Err Tube $\tau_1^*$ / Cov | $\phi_2$ 0%-Err Tube $\tau_2^*$ / Cov | $\phi_1$ Scaling Slope / $r$ | $\phi_2$ Scaling Slope / $r$ | Med $\|y\|$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `75.0%` / `70.1%` | **`88.5%`** / `86.3%` | `86.1%` / `83.4%` | `0.7708` / `69.8%` | `1.6106` / `8.3%` | `30.29` / `+0.564` | `13.52` / `+0.167` | `1.888` |
| `6` | `85.8%` / `83.0%` | **`98.3%`** / `97.9%` | `90.6%` / `88.8%` | `0.2303` / `93.1%` | `1.1332` / `35.1%` | `25.79` / `+0.518` | `2.22` / `+0.018` | `1.350` |
| `12` | `89.9%` / `88.0%` | **`99.3%`** / `99.2%` | `93.1%` / `91.7%` | `0.1221` / `97.6%` | `1.0035` / `79.5%` | `44.15` / `+0.627` | `11.36` / `+0.072` | `0.897` |
| `24` | `95.1%` / `94.2%` | **`100.0%`** / `100.0%` | `95.8%` / `95.0%` | **`0.0000` / `100.0%`** | `0.9597` / `87.9%` | `69.42` / `+0.769` | `6.30` / `+0.043` | `0.819` |
| `48` | `97.2%` / `96.7%` | **`100.0%`** / `100.0%` | `97.2%` / `96.7%` | **`0.0000` / `100.0%`** | `0.9838` / `90.3%` | `73.87` / `+0.903` | `74.62` / `+0.205` | `0.821` |
| `96` | `97.6%` / `97.1%` | **`100.0%`** / `100.0%` | `97.9%` / `97.5%` | **`0.0000` / `100.0%`** | `0.9659` / `97.6%` | `82.31` / `+0.988` | `65.36` / `+0.270` | `0.825` |
| `192` | `98.3%` / `97.9%` | **`100.0%`** / `100.0%` | `98.3%` / `97.9%` | **`0.0000` / `100.0%`** | `0.9139` / `98.3%` | `244.43` / `+0.997` | `-1742.10` / `-1.000` | `0.830` |

### 3.4 NOR-11/12 Original Held-Out Test Split (72 Cases / 61 Unique; 48 B1, 24 B2)

At $t = 0$, **$\phi_2$ edges out $\phi_1$** (`88.9%` vs `87.5%`, vs `69.4%` nearest-attractor; unique: `86.9%` vs `85.2%` vs `63.9%`), before $\phi_1$ jumps to `98.6%` at $t = 6$ ($\tau_1^* = 0.0414$, `97.2%` coverage) and reaches **`100.0%` at $t^* = 8$** (staying `100.0%` at $t = 12, 24, 48, 96, 192$), while nearest-attractor and $\phi_2$ remain at `98.6%` (71/72) through $t = 192$.

---

## 4. Local vs Far-Field 12D Curvature & Honest Negative Findings

Our audit resolves the sharp geometric trade-off between the flat 1st-order hyperplane $\phi_1$ and the curved 2nd-order Taylor jet $\phi_2$:

### 4.1 Where $\phi_2$ Wins Dramatically (Near $s^*$, $\|y\| \lesssim R_{\text{curv}} = 3.01$)

1. **Local curved normal slices $s^* + r v_{\text{curv}} + \xi r_u$ along the max-curvature tangent eigenvector ($\kappa_1 = -0.332362$, 32-bit exact dyadic bisection):**

| Tangent Radius $r$ | True Crossing $\xi^*$ | Flat $\phi_1$ Error $|\xi^*|$ | Curved $\phi_2$ Error $|\xi^* - \frac{1}{2}\kappa_1 r^2|$ | $\phi_2$ Error Reduction |
| :---: | :---: | :---: | :---: | ---: |
| `0.05` | `-0.00041427` | `4.143e-04` | `1.178e-06` | **351.7×** |
| `0.10` | `-0.00165364` | `1.654e-03` | `8.170e-06` | **202.4×** |
| `0.20` | `-0.00660163` | `6.602e-03` | `4.561e-05` | **144.7×** |
| `0.40` | `-0.02651752` | `2.652e-02` | `7.144e-05` | **371.2×** |
| `0.80` | `-0.10900472` | `1.090e-01` | `2.649e-03` | **41.2×** |
| `1.20` | `-0.24993363` | `2.499e-01` | `1.063e-02` | **23.5×** |

2. **All four NOR-10B 40-bit chord crossings:** $\phi_2$ reduces separatrix localization error on **every chord**: `signed_to_c2` (**17.74×**, $|\phi_1|=0.0876 \to |\phi_2|=0.0049$), `c1_to_c2` (**12.69×**, $0.0660 \to 0.0052$), `signed_to_squared` (**3.12×**, $0.5838 \to 0.1872$), and `c1_to_squared` (**2.96×**, $0.5330 \to 0.1800$). On the canonical NOR-08B Basin-2 natural source `h_squared`, flat $\phi_1(h_{\text{squared}}) = -0.1725$ misclassifies it into Basin 1, while $\phi_2(h_{\text{squared}}) = +1.8846$ classifies it **correctly** into Basin 2!
3. **Near-$s^*$ saddle eigenvalue scaling recovery:** Along the exact unstable axis ($r = 0$, $\delta = 2^{-8} \dots 2^{-22}$), both $-\log_2 |\phi_1|$ and $-\log_2 |\phi_2|$ achieve **8/8** sign accuracy, Pearson $r = 1.0000$, and discrete slope **1.5000 steps/bit** (matching $\ln 2 / \ln \mu_u = 1.449344$ steps/bit). On the curved local slice $r = 0.20$, **$\phi_1$ gets 0/8 signs right** (every sample lies on the wrong side of the flat tangent plane), while **$\phi_2$ gets 8/8 signs right** ($r = 0.9152$).

### 4.2 Honest Negative Findings Far From $s^*$: Paraboloid Fold-Back & Discovered Saddle-Node Ghost Bottleneck

Why does $\phi_2$ lose to $\phi_1$ on `NOR-12B` at $t = 0$ (`86.1%` vs `88.5%`), fail to reach `100%` even at $t = 192$ (`97.2%` on NOR-08C, `98.3%` on NOR-12B), and why do real held-out entry-time slopes (`30–88` steps/bit) vastly exceed $\ln 2 / \ln \mu_u = 1.4493$ steps/bit?

Direct orbit inspection of every persistent $t = 192$ error (`NOR-08C` `rational` idx 45/47; `NOR-12B` `rational`/`product` idx 32/40/107/109/181; `NOR-11/12` `product` idx 33) uncovers a **far-field saddle-node ghost bottleneck** in the frozen 12D GRU:
- **Location & slow-point dynamics:** Along the slowest Basin-1 trajectory (`NOR-12B` idx 40, $T_{\text{macro}} = 494$, $T_{\text{ball}} = 1830$), the 1-step velocity drops to $\|F(h) - h\|_2 = 4.653 \times 10^{-4}$ at $t = 275$, with dominant Jacobian eigenvalue $\lambda_{\max} = 0.9969 \approx 1$ (and no nearby real fixed point under Newton).
- **Why `NearC` fails through $t = 192$:** The ghost bottleneck sits **much closer to $c_2$ ($d(c_2) = 1.8768$) than to $c_1$ ($d(c_1) = 4.9603$)**, trapping Basin-1 orbits near $c_2$ for ~400 steps before they snap into $B_1$.
- **Why $\phi_2$ fails through $t = 192$ (quadratic Taylor fold-back):** The bottleneck lies at tangent distance $\|y\| = 4.6463 > R_{\text{curv}} = 3.0088$. Because $\kappa_1 = -0.3324 < 0$, the local quadratic term $-\frac{1}{2} w^\top Q_s w = +0.9942$ overwhelms the true negative linear coordinate $\phi_1 = -0.1105$, flipping $\phi_2 = +0.8837 > 0$ into the wrong half-space (mechanized as Lean theorem `quadratic_jet_far_field_sign_flip`).
- **Why flat $\phi_1$ achieves 100.0% at $t \ge 24$:** Even deep inside the far-field ghost channel, the flat left-eigenvector hyperplane keeps $\phi_1 \in [-0.16, -0.027] < 0$, placing all 432 held-out trajectories on the exact true basin side from $t = 24$ onward.
- **Why real-cohort entry-time slopes exceed $1.4493$ steps/bit:** Unperturbed held-out trajectories never pass close to $s^*$ ($\min \|h_t - s^*\|_2 \ge 1.063$ on NOR-08C; $\ge 0.377$ on NOR-12B). Their strongest positive entry-time correlation with $-\log_2 |\phi_1(h_t)|$ ($r = 0.715 \to 0.998$ on NOR-08C; $r = 0.564 \to 0.997$ on NOR-12B) reflects transit time through the **$\lambda_{\max} \approx 0.9969$ ghost bottleneck** (tens of steps per bit), whereas the local $\ln 2 / \ln \mu_u = 1.4493$ steps/bit law governs orbits actually passing near $s^*$.

---

## 5. Lean 4.34.1 Formal Core (`SaddleManifold.lean`)

Verified via `formal_audit.py` under exact **Lean 4.34.1** with **zero imports (zero Mathlib)**, **zero `sorry`/`admit`**, **112 total theorem declarations**, and **31 `#print axioms`-audited public theorems** (**28 using zero axioms**, **3 using only standard `{Classical.choice, Quot.sound, propext}`**), recorded in `formal_receipt.json` and `formal_axioms.txt`:

| Family | Key Audited Theorems | Formal Guarantee |
| :--- | :--- | :--- |
| **1. Left Eigenvector Amplification & Sign Invariance** | `linear_left_eigenvector_iter`, `linear_tangent_plane_invariant`, `linear_sign_invariant_pos`, `linear_sign_invariant_neg`, `linear_strict_expansion_step_pos`, `linear_bernoulli_separation_pos`, `linear_entry_step_lower_bound`, `linear_opposite_signs_disjoint_orbits` | $\phi_1(L^n(h)) = \mu^n \phi_1(h)$ preserves $T_{s^*} W^s$ and strict signs, separates orbits at least at Bernoulli rate $(1 + n\delta)\phi_1(h)$, and enforces the logarithmic escape lower bound $\mu^T \varepsilon \ge R$. |
| **2. Scalar & $d$-D Matrix Sylvester Quadratic Invariance** | `scalar_sylvester_cancels_quadratic_drift`, `scalar_quadratic_manifold_invariant`, `scalar_sylvester_unique`, `scalar_sylvester_exists_unique_field`, `matrix_sylvester_cancels_quadratic_drift`, `matrix_quadratic_iter_amplifies`, `matrix_quadratic_manifold_invariant`, `rrc25_11d_quadratic_manifold_invariant`, `quadratic_jet_far_field_sign_flip`, `exactRat_rrc25_sylvester_gap_witness` | Entrywise Sylvester equation $\mu Q - J_s^\top Q J_s = -H$ cancels all 2nd-order drift for arbitrary tangent dimension $d$ (specialized to $d = 11$ for RRC-25 and constructively witnessed on `ExactRat` at RRC-25's gap $1613/1000 > (967/1000)^2$); proves constructive far-field sign flip whenever $q < 0$ and $y^2 > (-\xi)/(-q)$. |
| **3. Nonlinear Remainder & CHS-01 Tube-Abstention Soundness** | `tube_one_step_preservation_pos`, `tube_one_step_preservation_neg`, `tube_all_step_preservation_pos`, `tube_all_step_preservation_neg`, `tube_exponential_margin_growth_pos`, `tube_abstain_classifier_zero_false_basin`, `tube_exclusion_monotone`, `tube_nonabstain_expands`, `tube_minimal_sound_threshold_field`, `tighter_remainder_shrinks_tube_threshold` | Under remainder bound $|\phi(F(h)) - \mu \phi(h)| \le \eta$ with $(\mu - 1)\tau \ge \eta$, states outside $Z_\tau$ preserve sign for all $n$, grow exponentially in margin ($\ge \tau + \mu^n \delta$), achieve **0% false-basin error** against separated basins, expand coverage monotonically as $\tau$ shrinks, and strictly reduce minimal sound threshold $\tau^* = \eta/(\mu-1)$ when local remainder shrinks ($\eta_2 < \eta_1$). |

---

## 6. Adversarial Controls, Scope Boundaries & Reproduction

`verify_heldout_receipt` in `heldout_audit.py` strictly rejected **5/5** adversarial forgeries (`forged_checkpoint_hash`, `forged_zero_tube_threshold_with_errors`, `forged_inflated_coverage`, `forged_phi1_sign_flip`, `forged_sylvester_residual`).

- **Explicit Scope & Non-Claims:** Local saddle geometry ($s^*, J, D^2 F, r_u, v_u, Q_s, \kappa_i$) is verified in 80-digit `Decimal` plus 32-digit exact-rational interval residual; held-out trajectory evaluations and local bisections are deterministic FP64 diagnostics confirming capture into the NOR-04/08 certified balls; NOR-10C does **not** retrain weights, claim native RRC-25 theorem-ranking accuracy gains, or claim global interval certification of the entire 11D manifold $W^s(s^*)$.

```bash
python -m unittest research.nor10c_heldout_separatrix.test_nor10c -v
python research/nor10c_heldout_separatrix/heldout_audit.py --check
python research/nor10c_heldout_separatrix/formal_audit.py --check
python research/nor10c_heldout_separatrix/manifest.py --check
```
