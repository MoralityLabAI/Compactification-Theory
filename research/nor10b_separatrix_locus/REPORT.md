# NOR-10B: Multi-Basin Separatrix Exceptional-Locus `(Z, B)` Stitching

**Status:** Lean 4.34.1 formal core verified (**63 theorem declarations**, **27 axiom-audited public theorems**, zero Mathlib, zero `sorry`/`admit`, standard axioms only), **8/8** Python 3.12 regression and adversarial tests passed, and exact-rational + FP64 diagnostic receipts generated on the frozen 1,000-parameter RRC-25 trained GRU (SHA-256 `54f225f2a61c52fee5a740576eaab3bcbc5280a595fc1ac1ac115ec8ac26c41b`).

---

## 1. Objective & Theoretical Context

NOR-04 through NOR-10 established two disjoint, source-locked period-one attracting fixed-point balls for the zero-input real-analytic continuation of the frozen RRC-25 trained GRU:

- **Attractor 1 ($B_1$, NOR-04/05):** Euclidean ball $B(c_1, R_1)$ with $R_1 = 10^{-11}$, 12-step uniform derivative contraction $K_{1,12} = 0.928242792263$ ($K_{1,24} = K_{1,12}^2 \approx 0.861635$), and exact-rational natural-source capture of the public `signed` trajectory at step $T = 1308$ (NOR-06B).
- **Attractor 2 ($B_2$, NOR-07/08):** Euclidean ball $B(c_2, R_2)$ with $R_2 = 10^{-6}$, 24-step uniform derivative contraction $K_{2,24} \approx 0.8303095$, exact-rational inter-ball Euclidean separation $> 5.020911335789842$, and exact-rational natural-source capture of the public `squared` trajectory at step $T = 660$ (NOR-08B).

**NOR-10B** applies CHS-01's directed finite-join `(U_i, B_i)` certificate algebra and exceptional-locus $Z$ framework to this two-basin dynamical system, formally proving why **no finite uniform entry-time bound $B$ exists without excluding a separatrix tube around $Z$**, mechanizing finite-join `(U_1 \cup U_2, \max(B_1, B_2))` stitching and all-depth 1-bit error bounds in Lean 4.34.1, and localizing and auditing the separatrix hypersurface $Z$ directly on the frozen RRC-25 GRU.

---

## 2. Lean 4.34.1 Formal Core (`SeparatrixLocus.lean`)

Verified via `formal_audit.py` under exact **Lean 4.34.1** with **zero imports (zero Mathlib)**, **zero `sorry`/`admit`**, **63 total theorem declarations**, and **27 `#print axioms`-audited public theorems** using only `{Classical.choice, Quot.sound, propext}` (recorded in `formal_receipt.json` and `formal_axioms.txt`):

| Family | Key Audited Theorems | Formal Guarantee |
| :--- | :--- | :--- |
| **1. Multi-Basin Finite-Join Algebra** | `basin_join_sound`, `basin_join_comm_bound`, `basin_join_assoc_bound`, `basin_join_idem_bound`, `finite_join_sound`, `finite_join_complement_sound`, `exceptional_locus_antitone`, `enters_and_persists`, `block_invariant_persists` | Binary join $(U_1, T_1) \sqcup (U_2, T_2) = (U_1 \cup U_2, \max(T_1, T_2))$ and inductive finite-list join certify uniform bounded entry on $X \setminus Z$ (`Z := ¬ ⋃ U_i`); adding certified patches monotonically shrinks $Z$; invariant targets persist at all later steps (and $p$-step blocks). |
| **2. Disjoint Basins & Separatrix Straddle** | `disjoint_invariant_balls_disjoint_basins`, `disjoint_block_invariant_balls_disjoint_basins`, `discrete_intermediate_transition`, `two_basin_separatrix_straddle`, `two_basin_resolved_straddle`, `bisection_bracket_invariant` | Disjoint positively-invariant (or block-invariant) balls have disjoint basins; every discrete path joining $\operatorname{Basin}_1$ to $\operatorname{Basin}_2$ contains an adjacent boundary pair $(x_k, x_{k+1})$ straddling the separatrix, and dyadic bisection preserves straddling invariants. |
| **3. Exact-Rational Entry-Time Divergence** | `saddle_balls_disjoint`, `saddle_B1_invariant`, `saddle_B2_invariant`, `separatrix_entry_time_diverges`, `no_global_uniform_bound_without_tube`, `tube_exclusion_certifies_uniform_bound` | On the canonical exact-rational expanding-saddle map $f(x) = \operatorname{clip}_{[-1,1]}(2x)$, for every $B, m \in \mathbb{N}$ there exists $x \in (0, 2^{-m}] \cap \operatorname{Basin}_2$ whose entry exceeds $B$ (**no uniform finite $B$ exists on $X \setminus \{0\}$**). Conversely, excluding any open dyadic tube $(-2^{-m}, 2^{-m})$ restores a certified finite-join bound $B = m$. |
| **4. All-Depth 1-Bit Compactification** | `contracting_ball_invariant`, `contracting_ball_iter_bound`, `all_depth_patch_error_bound`, `one_bit_multi_basin_compactification`, `zero_bit_merging_obstruction` | Outside $Z$, a 1-bit basin label $b \in \{\text{false}, \text{true}\}$ achieves error $\le (\max(K_1, K_2))^d \max(r_1, r_2)$ at all depths $t \ge \max(T_1, T_2) + d$; merging attractors separated by $> \gamma$ to 0 bits cannot keep summed error $\le \gamma$. |

---

## 3. Real Frozen RRC-25 GRU Separatrix Characterization

### 3.1 Codimension-1 Hyperbolic Saddle $s^*$ on the Separatrix Locus $Z$

Using 80-digit `Decimal` Newton refinement from a deterministic seed near the $c_1 \to c_2$ crossing and independent 32-digit outward-rounded rational interval evaluation (`trained_gru_cert.gates`), the frozen RRC-25 GRU possesses a hyperbolic saddle fixed point $s^* \in [-1, 1]^{12}$ separating Basin 1 and Basin 2:

| Quantity | Value | Evidence Tier |
| :--- | :--- | :--- |
| Exact-rational 1-step residual $\|F(s^*) - s^*\|_2$ | $\le 29 / 10^{32} = 2.9 \times 10^{-31}$ | `exact_rational_interval` |
| Unstable Jacobian eigenvalue $\mu_u$ | `1.613247127` | `fp64_diagnostic` |
| Theoretical asymptotic blowup slope $\ln 2 / \ln \mu_u$ | `1.449344` steps/bit | `fp64_diagnostic` |
| Deflated spectral radius of remaining 11 modes $\rho_{\text{stable}}$ | `0.966624` ($< 1$) | `fp64_diagnostic` |
| Euclidean distance to attractors ($\|s^* - c_1\|_2$, $\|s^* - c_2\|_2$) | `1.54794935`, `4.38916333` | `fp64_diagnostic` |

Because $\mu_u > 1$ and $\rho_{\text{stable}} < 1$, $s^*$ is a **codimension-1 (Morse index 1) hyperbolic saddle** whose 11D stable manifold $W^s(s^*) \subset Z$ forms the local separatrix hypersurface sliced by all four tested chords.

### 3.2 Exact-Rational Multi-Basin Outer Patches & Finite-Join Stitching (`exact_rational_interval`)

Using exact outward-rounded 32-digit interval arithmetic (`trained_gru_cert.jacobian_interval` + `gates`), NOR-10B certifies **four 12D Euclidean balls strictly outside $B_1$ and $B_2$** along the $c_1 \to c_2$ chord (two per side), plus two continuous $T = 0$ core chord segments, and stitches them with the frozen NOR-06B/08B natural-source captures:

| Patch ID | Basin | Chord | Starts Outside Target? | Ball Radius $\rho$ | Certified Steps $T$ | Uniform $L_T$ Upper | Exact Clearance |
| :--- | :---: | :--- | :---: | ---: | ---: | ---: | ---: |
| `B1_chord_core` | 1 | `c1_to_c2` | No | $10^{-11}$ | `0` | — | `4.549e-18` |
| `L1_outer_ball` | 1 | `c1_to_c2` | **Yes** ($d_0 = 2.51\times 10^{-11}$) | $10^{-12}$ | **`2`** | `1.301734` | **`3.285e-12`** |
| `L2_outer_ball` | 1 | `c1_to_c2` | **Yes** ($d_0 = 5.02\times 10^{-11}$) | $10^{-12}$ | **`3`** | `1.164979` | **`2.342e-12`** |
| `B2_chord_core` | 2 | `c1_to_c2` | No | $10^{-6}$ | `0` | — | `2.287e-18` |
| `R1_outer_ball` | 2 | `c1_to_c2` | **Yes** ($d_0 = 1.51\times 10^{-6}$) | $2\times 10^{-8}$ | **`2`** | `1.978832` | **`8.273e-08`** |
| `R2_outer_ball` | 2 | `c1_to_c2` | **Yes** ($d_0 = 2.51\times 10^{-6}$) | $5\times 10^{-9}$ | **`7`** | `1.466213` | **`5.785e-09`** |
| `NOR06B_signed_source` | 1 | `signed_to_squared` | **Yes** | frozen NOR-06B | **`1308`** | frozen trace | **`4.249e-13`** |
| `NOR08B_squared_source` | 2 | `signed_to_squared` | **Yes** | frozen NOR-08B | **`660`** | frozen trace | **`1.920e-07`** |

- **Chord-only exact-rational finite join (`nor10b_exact_chord_patches_join`, 6 patches):** $B_1 = 3$, $B_2 = 7$, uniform join bound $B_{\text{join}} = \max(3, 7) = 7$.
- **Full exact-rational finite join (`nor10b_exact_multi_basin_join`, 8 patches):** $B_1 = 1308$, $B_2 = 660$, uniform join bound $B_{\text{join}} = \max(1308, 660) = 1308$.
- **All-depth 1-bit multi-basin error schedule ($K_{\max,24} = K_{1,12}^2 \approx 0.861635$, $r_{\max} = 10^{-6}$):** For every $x$ in the certified exact-rational union and every post-capture block depth $d$, the 1-bit basin label bounds distance to its attractor by $\le 7.256 \times 10^{-11}$ at $d = 64$ ($t \ge 2844$, separation/error ratio $> 6.92 \times 10^{10}$) and $\le 5.265 \times 10^{-15}$ at $d = 128$ ($t \ge 4380$, separation/error ratio $> 9.54 \times 10^{14}$), versus a zero-bit cross-basin collision floor $> 5.020911335789842$.

### 3.3 Four-Chord FP64 Bisection, Separatrix Tube $Z_{\text{tube}}$, & Logarithmic Entry-Time Blowup (`fp64_diagnostic`)

All four chords were bisected with exact dyadic arithmetic to **40 bits** (bracket width $2^{-40} \approx 9.095 \times 10^{-13} \ll 2^{-20}$), confirming every straddling endpoint enters the actual certified balls $B_1$ or $B_2$ after approaching the same saddle $s^*$:

| Chord | 40-Bit Crossing Bracket $[\lambda_L, \lambda_R]$ | Width | Min $\operatorname{dist}(\text{orbit}, s^*)$ (L / R) | Empirical Right Blowup ($2^{-16}\to 2^{-36}$) | Outer Stitch Bound outside $Z_{\text{tube}}$ ($2^{-20}$ width) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `c1_to_c2` | `[0.462396649658, 0.462396649659]` | $2^{-40}$ | `0.007135` / `0.004960` | `1.45` steps/bit | $\max(1386, 596) = 1386$ |
| `signed_to_squared` | `[0.593214601865, 0.593214601866]` | $2^{-40}$ | `0.073472` / `0.051827` | `1.35` steps/bit | $\max(1423, 651) = 1423$ |
| `c1_to_squared` | `[0.589048921674, 0.589048921675]` | $2^{-40}$ | `0.072148` / `0.049825` | `1.35` steps/bit | $\max(1422, 651) = 1422$ |
| `signed_to_c2` | `[0.484676280482, 0.484676280483]` | $2^{-40}$ | `0.019425` / `0.015029` | `1.40` steps/bit | $\max(1395, 595) = 1395$ |

Selected `c1_to_c2` entry-time blowup profile as $|\lambda - \lambda^*| = 2^{-k} \to 0$ (both macro-neighborhood $r = 0.1$ and certified-ball $R_1 = 10^{-11}, R_2 = 10^{-6}$):

| Distance $2^{-k}$ | Left $T_{\text{macro}}$ | Left $T_{\text{ball}}$ ($B_1$) | Right $T_{\text{macro}}$ | Right $T_{\text{ball}}$ ($B_2$) | Join $\max(T_1, T_2)$ |
| :---: | ---: | ---: | ---: | ---: | ---: |
| $2^{-2}$ | 5 | 1306 | 59 | 593 | 1306 |
| $2^{-4}$ | 16 | 1354 | 50 | 542 | 1354 |
| $2^{-8}$ | 34 | 1370 | 65 | 558 | 1370 |
| $2^{-12}$ | 39 | 1375 | 70 | 563 | 1375 |
| $2^{-16}$ | 44 | 1380 | 76 | 569 | 1380 |
| $2^{-20}$ | 49 | 1385 | 82 | 575 | 1385 |
| $2^{-24}$ | 54 | 1390 | 88 | 581 | 1390 |
| $2^{-28}$ | 59 | 1395 | 93 | 586 | 1395 |
| $2^{-32}$ | 64 | 1400 | 99 | 592 | 1400 |
| $2^{-36}$ | 69 | 1406 | 105 | 598 | 1406 |

The empirical `c1_to_c2` blowup slope of `1.45` steps/bit on the right (`1.30` steps/bit on the left) agrees tightly with the analytical hyperbolic saddle rate $\ln 2 / \ln \mu_u = 1.449344$ steps/bit. Stitching all four diagnostic outer chord segments outside width-$2^{-20}$ excluded tubes $Z_{\text{tube}}$ yields uniform diagnostic bound `1423` (`max(1423, 651)`).

---

## 4. Adversarial Forgery Controls & Scope Boundaries

`verify_join_certificate` in `separatrix_audit.py` strictly rejected all **5/5** adversarial forgery controls:

1. `forged_understated_max_bound` → rejected (`forged_uniform_join_bound`).
2. `forged_overlapping_basin_labels` → rejected (`overlapping_opposite_basins`).
3. `forged_separatrix_interior_claim` → rejected (`patch_intersects_separatrix_tube`).
4. `forged_negative_clearance` → rejected (`invalid_exact_clearance`).
5. `forged_checkpoint_hash` → rejected (`checkpoint_sha256_mismatch`).

### Explicit Scope & Non-Claims

- **Exact-rational scope:** Outward-rounded 32-digit interval arithmetic certifies the two NOR-04/08 invariant balls, the two continuous $T = 0$ chord cores, four outer 12D balls strictly outside $B_1$ and $B_2$ (`L1, L2, R1, R2`), the frozen NOR-06B/08B natural-source captures (`signed`, `squared`), and the 1-step residual of saddle $s^*$.
- **FP64 diagnostic scope:** 40-bit chord bisections, width-$2^{-20}$ excluded tubes $Z_{\text{tube}}$, entry-time blowup profiles, saddle eigenvalues, and the four-chord outer diagnostic stitch are deterministic FP64 diagnostics, not global real-interval proofs over all uncountable points outside $Z_{\text{tube}}$.
- **Non-claims:** NOR-10B characterizes 1D chord slices and local 12D neighborhoods of the frozen zero-input RRC-25 GRU; it does **not** certify the full 11D global separatrix manifold in $[-1, 1]^{12}$, retrain weights, or claim native RRC-25 theorem-ranking accuracy gains.

---

## 5. Reproduction Commands

```bash
python -m unittest research.nor10b_separatrix_locus.test_nor10b -v
python research/nor10b_separatrix_locus/separatrix_audit.py --check
python research/nor10b_separatrix_locus/formal_audit.py --check
python research/nor10b_separatrix_locus/manifest.py --check
```
