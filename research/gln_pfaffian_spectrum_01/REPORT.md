# GLN-PFAFFIAN-SPECTRUM-01: Khovanskii Pfaffian Fewnomial / Pila–Wilkie Bounds & Strassen Asymptotic Spectrum for Compactification

**Track 5 (Machine Learning — Compactification & Certified Dynamics).**
Pure Lean 4.35.0 formalization (`Init`-only, zero `sorry`, zero custom axioms) paired with deterministic CPU-only verification (`0 MiB` GPU VRAM), bridging two formalizations in `constantterm/gln` — Khovanskii Pfaffian fewnomial / Pila–Wilkie bounds (`ZilberPink.Khovanskii`) and Strassen tensor asymptotic spectra / subadditive log-mass cones (`ForMathlib.AsymptoticSpectrum.Tensor`) — to `Compactification-Theory`'s certified recurrent attractors (`NOR-04..08`, RRC-25 GRU) and non-compensatory multidimensional compactification accounting (`CTA-01` / `CB23`).

---

## 1. Exact Mathematical Anchors

| Source repository & file | Formal objects anchored | Compactification-Theory counterpart |
| --- | --- | --- |
| `constantterm/gln`: `ZilberPink/Khovanskii/Statement.lean` | `tw`, `W`, `Chain`, `HasFormatAtMost`, `HasInvertibleJacobian`, `KhovanskiiPfaffianBound`, `PilaWilkieHabeggerPilaCount` | `NOR-04/05/07/08` certified hyperbolic fixed points of real-analytic RRC-25 GRU; INT4/INT8 quantized grid fixed points |
| `constantterm/gln`: `ZilberPink/Khovanskii/Rolle/{Rolle,Iteration}.lean` | `rolleStep_holds`, `khovanskiiChainBound_of_rolleStep`, `khovanskiiBound_of_bezout_of_rolleStep` | Discrete Rolle sign-alternation root bounds & basin-code bit-budget sandwich (`NOR-08D`, `CTA-01` §2) |
| `constantterm/gln`: `ForMathlib/AsymptoticSpectrum/Tensor/{Classes,Mass}.lean` | `WeightedSamples`, `Classes`, `Classes.push`, `LogMassLE`, `LogMassLE.kron`, `Classes.logMassBounds`, `push_mem_logMassBounds` | `CTA-01` §6 / `CB23` 5D non-compensatory resource profiles, shared-weight amortization, and subadditive budget cones |

---

## 2. Pure Lean 4.35.0 Formalization Summary

- **File:** [`formal/PfaffianSpectrum.lean`](formal/PfaffianSpectrum.lean)
- **Compiler:** `Lean (version 4.35.0, x86_64-w64-windows-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)`
- **Dependencies:** Lean 4 `Init` only (zero Mathlib imports, compiles cleanly in ~5 s with zero warnings and zero errors).
- **Theorem count:** **82 public theorems** (+ 6 private helper theorems = **88 total**).
- **Axiom & placeholder audit:** `0` `sorry`, `0` `admit`, `0` custom `axiom` declarations. Exhaustive `#print axioms` across all 82 public theorems uses **only standard Lean axioms** (`propext`, `Classical.choice`, `Quot.sound`, or none).

### 2.1 Part A — Pfaffian Chain Format Calculus (`KhovanskiiFormat`)

For a smooth system of $n$ equations $H_1 = \dots = H_n = 0$ in $n$ state variables built from a Pfaffian chain of length $r$, max derivative degree $\alpha$, and equation degree $\beta$, we formalize `PfaffianSpec (n, r, α, β)`, `minGlnFormat` ($S = \max(16, n+r, \alpha, \beta)$), the classical Khovanskii (1991) / Gabrielov–Vorobjov (2004, Thm. 3.1) bound
$$K_{\mathrm{Kh}}(n, r, \alpha, \beta) = 2^{\binom{r}{2}}\,\beta^n\bigl(\min(n,r)\,\alpha + n(\beta - 1) + 1\bigr)^r,$$
`gln`'s iterated Rolle–Bézout bound (`glnIterBound` from `Iteration.lean` line 15), and `gln`'s tower `tw 3 S`:

- **Tower & collapse proofs:** `tw_add`, `tw_mono`, `kh_tower_monotone`, `pow_four_le_two_pow` ($x \ge 16 \implies x^4 \le 2^x$), `eight_mul_le_two_pow`, and **`glnIterBound_le_tw3`** (pure-Lean proof of the tower-collapse inequality in `gln`'s `Iteration.lean`).
- **Exact ML activation rules (affine preactivation $u = w \cdot x + b$):**
  - `exp(u)`: $+1$ chain func, $\alpha = 1$, $\beta = 1$ (`addExp_affine`; 1D bound $K_{\mathrm{Kh}} = 2$, `khovanskiiBound_1d_exp`).
  - `sigmoid(u)` & `tanh(u)`: $+1$ chain func, $\alpha = 2$, $\beta = 1$ (`addSigmoid_affine`, `addTanh_affine`; 1D bound $K_{\mathrm{Kh}} = 3$, `khovanskiiBound_1d_tanh`).
  - `softplus(u) = ln(1 + e^u)`: **$+2$ chain funcs** $(\sigma(u), \mathrm{softplus}(u))$ since $\mathrm{sp}'(u) = \sigma(u) u'$, $\alpha = 2$, $\beta = 1$ (`addSoftplus_affine`).
  - `GELU_sigmoid(u) = u \cdot \sigma(\kappa u)` (and `SiLU`): $+1$ chain func, $\alpha = 2$, output $\beta = 2$ (`addGeluSigmoid_affine`).
- **Exact unrolled recurrent networks (`unrolled_rnn_format`, `gru_pfaffian_format`, `unrolled_gru_format`, `unrolled_loop_format`):**
  - **$T$-step `tanh`/`sigmoid` RNN** (width $d$): $(n, r, \alpha, \beta) = (d,\, Td,\, 2T,\, 1)$. Chain degree grows **linearly** in unrolling depth $T$.
  - **$T$-step autonomous GRU** (`model25.py` / `NOR-04..08`, width $d$): $(n, r, \alpha, \beta) = \bigl(d,\, 3dT,\, \frac{T(T+11)-2}{2},\, T+1\bigr)$ for $T \ge 1$ (`unrolled_gru_format` + uniform `gln` sufficiency `unrolled_gru_hasFormatAtMost`).
  - **1-step GRU update-gate elimination (`gru_z_gate_elimination_tightens`):** Because $h'_i - h_i = (1 - z_i)(\tilde{h}_i - h_i)$ and $z_i = \sigma(\dots) \in (0, 1) \implies 1 - z_i > 0$ strictly everywhere, the period-1 fixed-point equations reduce identically to $\tilde{h}(h) - h = 0$ with $I - DF(h^*) = \mathrm{diag}(1 - z(h^*))(I - D\tilde{h}(h^*))$ preserving `HasInvertibleJacobian`. This drops $r$ from $3d$ to $2d$ and $\beta$ from $2$ to $1$, saving **446.5 bits** in $\log_2 K_{\mathrm{Kh}}$ at $d = 12$ and **761.9 bits** at $d = 16$.

### 2.2 Part B — Discrete Rolle, Contraction-to-Jacobian, & Basin-Code Sandwich (`RolleAndBasinCapacity`)

- **`discrete_rolle_root_bound` & `sign_alternating_root_bound`:** Any strictly sorted list of roots whose adjacent gaps each separate a critical point from `crits` (with `crits.length ≤ k`) obeys `roots.length ≤ k + 1`. Generalized inductively to $k$ derivative layers in `iterated_rolle_bound`.
- **`contraction_implies_id_sub_injective`:** Bridges `NOR-04/05/07/08` directly to `gln`'s `HasInvertibleJacobian` hypothesis: at any certified contracting fixed point ($\|DF(p)\| \le K < 1$, e.g. `NOR-04` $K_1 \le 0.9283$ and `NOR-08` $K_2 \le 0.8304$), $\xi \ne 0 \implies \|DF(p)\xi\| < \|\xi\| \implies (I - DF(p))\xi \ne 0$, so `HasInvertibleJacobian (id - F)` holds automatically!
- **`basin_bit_budget_sandwich` & `nor08_two_attractors_bit_obstruction`:** Combines finite pigeonhole (`basin_code_lower_bound`: any faithful $b$-bit code on $m$ separated attractors obeys $m \le 2^b$) with Khovanskii's finite upper bound $m \le K$ (guaranteeing an injective code of width $\lceil \log_2 K \rceil$ bits). Instantiated on `NOR-07/08` ($m = 2$): no 0-bit code exists and 1 bit suffices.

### 2.3 Part C — Strassen Asymptotic Spectrum & Subadditive Cost-Cone Calculus (`StrassenSpectrum`)

- **Preorders (`AsympLe` and `StrassenLe`):** Formalizes both bounded-overhead asymptotic dominance $a \le_\infty b \iff \exists c, \forall n,\, n\cdot a \le n\cdot b + c$ and Strassen $o(n)$-overhead dominance relative to a unit $u$ (`∀ k > 0, ∃ n > 0, (k·n)·a ≤ (k·n)·b + n·u`), proving reflexivity, transitivity, and additive compatibility (`asympLe_trans`, `asympLe_add`, `strassenLe_trans`, `strassenLe_add`, `strassenLe_of_asympLe`).
- **Spectral Soundness & Strict Separation (both $\mathbb{N}$-valued and exact $\mathbb{Q}_{\ge 0}$-valued):** `spectral_soundness_asymp`, `spectral_soundness_strassen`, `spectral_strict_separation_asymp`, `spectral_strict_separation_strassen`, `rat_spectral_soundness_asymp`, and `rat_spectral_strict_separation_asymp` (all proved via pure `Nat` Archimedean cancellation `nat_archimedean_le`).
- **Non-Compensatory Multidimensional Pareto (`costVec_asympLe_iff_le`) vs Shared-Weight Amortization (`amortized_asympLe_iff`):**
  - On `CostVec k` (independent-replica additive composition), `AsympLe a b ↔ le a b`: coordinate projections form a complete separating spectrum, so NO gain on axis $j$ can asymptotically compensate for a strict regression on axis $i$ (`CTA-01` §6 / `CB23`).
  - On `AmortizedCost` (shared static weights combined via `max`, per-query dynamic costs combined via `+`), `AsympLe a b ↔ a.dynamicCost ≤ b.dynamicCost`: static storage **vanishes asymptotically**! This formally explains why `CTA-01` §6 refuses to collapse persistent weight storage into amortized per-token rates.
- **Subadditive Resource-Cone Closure (`CostCone`, `CostCone.push`, `CostCone.inter`, `CostCone.spectral_le_amortized`) & Discrete `LogMassLE2.kron`:** Mirrors `gln`'s `Classes.logMassBounds`, `push_mem_logMassBounds`, and `LogMassLE.kron` (`sum(kron(u, v)) = sum(u) · sum(v) ≤ 2^(h₁ + h₂)`).

---

## 3. Empirical CPU Verification & Honest Gap Analysis

All numerical computations run deterministically (`seed = 20261229`) on CPU (`0 MiB` GPU) via [`src/pfaffian_format_and_spectrum.py`](src/pfaffian_format_and_spectrum.py), audited by 13 unit tests in [`tests/test_gln_pfaffian_spectrum_01.py`](tests/test_gln_pfaffian_spectrum_01.py) (`13/13 PASS`), with machine-readable output frozen in [`receipts/gln_pfaffian_spectrum_01_receipt.json`](receipts/gln_pfaffian_spectrum_01_receipt.json).

### 3.1 RRC-25 GRU (`d = 12`, `VOCAB = 16`) & `d = 16` Comparison vs `NOR-07/08`

Inspecting `research/rrc_compactification/model25.py` confirms that the original 1,000-parameter RRC-25 GRU checkpoint (SHA-256 `54f225f2a61c52fee5a740576eaab3bcbc5280a595fc1ac1ac115ec8ac26c41b`) has **`HIDDEN = 12`** hidden coordinates and **`VOCAB = 16`** logits (`3·12·(8+12) + 6·12 + 13·16 = 1000`). We therefore report **both** exact RRC-25 `d = 12` (1-, 12-, and 24-step blocks matching `NOR-04/05/07/08`) **and** `d = 16` (1- and 12-step unrolled):

| System | $(n, r, \alpha, \beta)$ | $S_{\mathrm{gln}}$ | $\log_2 K_{\mathrm{Kh}}$ (bits) | $\log_{10} K_{\mathrm{Kh}}$ | $\log_2 B_{\mathrm{gln\text{-}iter}}$ | `gln` $\mathrm{tw}\,3\,S$ | `NOR-07/08` certified |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1D `tanh`/`sigmoid` RNN | $(1, 1, 2, 1)$ | 16 | 1.58 (`K = 3`) | 0.48 | 3,566.37 | $2^{2^{2^{16}}}$ | — (3/3 sharp) |
| 2D `tanh`/`sigmoid` RNN | $(2, 2, 2, 1)$ | 16 | 5.64 (`K = 50`) | 1.70 | 5,476.96 | $2^{2^{2^{16}}}$ | — (9 ≤ 50) |
| **RRC-25 GRU ($d=12$, 1-step, $z$-reduced)** | $(12, 24, 5, 1)$ | 36 | **418.34** | **125.93** | 270,965.27 | $2^{2^{2^{36}}}$ | 2 (1 bit) |
| RRC-25 GRU ($d=12$, 1-step, full $3d$) | $(12, 36, 5, 2)$ | 48 | 864.83 | 260.34 | 746,485.69 | $2^{2^{2^{48}}}$ | 2 (1 bit) |
| RRC-25 GRU ($d=12$, 12-step `NOR-04`) | $(12, 432, 137, 13)$ | 444 | 97,808.14 | 29,443.18 | $1.009 \times 10^9$ | $2^{2^{2^{444}}}$ | 2 (1 bit) |
| RRC-25 GRU ($d=12$, 24-step `NOR-07/08`) | $(12, 864, 419, 25)$ | 876 | 383,564.93 | 115,464.55 | $8.491 \times 10^9$ | $2^{2^{2^{876}}}$ | 2 (1 bit) |
| **GRU ($d=16$, 1-step, $z$-reduced)** | $(16, 32, 5, 1)$ | 48 | **698.88** | **210.38** | 664,309.85 | $2^{2^{2^{48}}}$ | 2 (1 bit) |
| GRU ($d=16$, 1-step, full $3d$) | $(16, 48, 5, 2)$ | 64 | 1,460.80 | 439.74 | 1,833,338.57 | $2^{2^{2^{64}}}$ | 2 (1 bit) |
| GRU ($d=16$, 12-step unrolled) | $(16, 576, 137, 13)$ | 592 | 172,121.80 | 51,813.82 | $2.474 \times 10^9$ | $2^{2^{2^{592}}}$ | 2 (1 bit) |

**Honest gap diagnosis:**
1. The universal worst-case Khovanskii bit budget for RRC-25's 1-step fixed points is **419 bits** ($K_{\mathrm{Kh}} \approx 8.55 \times 10^{125}$, already reduced by 446 bits via our exact $z$-gate elimination), and **97,809 bits** for the 12-step map — whereas `NOR-07/08` certifies **2** attractors (**1 bit**). Meanwhile `gln`'s formal `tw 3 S` tower is doubly exponential above that ($\log_2 \log_2 \mathrm{tw}\,3\,36 = 2^{36} \approx 6.87 \times 10^{10}$).
2. This gap is **structural, not an artifact**: universal Pfaffian bounds quantify uniformly over *all* weight matrices of arbitrary norm (where spin-glass / uncoupled bistable networks genuinely exhibit $3^d$ fixed points and $2^d$ attractors). By contrast, `NOR-04..08` uses weight-specific rational Volterra contraction certificates ($K_1 \le 0.9283$, $K_2 \le 0.8304$) on the actual trained checkpoint. Khovanskii / `gln` provides the *qualitative finiteness and structural complexity envelope*; local interval-contraction certificates provide the *quantitative instance-tight attractor count*.

### 3.2 1D/2D `tanh` & `sigmoid` Fixed Points and INT4 / INT8 Pila–Wilkie Quantized-Grid Audit

- **1D suite (7 regimes):** Every instance obeys Rolle interleaving (`roots ≤ crits + 1`) and Khovanskii's bound $K_{\mathrm{Kh}}(1,1,2,1) = 3$. Both `tanh(2x) - x = 0` and `sigmoid(6x - 3) - x = 0` **attain the exact bound 3/3** (2 attractors + 1 repeller, interleaved by 2 exact derivative zeros).
- **2D suite (5 canonical regimes + 10 random seeded trials):** All 15 systems strictly obey $K_{\mathrm{Kh}}(2,2,2,1) = 50$ (max observed: **9** nondegenerate fixed points and **4** attractors in uncoupled bistable `tanh` and `sigmoid`).
- **Pila–Wilkie height-$T$ quantized grid audit (INT4 $T \in \{7, 8\}$; INT8 $T \in \{127, 128\}$):**

| 2D System | Real nondeg. (attractors) | INT4 $T=7$ exact / lattice | INT4 $T=8$ exact / lattice | INT8 $T=127$ exact / lattice | INT8 $T=128$ exact / lattice |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tanh_2d_uncoupled_bistable` | 9 (4) | 1 / 9 | 1 / 9 | 1 / 25 | 1 / 25 |
| `tanh_2d_coupled_symmetric` | 5 (2) | 1 / 13 | 1 / 13 | 1 / 29 | 1 / 29 |
| `tanh_2d_coupled_skew_biased` | 1 (0) | 0 / 7 | 0 / 7 | 0 / 1 | 0 / 0 |
| `sigmoid_2d_uncoupled_bistable` | 9 (4) | 0 / **64 (100%!)** | 1 / 49 | 0 / 16 | 1 / 25 |
| `sigmoid_2d_coupled_random_seed` | 1 (1) | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |

**Key empirical findings:**
1. **Transcendental rational sparsity (Pila–Wilkie / Lindemann–Weierstrass):** Exact continuous fixed points landing on the rational grid $T^{-1}\mathbb{Z}^2$ never exceed **1** across all 4 heights and all 5 regimes (`(0,0)` for zero-bias `tanh`; `(1/2, 1/2)` on even-denominator `T = 8, 128` only for `sigmoid(6x - 3)`).
2. **Quantized-map snapping vs real dynamics:** Discrete rounding $Q_T(F(k/T)) = k/T$ creates spurious lattice fixed points whenever $|F(x) - x| < \frac{1}{2T}$. Most strikingly, for `sigmoid(6x - 3)` at symmetric INT4 ($T = 7$), $|F(k/7) - k/7| < 1/14$ at every grid point, causing **all 64/64 INT4 states to freeze** (`100%` spurious lattice fixed points vs 9 real fixed points); moving to INT8 ($T = 127$) breaks the freeze down to `16 / 16,384` (`0.098%`). Conversely, `tanh_2d_coupled_skew_biased` has 7 spurious INT4 fixed points but 0 lattice fixed points at INT8 ($T=128$) around its unstable source.

### 3.3 Strassen Asymptotic Dominance & Separation Witnesses on `CTA-01` / `CB23` 5D Profiles

Evaluating 6 illustrative normalized 5D profiles `(mdl_weight_bytes, peak_hbm_bytes, kv_cache_bytes, latency_us, utility_deficit_bps)` (30 ordered pairs, exact `Fraction` arithmetic):
- **Independent-replica additive monoid (`CostVec 5`):** 5 profiles (`Dense-FullAttn-Baseline`, `TokenAxis-GatedDeltaNet`, `DepthAxis-LoopedRecurrent`, `SparseAxis-MoE-Active`, `WorkspaceAxis-RLM-External`) are pairwise incomparable on the Pareto frontier; only `Strictly-Dominated-Naive` is dominated (by `TokenAxis-GatedDeltaNet`). Every one of the 29 non-dominated ordered pairs receives both a tight coordinate projection witness $\pi_i$ and an all-positive rational scalarization witness $\phi_w$ with verified strict gap $\phi(b) < \phi(a)$.
- **Shared-weight amortized monoid (`AmortizedCost`):** Static `mdl_weight_bytes` vanishes asymptotically, collapsing `DepthAxis-LoopedRecurrent` out of the Pareto frontier (now dominated by `TokenAxis-GatedDeltaNet` on all 4 dynamic axes: HBM, KV, latency, utility deficit), concretely illustrating our Lean theorem `amortized_asympLe_iff` and `CTA-01` §6's accounting separation rule.

---

## 4. Scope & Limitations

- The Lean 4 module proves format calculus, discrete Rolle bounds, contraction-to-Jacobian injectivity, basin-code bit-budget bounds, Strassen asymptotic preorder soundness/separation, and discrete `LogMassLE2` / `CostCone` closure directly in `Init`-only Lean 4.35.0; it cites (without re-proving Mathlib real-analytic manifold theory) `constantterm/gln`'s analytic `KhovanskiiPfaffianBound` and `PilaWilkieHabeggerPilaCount`.
- The 5D `CTA-01` / `CB23` profiles in Section 3.3 are illustrative normalized cost vectors constructed to verify the exact Strassen separation and amortization theorems, not new pretrained LLM benchmark runs.
- No sealed test cohorts were accessed; all runs are CPU-only (`0 MiB` GPU VRAM).

---

## 5. Reproduction Commands

```powershell
# 1. Verify Lean 4.35.0 module (0 sorry, 0 warnings, 0 errors)
$env:PATH = "$env:USERPROFILE\.elan\bin;$env:PATH"
elan run leanprover/lean4:v4.35.0 lean research/gln_pfaffian_spectrum_01/formal/PfaffianSpectrum.lean

# 2. Regenerate deterministic receipt & run all 13 CPU tests (0 MiB GPU)
python research/gln_pfaffian_spectrum_01/src/pfaffian_format_and_spectrum.py
python -m pytest research/gln_pfaffian_spectrum_01/tests/test_gln_pfaffian_spectrum_01.py -v
```
