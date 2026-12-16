# DCF-25: Structural Spectral-Regime Exceptional Locus $Z$ for Wide-Graph BP Failure

**Status:** `PASS` (5/5 empirical/adversarial gates, 37 Lean 4.34.1 theorems / 20 axiom-audited, 12/12 adversarial certificate controls rejected)  
**Branch:** `research/dcf25-spectral-regime-locus` (stacked on `research/dcf01-dense-compute-frontier-20261125`)  
**Scope:** Apply CHS-01's `(exceptional locus Z, error bound B)` framework to build an independently checkable spectral / Dobrushin / non-backtracking Belief Propagation (BP) regime certificate separating the provably contractive safe regime from the non-contractive exceptional locus $Z$ on the actual DCF-14, DCF-21, and DCF-24 binary factor-graph families.

---

## 1. Executive Summary

Prior experiments in the DCF series showed two complementary failures of heuristic routing:
- **DCF-21:** Escalate-on-abstention (heuristic confidence abstention) failed because loopy BP makes *confident wrong decisions* on loopy graphs (`27%` of BP/exact decision changes are confident BP errors), while most abstentions occur where exact inference also abstains.
- **DCF-24:** Induced treewidth determines *exact elimination cost*, not BP accuracy. Wide graphs with weak loop correlations can be BP-accurate (`weak_dense`, width up to `21`), whereas narrow graphs with frustrated or strongly coupled loops (`ktree` width `2–5`, frustrated width-2 diamonds) fail BP catastrophically.

DCF-25 replaces heuristic abstention and width-only thresholds with an **exact rational/integer contraction certificate** `(M, den, w, num)` over the query-component **weighted non-backtracking (Hashimoto) BP Jacobian upper bound** $M_{\text{NB}}$:
1. **Lean 4.34.1 Formal Core (`SpectralRegimeLocus.lean`):** 37 total theorems (20 `#print axioms`-audited), pure `Init` (zero Mathlib, zero `sorry`/`admit`, axioms strictly in `{Classical.choice, Quot.sound, propext}`), mechanizing weighted/unweighted contraction, fixed-point uniqueness, exact Banach a posteriori & finite-step error bounds $B(t)$, 1/2-damped BP contraction preservation, CHS-01 directed regime-patch join `(U₁, B₁) ⊔ (U₂, B₂)`, acyclic non-backtracking certifiability (Theorem 19), strict weighted-vs-unweighted separation (Theorem 18), and non-contractive escape witnesses inside $Z = \{\rho(M) \ge 1\}$ (frustrated odd 3-cycle oscillation and ferromagnetic 2-cycle bifurcation).
2. **Structural Exceptional Locus Decomposition (`Z_BP = Z_spec ∪ Z_readout`):** Auditing the real DCF-14 and DCF-21 records uncovered an exact second failure locus alongside spectral non-contraction: `fg.loopy_bp` reads multi-variable query parity via an independence product whenever no single factor covers the query scope $Q$. Even on acyclic graphs ($\rho(M_{\text{NB}}) = 0$) where BP messages are exact, uncovered cross-block parity queries (`Z_readout`) produce errors up to `0.3773`. Combining the spectral locus $Z_{\text{spec}} = \{\rho(M_{\text{NB}}) \ge 1\}$ with $Z_{\text{readout}}$ eliminates **100% of false-safe decision errors (`0 / 342`, `0.00%`)** across all `783` real verified DCF-14 / DCF-21 / DCF-24 graphs (`1,478` decision cells), vs `13` confident wrong decisions (`1.64%` false-safe) for heuristic confidence-abstention and `30` (`3.79%` false-safe) for `width ≤ 4`.
3. **Side-by-Side Conservatism Tradeoff (`ρ_∞` vs `ρ(M_NB)` and DCF-24):**
   - Weighted Collatz–Wielandt non-backtracking certificates (`ρ(M_NB) < 1`) are **2.95×–3.03× less conservative** than unweighted Dobrushin $\ell_\infty$ (`ρ_∞ < 1`): across the `783` pooled real DCF graphs, `ρ_∞ < 1` certifies only `88` raw / `58` readout-gated graphs (rejecting `100%` of `star` and `tree` because high degree makes $\rho_\infty$ up to `249.9`), while exact integer `ρ(M_NB) < 1` certificates verify `267` raw / `171` readout-gated graphs—including wide `weak_dense` graphs up to width `20–21`—with `0` decision errors and max solver posterior error `0.0106`.
   - **Honest conservatism on DCF-24 (`88` wide graphs, width `5–19`):** Global worst-case $\rho(M_{\text{NB}}) \in [1.20, 11.12] \ge 1$ on all `88` DCF-24 instances (`100%` escalation, `0%` false-safe). This reflects both a real safety catch (DCF-24 contains solver BP errors up to `0.2950` on `sparse`, `0.2034` on `grid`, and `0.0803` on `dense`, including a confident error missed by `heuristic_conf_abstain`) and a genuine structural conservatism gap: global worst-case $\hat{L}_a = \sup_\eta |\partial f/\partial \eta|$ ignores strong unary evidence saturation that keeps empirical BP error `< 0.02` on `89%` of DCF-24 instances. Closing that gap requires local/evidence-conditioned cavity-box contraction certificates rather than uncertified heuristics.

---

## 2. Lean 4.34.1 Formal Core (`SpectralRegimeLocus.lean`)

Verified deterministically by `formal_audit.py` against Lean `4.34.1` (`leanprover/lean4:v4.34.1`, pure `Init`, no Mathlib):
- **Total theorems:** `37` (`20` explicitly axiom-audited via `#print axioms` in `formal_axioms.txt`)
- **Forbidden tokens (`sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `extern`, `import Mathlib`):** `0`
- **Observed axioms:** `Classical.choice`, `Quot.sound`, `propext` only
- **Source SHA-256:** `c49f68d905f6e6e286205332828076371d84f08241162cb90c60174242b090cc`

| Group | Audited Theorems (`DCF25.SpectralRegimeLocus.*`) | Mechanized Guarantee |
|---|---|---|
| Contraction & Error Bound $B$ | `weighted_one_step_contraction`, `unweighted_one_step_contraction`, `weighted_iter_contraction`, `fixed_point_unique`, `a_posteriori_fixed_point_bound`, `finite_step_error_bound`, `damped_operator_contraction` | Exact integer `ContractionCert m` (`∀ i, ∑_j M_{ij} w_j ≤ num * w_i`, `num < den`, `w > 0`) implies strict geometric contraction, fixed-point uniqueness outside $Z$, exact Banach a posteriori bound `(den - num) * |x_i - x*_i| ≤ den * Δ * w_i`, finite-step decay `(num/den)^t`, and contraction preservation under 1/2-damped BP (`(den + num)/(2*den) < 1`). |
| CHS-01 Directed Patch Join | `regime_patch_join_locus`, `regime_patch_join_comm_safe`, `regime_patch_join_bound_comm`, `regime_patch_join_assoc_safe`, `regime_patch_atlas_sound`, `safe_router_zero_false_safe`, `spectral_patch_join_sound` | Joining certified patches `(U₁, B₁) ⊔ (U₂, B₂) = (U₁ ∪ U₂, max B₁ B₂)` intersects residual loci `Z(p₁ ⊔ p₂) ↔ Z(p₁) ∧ Z(p₂)`, extends to finite atlases, and proves unconditional zero-false-safe routing (with zero axioms on `safe_router_zero_false_safe`). |
| Non-Contractive Escape in $Z$ | `frustrated_cycle_oscillates`, `frustrated_cycle_no_contraction_cert`, `ferromagnetic_loop_three_fixed_points`, `ferromagnetic_loop_no_contraction_cert` | Explicit negative controls inside $Z$: frustrated odd 3-cycle ($\rho = 1$) oscillates permanently with period 6; saturated ferromagnetic 2-cycle ($\rho = 2$) has 3 distinct fixed points `(-B,-B), (0,0), (+B,+B)`. Neither admits ANY `ContractionCert` for any `w > 0` and `num < den`. |
| Weighted vs Unweighted Separation | `weighted_cert_strictly_stronger_than_unweighted`, `acyclic_nonbacktracking_admits_contraction_cert` | Proves `M_asym / 20` fails every unweighted $\ell_\infty$ bound ($\rho_\infty = 1.5$) yet admits a weighted certificate ($\rho_w = 0.9$), and proves **every** acyclic (strictly lower-triangular) non-backtracking matrix admits an exact positive-gauge `ContractionCert` with arbitrarily strong ratio `1 / den < 1` regardless of how large the unweighted row sums are. |

---

## 3. Exact Rational/Integer Certificate Construction (`spectral_cert.py`)

Given any binary factor graph `prob`, we restrict to its query component `comp` and form the directed non-backtracking edge set $E_{\text{NB}} = \{(a, v) : |s_a| \ge 2,\, v \in s_a\}$ (unary factors enter BP only as constant external fields with zero message Jacobian). For each factor $a$ and distinct variables $v, u \in s_a$, the Mooij–Kappen (2007) log-odds Jacobian supremum is bounded in closed form by:
$$\hat{L}_a(v, u) = \tanh\!\left(\frac{1}{4}\max_{z, z' \in \{0,1\}^{|s_a|-2}} \left|\log \frac{\psi_a(1, 1, z)\,\psi_a(0, 0, z')}{\psi_a(1, 0, z)\,\psi_a(0, 1, z')}\right|\right) \in [0, 1],$$
quantized strictly upward onto `den = 1_000_000` via $M_{e, e'} = \min(\text{den}, \lceil (\hat{L}_a(v, u) + 10^{-9})\,\text{den}\rceil)$.
- **Unweighted Dobrushin $\ell_\infty$ (`chs01_rho_inf`):** `w = 1`, `num_inf = max_e ∑_{e'} M_{e, e'}`, certified iff `num_inf < den`.
- **Weighted Non-Backtracking Spectral (`chs01_rho_nb`):** If $E_{\text{NB}}$ is acyclic (Kahn topological sort, $\rho(M_{\text{NB}}) = 0$), constructs exact bottom-up integer weights `w > 0` (Lean Theorem 19). Otherwise runs sparse shifted power iteration on the peeled cyclic core; whenever $\rho(M_{\text{NB}}) < 1$, runs matrix-free Neumann iteration $v = \mathbf{1} + \gamma^{-1} M v$ ($\gamma \in (\rho, 1)$), quantizes $w_e = \max(1, \lceil 10^4 \cdot \text{round}(v_e, 9)\rceil)$, and checks exact integer inequality `∑_{e'} M_{e, e'} w_{e'} ≤ num_w * w_e < den * w_e`.
- **Independent Pure-Integer Verification:** Every single positive certificate emitted across all `783` real graphs and `36` Cohort D graphs is verified by `verify_contraction_certificate` in pure arbitrary-precision Python `int` arithmetic against `prob` re-extracted from scratch.

---

## 4. Head-to-Head Regime Certification Results (`receipt.json`)

All metrics below are computed directly from the committed, exact-verified datasets at budget `B = 18` (`penalties ∈ {4, 9}` on DCF-14 test and DCF-21; protocol penalty on DCF-24). Primary evaluation is **vs solver-model exact posterior** (`p_sol`, the mathematical target of BP contraction); secondary evaluation **vs generating-model reference** (`p_ref`, which additionally includes deliberate `misspec=True` noise distortion on `s % 3 == 2` instances) is reported alongside it.

### 4.1 Pooled Real DCF Benchmark (`DCF-14 test + DCF-21 + DCF-24`: 783 verified graphs, 1,478 cells)

| Policy | Safe Cells | Escalation | Dec. Errors (vs Solver) | False-Safe Rate (Solver) | Confident Wrong (Solver) | Max Err (Solver) | EU Regret (Solver) | Dec. Errors (vs Gen. Ref) | False-Safe Rate (Gen. Ref) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_bp` | 1478 (100.0%) | 0.0% | 84 | 5.68% | 13 | 0.5616 | 0.0367 | 107 | 7.24% |
| `heuristic_conf_abstain` (DCF-21/24) | 793 (53.7%) | 46.3% | 13 | 1.64% | 13 | 0.3230 | 0.0039 | 54 | 6.81% |
| `width_le_2` | 480 (32.5%) | 67.5% | 7 | 1.46% | 0 | 0.3773 | 0.0020 | 19 | 3.96% |
| `width_le_4` | 792 (53.6%) | 46.4% | 30 | 3.79% | 2 | 0.5000 | 0.0141 | 47 | 5.93% |
| `width_le_8` | 1156 (78.2%) | 21.8% | 64 | 5.54% | 7 | 0.5616 | 0.0271 | 85 | 7.35% |
| `chs01_rho_inf_raw` ($\rho_\infty < 1$ only) | 176 (11.9%) | 88.1% | 5 | 2.84% | 0 | 0.3773 | 0.0016 | 6 | 3.41% |
| `chs01_rho_nb_raw` ($\rho(M_{\text{NB}}) < 1$ only) | 534 (36.1%) | 63.9% | 7 | 1.31% | 0 | 0.3773 | 0.0020 | 20 | 3.75% |
| **`chs01_rho_inf_full`** ($\rho_\infty < 1 \land \text{readout}$) | **116 (7.8%)** | **92.2%** | **0** | **0.00%** | **0** | **0.0027** | **0.0000** | **0** | **0.00%** |
| **`chs01_rho_nb_full`** ($\rho(M_{\text{NB}}) < 1 \land \text{readout}$) | **342 (23.1%)** | **76.9%** | **0** | **0.00%** | **0** | **0.0106** | **0.0000** | **0** | **0.00%** |

> **Note on `misspec=True` coupling in DCF-14/21:** In the DCF-14/21 generator (`query_size = 1 + s % 3`, `misspec = (s % 3 == 2)`), every misspecified pairwise graph also has `query_size = 3`, which cannot be covered by any binary factor (`q_covered = False`). Thus `Z_readout` structurally isolates both uncovered cross-block parity errors *and* pairwise misspecified 3-variable queries; solver-model fidelity (`p_sol`) remains the primary test of BP contraction.

### 4.2 Per-Cohort Breakdown (vs Solver Exact)

| Cohort | Graphs / Cells | Width | `heuristic_conf_abstain` (Safe / Esc / Err / FS%) | `width_le_4` (Safe / Esc / Err / FS%) | `chs01_rho_inf_full` (Safe / Esc / Err / FS%) | `chs01_rho_nb_full` (Safe / Esc / Err / FS%) | `NB / L∞` Graph Ratio |
|---|---:|---:|---|---|---|---|---:|
| **DCF-14 test** (10 families) | 288 / 576 | 0–21 | 297 / 48.4% / 3 / 1.01% | 292 / 49.3% / 16 / 5.48% | 42 / 92.7% / **0 / 0.00%** | 130 / 77.4% / **0 / 0.00%** | **3.10×** (65 vs 21) |
| **DCF-21 gen.** (10 families) | 407 / 814 | 0–21 | 431 / 47.1% / 9 / 2.09% | 500 / 38.6% / 14 / 2.80% | 74 / 90.9% / **0 / 0.00%** | 212 / 74.0% / **0 / 0.00%** | **2.86×** (106 vs 37) |
| **DCF-24 high-width** (`dense`/`grid`/`sparse`) | 88 / 88 | 5–19 | 65 / 26.1% / 1 / 1.54% | 0 / 100.0% / 0 / 0.00% | 0 / 100.0% / **0 / 0.00%** | 0 / 100.0% / **0 / 0.00%** | N/A (0 vs 0; all in $Z_{\text{spec}}$) |
| **Cohort D** (double dissociation) | 36 / 72 | 2–9 | 27 / 62.5% / 1 / 3.70% | 48 / 33.3% / 5 / 10.42% | 24 / 66.7% / **0 / 0.00%** | 48 / 33.3% / **0 / 0.00%** | **2.00×** (24 vs 12) |

### 4.3 Per-Family Spectral vs Width Separation (Pooled Real DCF, 783 Graphs)

| Family | Graphs | Width `[min, med, max]` | `ρ_∞` median | `ρ(M_NB)` median | Safe `ρ_∞` (raw / full) | Safe `ρ(M_NB)` (raw / full) | Max BP Err (All) | Max BP Err (`ρ_NB` full) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `chain` | 66 | `[1, 1, 2]` | 0.945 | 0.000 | 66 / 39 | 66 / 39 | 0.3773 | **0.0000** |
| `tree` | 66 | `[1, 1, 3]` | 4.287 | 0.000 | **0 / 0** | **66 / 40** | 0.2738 | **0.0000** |
| `star` | 96 | `[1, 1, 3]` | 20.969 | 0.000 | **0 / 0** | **96 / 57** | 0.1348 | **0.0000** |
| `weak_dense` | 52 | `[2, 8, 21]` | 1.350 | 0.823 | 20 / 18 | **30 / 28** | 0.3271 | **0.0045** |
| `grid` | 78 | `[2, 8, 17]` | 2.637 | 1.762 | 0 / 0 | 5 / 5 | 0.2678 | **0.0106** |
| `sparse` | 86 | `[2, 7, 16]` | 4.877 | 2.176 | 0 / 0 | 1 / 1 | 0.4850 | **0.0073** |
| `dense` | 84 | `[2, 9, 21]` | 9.238 | 5.134 | 0 / 0 | 1 / 0 | 0.2443 | 0.0000 |
| `ktree` | 96 | `[2, 4, 5]` | 12.877 | 3.756 | 0 / 0 | 0 / 0 | 0.3140 | 0.0000 |
| `hyper` | 75 | `[0, 8, 21]` | 11.194 | 5.525 | 1 / 1 | 1 / 1 | 0.5616 | **0.0000** |
| `xor_noiseless` | 84 | `[0, 7, 18]` | 10.000 | 5.563 | 1 / 0 | 1 / 0 | 0.5000 | 0.0000 |

### 4.4 Cohort D Double Dissociation (36 Exact-VE-Verified Graphs, 72 Cells)

| Regime | Graphs | Width | `ρ_∞` range | `ρ(M_NB)` range | Safe `width ≤ 4` | Safe `ρ_∞` | Safe `ρ(M_NB)` | Max BP Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `narrow_noncontractive_Z` (frustrated diamonds & parallel loops) | 12 | `2` | `[1.68, 1.96]` | `[1.31, 1.63]` | 12/12 (5 errs!) | **0/12** | **0/12** | 0.2177 |
| `wide_contractive_U` (weak wide dense & 6×6/7×7 grids) | 12 | `6–9` | `[0.56, 0.72]` | `[0.50, 0.64]` | 0/12 (false esc!) | **12/12** | **12/12** | **0.0005** |
| `asymmetric_nb_only_U` (strong star + weak cycle / hubs) | 12 | `2` | `[2.64, 9.90]` | `[0.26, 0.56]` | 12/12 | **0/12** | **12/12** | 0.0414 (0 dec. errs) |

---

## 5. Adversarial Certificate Controls (12/12 Rejected)

Every adversarial control tampers with a valid integer `ContractionCert` (or attempts to certify an escape witness inside $Z$) and is checked by the pure-integer independent verifier `verify_contraction_certificate`:

| # | Control | Outcome | Exact Verifier Rejection Reason |
|---:|---|---|---|
| 1 | `01_forged_contraction_bound` (`num` reduced by 1) | REJECTED | `row_contraction_violated` |
| 2 | `02_non_contractive_num_ge_den` (`num = den`) | REJECTED | `invalid_contraction_num` |
| 3 | `03_zero_gauge_weight` (`w[0] = 0`) | REJECTED | `non_positive_weight` |
| 4 | `04_negative_gauge_weight` (`w[1] = -5`) | REJECTED | `non_positive_weight` |
| 5 | `05_tampered_row_sum_witness_weight` (perturbed `w[0]`) | REJECTED | `row_contraction_violated` |
| 6 | `06_missing_nb_edge_in_matrix` (dropped nonzero edge) | REJECTED | `missing_nb_edge` |
| 7 | `07_understated_coupling_entry` (`M_{e,e'}` lowered by 1) | REJECTED | `understated_coupling` |
| 8 | `08_truncated_edge_dimension` (dropped edge from `E_NB`) | REJECTED | `dimension_mismatch` |
| 9 | `09_non_positive_denominator` (`den = 0`) | REJECTED | `invalid_denominator` |
| 10 | `10_forged_readout_coverage_claim` (uncovered chain query) | REJECTED | `readout_uncovered` |
| 11 | `11_forged_aposteriori_error_bound` (`B - 1` vs Lean Thm 5) | REJECTED | `forged_aposteriori_bound` |
| 12 | `12_escape_witnesses_frustrated_and_ferromagnetic_in_Z` ($\rho = 1.0, 1.80$) | REJECTED | `row_contraction_violated` (both) |

---

## 6. Reproducibility & Verification Commands

```bash
python -m unittest discover -s research/dcf25_spectral_regime_locus -p "test_*.py" -v
python research/dcf25_spectral_regime_locus/regime_audit.py --check
python research/dcf25_spectral_regime_locus/formal_audit.py --check
python research/dcf25_spectral_regime_locus/manifest.py --check
```
