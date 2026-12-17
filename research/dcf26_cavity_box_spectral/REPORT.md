# DCF-26: Evidence-Conditioned Cavity-Box Spectral Certificates on Wide & Real DCF Factor Graphs

**Status:** `PASS` (7/7 empirical/adversarial gates, 33 Lean 4.34.1 theorems / 16 axiom-audited, 14/14 adversarial certificate controls rejected)  
**Branch:** `research/dcf26-cavity-box-spectral-cert` (stacked on `research/dcf25-spectral-regime-locus`)  
**Scope:** Break DCF-25's 100% conservatism on the 88 wide DCF-24 graphs (width `5–19`) and `76.9%` escalation on pooled real DCF (`783` verified graphs / `1,478` decision cells) using **evidence-conditioned outward-rounded invariant cavity-box spectral certificates** and **exact Weitz Self-Avoiding Walk (SAW) marginal decision enclosures**, while maintaining provably `0.00%` false-safe decision error.

---

## 1. Executive Summary

In **DCF-25**, global worst-case non-backtracking spectral certification ($\rho_{\text{global}}(M_{\text{NB}}) < 1 \land \text{q\_covered}$) achieved `0 / 342` (`0.00%`) false-safe decision error across all `783` real DCF graphs, but escalated **100% (`88 / 88`)** of the wide DCF-24 instances ($\rho_{\text{global}} \in [1.20, 11.12]$) and `76.9%` of pooled real DCF cells because worst-case Mooij–Kappen Jacobian entries evaluate $|\partial \Phi / \partial \eta|$ at the worst possible cavity log-odds $\eta^*$ (e.g. $\eta^* = 0$ for `agree`/`xor`), ignoring unary evidence saturation.

DCF-26 resolves this bottleneck and uncovers three sharp structural results:

1. **Outward-Rounded Invariant Cavity-Box Contraction (`cavity_box_cert.py`):**
   Starting from exact global finite factor log-odds bounds $B^{(0)} = \prod_{e \in E_{\text{NB}}} [\underline{m}^{(0)}_e, \overline{m}^{(0)}_e]$ (which contain every possible BP fixed point), we iterate exact monotone interval-BP (2-endpoint exact for pairwise $k=2$; exact $2^{k-1}$-corner evaluation for $k \ge 3$) with outward integer quantization (`BOX_SCALE = 1_000_000`) to obtain an independently checkable invariant cavity box $B_{\text{cav}}$ satisfying $F_{\text{BP}}(B_{\text{cav}}) \subseteq B_{\text{cav}}$. Restricting the non-backtracking Jacobian supremum to $B_{\text{cav}}$ produces an entrywise tighter exact integer matrix $M_{\text{NB}}(B_{\text{cav}}) \le M_{\text{NB}}(B_{\text{global}})$, preserving every global DCF-25 certificate (`U_global ⊆ U_cav` verified on `100%` of `831` graphs) while slashing $\rho(M_{\text{NB}})$ below `1` across strongly coupled evidence-saturated loopy graphs (`grid` median `1.762 -> 0.776`, `sparse` median `2.176 -> 0.727`, `DCF-24` raw `0/88 -> 35/88`, readout-gated `0/88 -> 28/88`).
2. **Discovery & Closure of the Third Exceptional Locus (`Z_bethe`):**
   Auditing pure cavity-box contraction + readout coverage (`dcf26_cav_nb_readout`: `552 / 1,478` cells, `28 / 88` on DCF-24) exposed a fundamental structural distinction that was invisible under DCF-25's weak-coupling global regime: **global BP fixed-point uniqueness ($\rho(M_{\text{NB}}(B_{\text{cav}})) < 1$) + readout coverage is necessary but not sufficient for zero false-safe decisions on strongly coupled loopy graphs.** Across `552` cavity-box + readout cells, BP converged to its exact unique Bethe fixed point (`max_box_width ~ 1e-6`), yet nonzero Bethe loop bias straddled a Bayes decision threshold on `9` cells (`1.63%` false-safe — `1` on DCF-24 `grid n=100 seed=487100` where `p_bp = 0.1884` vs `p_exact = 0.2304` across $\tau = 0.2000$, `6` on DCF-14/21 `hyper`, and `2` on DCF-21 `sparse`). Intersecting with **exact breadth-first Weitz (STOC 2006) SAW-tree marginal enclosures** $p_{\text{exact}} \in [p_{\text{lo}}, p_{\text{hi}}]$ (`0 / 831` enclosure violations) closes the third exceptional locus:
   $$Z_{\text{BP}}^{\text{full}} = Z_{\text{spec}}(B_{\text{cav}}) \;\cup\; Z_{\text{readout}} \;\cup\; Z_{\text{bethe}}.$$
   This restores **`0.00%` false-safe decision error (`0` errors vs both solver exact and generating reference, `0.0000` EU regret)** while breaking DCF-25's `0 / 88` DCF-24 wall:
   - **DCF-24 wide graphs (`88` graphs, widths `5–19`):** `0 / 88` (`0.0%`, DCF-25) $\to$ **`22 / 88` (`25.0%`, `max_err = 0.0132`, widths up to `16`)** under `dcf26_cav_exact_decision` / `dcf26_patch_join_full`, and **`26 / 88` (`29.5%`, `max_err = 0.0277`)** under `dcf26_patch_join_saw_full` — **all with `0` errors (`0.00%` false-safe)!**
   - **Pooled Real DCF (`783` graphs, `1,478` cells):** `342 / 1,478` (`23.1%`, DCF-25) $\to$ **`477 / 1,478` (`32.3%`, +135 cells / +39.5%)** under `dcf26_patch_join_full`, and **`528 / 1,478` (`35.7%`, +186 cells / +54.4%)** under `dcf26_patch_join_saw_full` — **all with `0` errors (`0.00%` false-safe)!**
3. **Honest Characterization of Remaining `Z_cav` & Diagnostic Local Linearization Gap:**
   On DCF-24 `dense` (`32` graphs, width `8–19`), diagnostic point linearization at the empirical BP fixed point (`diag_local_fp_unsound`, explicitly tagged `DIAGNOSTIC_UNSOUND_FOR_GLOBAL_PROOF`) yields median $\rho(M_{\text{NB}}(m^*)) = 0.0089$ (`< 1` on `29 / 32` dense graphs), whereas rigorous global-start interval-BP keeps `0 / 32` dense graphs certified (median box width `4.3491`, $\rho_{\text{cav}} = 6.24$). Why? High-degree strongly coupled dense graphs operate in a symmetry-broken multi-fixed-point regime where local attraction around one saturated lobe does not rule out antipodal fixed points. Globally, `diag_local_fp_unsound` suffers **`11` decision errors (`1.46%` false-safe, `9` confident mistakes, `max_err = 0.3230`)** across pooled real DCF and fails Cohort D's frustrated narrow locus (`1` error), confirming experimentally and in Lean why local linearization is unsound as a global proof.

---

## 2. Lean 4.34.1 Formal Core (`CavityBoxCert.lean`)

Verified deterministically by `formal_audit.py` against Lean `4.34.1` (`leanprover/lean4:v4.34.1`, pure `Init`, zero Mathlib):
- **Total theorems:** `33` (`16` explicitly axiom-audited via `#print axioms` in `formal_axioms.txt`)
- **Forbidden tokens (`sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `extern`, `import Mathlib`):** `0`
- **Observed axioms:** `Classical.choice`, `Quot.sound`, `propext` only (`3` theorems require zero axioms)
- **Source SHA-256:** `2676e349e2550811e7f129bb8d75acf454f50383480d6c695d4b617858a1bcd9`

| Group | Audited Theorems (`DCF26.CavityBoxCert.*`) | Mechanized Guarantee |
|---|---|---|
| Invariant-Box Inclusion & Contraction | `box_orbit_invariance`, `global_range_iter_encloses_all_fixed_points`, `box_weighted_one_step_contraction`, `box_weighted_iter_contraction`, `box_fixed_point_unique`, `global_fixed_point_unique_via_cavity_box`, `box_a_posteriori_fixed_point_bound`, `box_finite_step_error_bound`, `box_damped_operator_invariance_and_contraction` | If $F(B) \subseteq B$ and $F$ is weighted-contractive (`num < den`) restricted to $B$, every orbit starting in $B$ stays in $B$, converges geometrically with explicit Banach a posteriori & finite-step bounds $B(t)$, and has at most one fixed point in $B$ (upgraded to global uniqueness on $\mathbb{Z}^m$ when $B$ comes from global-start interval iteration from $\operatorname{Range}(F) \subseteq B_0$). Half-damped BP preserves both box invariance and contraction `(den + num)/(2*den) < 1`. |
| Monotone Refinement & Strict Separation | `monotone_refinement_safe_set_inclusion`, `cavity_box_strictly_stronger_than_global` | $B_{\text{cav}} \subseteq B_{\text{global}}$ and $M_{\text{cav}} \le M_{\text{global}}$ preserve every global `ContractionCert` with identical weights `w` (`U_global ⊆ U_cav`, `Z_cav ⊆ Z_global`). Explicit saturated operator `T_sat 10` admits **no** global `ContractionCert` yet admits an invariant global-enclosing cavity-box certificate with `M = 0`. |
| Negative Controls (Soundness Boundaries) | `non_invariant_box_breaks_orbit_and_contraction`, `local_invariant_box_without_global_enclosure_nonunique`, `bethe_unique_fp_threshold_flip_witness` | (1) Non-invariant box `F(B) ⊄ B` breaks orbit containment and causes exponential divergence (`|T^4(1) - 0| = 80`) despite `0`-Lipschitz contraction on $B$. (2) Local-only invariant 0-contractive box around `+6` on `T_sat 0` misses distinct fixed point `-6` (formalizing why `diag_local_fp_unsound` fails global proof). (3) Unique BP fixed point `188_394` vs exact `230_405` straddling `200_000` flips `bayesDecide` while exact SAW enclosure `[88_787, 828_992]` rejects certification. |
| Exact-Marginal Invariance & Patch Join | `exact_enclosure_decision_invariance`, `cavity_box_patch_join_zero_false_safe` | `p_lo ≤ p_exact ≤ p_hi` and `bayesDecide low hi p_lo = bayesDecide low hi p_hi` imply `bayesDecide low hi p_exact = bayesDecide low hi p_lo`; CHS-01 patch join `(U₁, 0) ⊔ (U₂, 0)` guarantees unconditionally zero false-safe routing with residual locus `Z₁ ∩ Z₂`. |

---

## 3. Exact Cavity-Box Jacobian & SAW Enclosure Construction (`cavity_box_cert.py`)

1. **Outward-Rounded Interval-BP Box (`BOX_SCALE = 1_000_000`):**
   For any strictly positive query component, unary factors enter as outward-padded external log-odds $\theta_v \in [\theta_v^{\text{lo}}, \theta_v^{\text{hi}}]$. Starting from exact finite factor table ranges $B^{(0)}_e = [\min_z \log(\psi_a(1,z)/\psi_a(0,z)) - \epsilon, \max_z \log(\psi_a(1,z)/\psi_a(0,z)) + \epsilon]$, we iterate monotone interval-BP up to `250` steps (exact 2-endpoint monotonicity for pairwise $k=2$; exact $2^{k-1}$-corner evaluation for $k \ge 3$ using coordinatewise monotonicity of every 1D fractional-linear slice), quantize strictly outward to integers `(L_int, U_int)`, and verify $F_{\text{int}}(B_{\text{int}}) \subseteq B_{\text{int}}$ (with exact 1-tick geometric widening if needed, falling back to $B^{(0)}_{\text{int}}$ if non-contractive).
2. **Exact Local Non-Backtracking Jacobian Upper Bound $M_{\text{NB}}(B_{\text{cav}})$:**
   - **Pairwise ($k = 2$):** Uses the exact unimodal derivative identity
     $$\left|\frac{\partial \Phi_{a \to v}}{\partial \eta}\right| = \frac{|a_{11}a_{00} - a_{10}a_{01}|}{(a_{11}a_{00} + a_{10}a_{01}) + 2\sqrt{a_{10}a_{00}a_{11}a_{01}}\,\cosh(\eta - \eta^*)}, \qquad \eta^* = \frac{1}{2}\log\frac{a_{10}a_{00}}{a_{11}a_{01}},$$
     whose exact supremum on $[\underline{\eta}, \overline{\eta}]$ is attained at $d = \operatorname{dist}(\eta^*, [\underline{\eta}, \overline{\eta}])$ (conservatively shrunk by `1e-8` before ceiling quantization onto `CERT_DEN = 1_000_000`).
   - **Higher-arity ($k \ge 3$):** Rewrites $\partial \Phi / \partial \eta_u = \sigma(\eta_u + r_1(\eta_z)) - \sigma(\eta_u + r_0(\eta_z))$, bounds the exact corner ranges of the coordinatewise-monotone slices $r_1(\eta_z), r_0(\eta_z)$, and takes the minimum of the sigmoid interval bound, unimodal $\Delta$-window bound, and global Mooij–Kappen bound.
   - Entrywise clamping $M_{\text{cav}} \le M_{\text{global}}$ in exact integers enforces monotone refinement unconditionally.
3. **Exact Weitz SAW-Tree Marginal Enclosure (`PROB_SCALE = 1_000_000`):**
   For strictly positive pairwise graphs (`|Q| ∈ {1, 2, 3}`), breadth-first Weitz (STOC 2006) Self-Avoiding Walk tree expansion (`max_nodes = 3500`, `max_edge_ops = 14000`, `max_depth = 16`) uses exact deterministic cycle-closing pins (width `0`) and exact global bounds at truncated frontier leaves, propagating monotone intervals bottom-up and combining multi-variable queries via the exact Bayes chain rule. Outward integer quantization yields `[p_lo_int, p_hi_int]` verified to enclose $p_{\text{sol}}$ with **`0 / 831` violations**.

---

## 4. Head-to-Head DCF-25 vs DCF-26 Results (`receipt.json`)

### 4.1 Pooled Real DCF Benchmark (`DCF-14 test + DCF-21 + DCF-24`: 783 verified graphs, 1,478 cells)

| Policy | Safe Cells | Escalation | Dec. Errs (Solver) | False-Safe (Solver) | Conf. Wrong | Max Err (Solver) | EU Regret (Solver) | Dec. Errs (Gen. Ref) | False-Safe (Gen. Ref) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_bp` | 1478 (100.0%) | 0.0% | 84 | 5.68% | 13 | 0.5616 | 0.0367 | 107 | 7.24% |
| `heuristic_conf_abstain` | 793 (53.7%) | 46.3% | 13 | 1.64% | 13 | 0.3230 | 0.0039 | 54 | 6.81% |
| `width_le_4` | 792 (53.6%) | 46.4% | 30 | 3.79% | 2 | 0.5000 | 0.0141 | 47 | 5.93% |
| `dcf25_global_nb_full` (DCF-25 baseline) | 342 (23.1%) | 76.9% | **0** | **0.00%** | **0** | 0.0106 | 0.0000 | **0** | **0.00%** |
| `dcf26_cav_nb_raw` ($\rho_{\text{cav}} < 1$ only) | 799 (54.1%) | 45.9% | 22 | 2.75% | 7 | 0.3773 | 0.0048 | 35 | 4.38% |
| `dcf26_cav_nb_readout` ($\rho_{\text{cav}} < 1 \land \text{readout}$, no $Z_{\text{bethe}}$) | 552 (37.3%) | 62.7% | 9 | 1.63% | 7 | 0.1546 | 0.0007 | 10 | 1.81% |
| **`dcf26_cav_exact_decision`** ($U_{\text{cav}} \cap U_{\text{readout}} \cap U_{\text{bethe}}$) | **476 (32.2%)** | **67.8%** | **0** | **0.00%** | **0** | **0.0385** | **0.0000** | **0** | **0.00%** |
| **`dcf26_patch_join_full`** ($U_{\text{DCF25}} \sqcup (U_{\text{cav}} \cap U_{\text{readout}} \cap U_{\text{bethe}})$) | **477 (32.3%)** | **67.7%** | **0** | **0.00%** | **0** | **0.0385** | **0.0000** | **0** | **0.00%** |
| **`dcf26_saw_readout_full`** ($U_{\text{readout}} \cap U_{\text{bethe}}$) | **527 (35.7%)** | **64.3%** | **0** | **0.00%** | **0** | **0.1617** | **0.0000** | **0** | **0.00%** |
| **`dcf26_patch_join_saw_full`** ($U_{\text{DCF25}} \sqcup (U_{\text{readout}} \cap U_{\text{bethe}})$) | **528 (35.7%)** | **64.3%** | **0** | **0.00%** | **0** | **0.1617** | **0.0000** | **0** | **0.00%** |
| `diag_local_fp_unsound` (`DIAGNOSTIC_UNSOUND_FOR_GLOBAL_PROOF`) | 753 (50.9%) | 49.1% | 11 | 1.46% | 9 | 0.3230 | 0.0028 | 12 | 1.59% |

### 4.2 Per-Cohort DCF-25 vs DCF-26 Comparison (vs Solver Exact)

| Cohort | Graphs / Cells | Width | `dcf25_global_nb_full` (Safe / FS% / MaxErr) | `dcf26_cav_nb_readout` (Safe / FS% / MaxErr) | **`dcf26_cav_exact_decision`** (Safe / FS% / MaxErr) | **`dcf26_patch_join_full`** (Safe / Gain / FS%) | **`dcf26_patch_join_saw_full`** (Safe / Gain / FS%) |
|---|---:|---:|---|---|---|---|---|
| **DCF-14 test** | 288 / 576 | 0–21 | 130 (22.6%) / **0.00%** / 0.0042 | 198 (34.4%) / 1.01% (2) / 0.1546 | **168 (29.2%)** / **0.00%** / 0.0231 | **168 (+38, +29.2%) / 0.00%** | **181 (+51, +39.2%) / 0.00%** |
| **DCF-21 gen.** | 407 / 814 | 0–21 | 212 (26.0%) / **0.00%** / 0.0106 | 326 (40.0%) / 1.84% (6) / 0.1321 | **286 (35.1%)** / **0.00%** / 0.0385 | **287 (+75, +35.4%) / 0.00%** | **321 (+109, +51.4%) / 0.00%** |
| **DCF-24 high-width** | 88 / 88 | 5–19 | **0 (0.0%)** / 0.00% / 0.0000 | 28 (31.8%) / 3.57% (1) / 0.0420 | **22 (25.0%)** / **0.00%** / **0.0132** | **22 (+22) / 0.00%** | **26 (+26) / 0.00%** |
| **Pooled Real DCF** | **783 / 1478** | **0–21** | **342 (23.1%)** / **0.00%** / 0.0106 | 552 (37.3%) / 1.63% (9) / 0.1546 | **476 (32.2%)** / **0.00%** / 0.0385 | **477 (+135, +39.5%) / 0.00%** | **528 (+186, +54.4%) / 0.00%** |
| **Cohort D** (DCF-25 match) | 36 / 72 | 2–9 | 48 (66.7%) / **0.00%** / 0.0414 | 48 (66.7%) / **0.00%** / 0.0414 | **48 (66.7%)** / **0.00%** / 0.0414 | **48 (+0) / 0.00%** | **67 (+19) / 0.00%** |
| **Cohort E** (sat. wide) | 12 / 24 | 7–8 | **0 (0.0%)** / 0.00% / 0.0000 | 24 (100.0%) / **0.00%** / 0.0000 | **24 (100.0%)** / **0.00%** / 0.0000 | **24 (+24) / 0.00%** | **24 (+24) / 0.00%** |

### 4.3 DCF-24 High-Width Characterization (`88` Wide Graphs, Width `5–19`)

| DCF-24 Family | Graphs | Width `[min, med, max]` | `ρ_global` `[min, med, max]` | `ρ_cav` `[min, med, max]` | Diag. `ρ_local(m*)` med (`<1` cnt) | Med. Box Width | DCF-25 Safe | Cav Raw / Readout | **Cav + Exact SAW** (`0.00%` FS) | **SAW + Readout** (`0.00%` FS) | Max Err (`Cav+SAW`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 32 | `[8, 13, 19]` | `[3.25, 6.24, 11.12]` | `[3.25, 6.24, 11.12]` | 0.0089 (`29/32`) | 4.3491 | 0 | 0 / 0 | **0 / 32** | **0 / 32** | 0.0000 |
| `grid` | 24 | `[10, 13, 17]` | `[1.22, 2.14, 2.53]` | `[0.29, 0.95, 2.52]` | 0.7386 (`20/24`) | 0.0020 | 0 | 13 / 11 | **7 / 24** | **9 / 24** | **0.0132** |
| `sparse` | 32 | `[5, 10, 16]` | `[1.20, 2.24, 2.63]` | `[0.05, 0.67, 2.62]` | 0.5505 (`31/32`) | 0.0000 | 0 | 22 / 17 | **15 / 32** | **17 / 32** | **0.0040** |
| **Total DCF-24** | **88** | **`[5, 12, 19]`** | **`[1.20, 2.47, 11.12]`** | **`[0.05, 1.88, 11.12]`** | **`80/88` `< 1`** | — | **0 / 88** | **35 / 28** | **22 / 88** | **26 / 88** | **0.0132** |

**Which DCF-24 wide graphs become certified vs remain in $Z$?**
- **Certified safe (`22 / 88` via `dcf26_cav_exact_decision`, widths `[5, 5, 6, 6, 8, 9, 10×6, 11×2, 12, 13×3, 15, 16×3]`):** Moderate-degree `grid` (`7/24`, up to `12×12` width `16`) and `sparse` (`15/32`, up to `n=128` width `16`) graphs where unary observations ($\theta_v = \pm 1.73$) saturate cavity messages away from $\eta^* = 0$, collapsing $B_{\text{cav}}$ to width $\le 10^{-5}$, driving $\rho_{\text{cav}}$ from `[1.20, 2.53]` down to `[0.05, 0.89]`, and keeping exact Weitz SAW enclosures strictly away from Bayes decision thresholds (`0` errors, `max_err = 0.0132`).
- **Caught by $Z_{\text{bethe}}$ (`6` of `28` `cav_readout` graphs):** `4` `grid` and `2` `sparse` instances where cavity-box BP uniquely converged, including the genuine Bethe loop-bias decision error `grid n=100 seed=487100` (`rho_cav = 0.9116`, `p_bp = 0.1884` vs `p_exact = 0.2304`, `saw_width = 0.3665` straddling `0.2000`).
- **Remaining in $Z_{\text{cav}}$ (`53 / 88` raw):** All `32 / 32` high-degree `dense` graphs (symmetry-broken multi-FP phase where degree `~8–14` swamps unary fields from a global start, keeping `avg_box_width = 4.35` despite local $\rho(M(m^*)) = 0.0089$) plus `11 / 24` `grid` and `10 / 32` `sparse` graphs with weaker unary coverage or frustrated loops where BP errors reach `0.2034` (`grid`) and `0.2950` (`sparse`).

### 4.4 Pooled Per-Family Separation (`783` Real Graphs, `1,478` Cells)

| Family | Graphs (Cells) | Width | `ρ_global` med | `ρ_cav` med | DCF-25 Safe Cells | Cav+Readout Cells | **Cav+Exact SAW Cells** | **SAW+Readout Cells** | Max Err (All) | Max Err (`Cav+SAW`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chain` | 66 (132) | 1–2 | 0.000 | 0.000 | 78 | 78 | **78** | **78** | 0.3773 | **0.0000** |
| `tree` | 66 (132) | 1–3 | 0.000 | 0.000 | 80 | 80 | **80** | **80** | 0.2738 | **0.0000** |
| `star` | 96 (192) | 1–3 | 0.000 | 0.000 | 114 | 114 | **114** | **114** | 0.1348 | **0.0000** |
| `weak_dense` | 52 (104) | 2–21 | 0.823 | 0.626 | 56 | 62 | **56** (`57` PJ) | **57** | 0.3271 | **0.0045** |
| `grid` | 78 (132) | 2–17 | 1.762 | **0.776** | 10 | 73 | **65** (`6.5×`) | **71** | 0.2678 | **0.0236** |
| `sparse` | 86 (140) | 2–16 | 2.176 | **0.727** | 2 | 65 | **57** (`28.5×`) | **73** | 0.4850 | **0.0385** |
| `dense` | 84 (136) | 2–21 | 5.134 | 5.134 | 0 | 10 | **10** | **13** | 0.2443 | **0.0064** |
| `ktree` | 96 (192) | 2–5 | 3.756 | 3.735 | 0 | 16 | **14** | **39** | 0.3140 | **0.0180** |
| `hyper` | 75 (150) | 0–21 | 5.525 | 3.279 | 2 | 54 | **2** (non-pairwise) | **2** | 0.5616 | **0.0000** |
| `xor_noiseless` | 84 (168) | 0–18 | 5.563 | 5.563 | 0 | 0 | **0** | **0** | 0.5000 | 0.0000 |

---

## 5. Adversarial Certificate Controls (`14 / 14` Rejected)

Every adversarial control is checked by the independent verifier `verify_cavity_box_certificate`:

| # | Control | Outcome | Exact Verifier Rejection Prefix |
|---:|---|---|---|
| 1 | `01_forged_non_invariant_box_shifted_up` ($F(B) \not\subseteq B$) | REJECTED | `box_not_invariant` |
| 2 | `02_forged_non_invariant_box_shifted_down` ($F(B) \not\subseteq B$) | REJECTED | `box_not_invariant` |
| 3 | `03_inverted_cavity_box_interval` (`L > U`) | REJECTED | `invalid_box_interval` |
| 4 | `04_local_ferromagnetic_lobe_missing_global_enclosure` (locally invariant lobe around `+m*`) | REJECTED | `box_not_globally_enclosing` |
| 5 | `05_understated_local_jacobian_entry` (`M_cav` lowered by 1) | REJECTED | `understated_local_coupling` |
| 6 | `06_point_linearization_substituted_for_box_sup` (`M(m*)` forged for `M(B_cav)`) | REJECTED | `understated_local_coupling` |
| 7 | `07_missing_nb_edge_in_local_matrix` | REJECTED | `missing_nb_edge` |
| 8 | `08_forged_contraction_bound_num` (`num` lowered by 1) | REJECTED | `row_contraction_violated` |
| 9 | `09_non_contractive_num_ge_den` (`num = den`) | REJECTED | `invalid_contraction_num` |
| 10 | `10_zero_collatz_wielandt_weight` (`w[0] = 0`) | REJECTED | `non_positive_weight` |
| 11 | `11_tampered_collatz_wielandt_weight` (perturbed `w[0]`) | REJECTED | `row_contraction_violated` |
| 12 | `12_forged_readout_coverage_claim` (uncovered chain parity) | REJECTED | `readout_uncovered` |
| 13 | `13_forged_narrowed_saw_marginal_enclosure` | REJECTED | `forged_marginal_enclosure` |
| 14 | `14_bethe_threshold_straddling_caught_on_dcf24_grid` (real `grid n=100 seed=487100`) | REJECTED | `bethe_margin_uncertified` |

---

## 6. Reproducibility & Verification Commands

```bash
python -m compileall -q research/dcf26_cavity_box_spectral
python -m unittest discover -s research/dcf26_cavity_box_spectral -p "test_*.py" -v
python research/dcf26_cavity_box_spectral/audit.py --check
python research/dcf26_cavity_box_spectral/formal_audit.py --check
python research/dcf26_cavity_box_spectral/manifest.py --check
```
