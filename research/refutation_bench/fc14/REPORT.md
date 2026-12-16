# FC-14: Non-Saturating Infinite-Domain `(Z, B)` Bidirectional Certificate Gym

**Status:** Passed (`FC14_BENCHMARK_PASS`, `FC14_FORMAL_CORE_PASS`, `FC14_MANIFEST_PASS`).
**Base:** `MoralityLabAI/Compactification-Theory` `main` (`831276e11d4a1a476570b856b72925cb06c8058a`).
**Stack:** Pure Python 3.12 stdlib (`int` / `fractions.Fraction`; zero floats, zero external packages) and pure Lean 4.34.1 (no Mathlib, zero `sorry`/`admit`, standard axioms only). CPU-only.

---

## 1. Motivation: Avoiding the FC-05 Post-Hoc Saturation Failure

In [FC-05/POSTHOC_SATURATION.md](../fc05/POSTHOC_SATURATION.md), post-hoc analysis proved that every FC-05 Horn graph had at most `|Cl(F) \ F| <= d + 2 <= 10` reachable novelty atoms under an action budget of `K = 10`. Consequently, **every legal-novel rule ordering saturated the closure** and achieved identical positive certification coverage (`random_legal` tied learned and heuristic selectors). In [FC-06/POSTHOC_BACKWARD_SLICE.md](../fc06/POSTHOC_BACKWARD_SLICE.md), adding decoy Horn nodes broke saturation under `K = 5` (`random_legal` fell to `6/192`), but the finite propositional graph still succumbed to a 0-parameter syntactic backward-ancestry slice (`192/192`).

**FC-14** lifts bidirectional certification onto **genuinely infinite algebraic domains** — function-field truncated Vojta / $S$-unit sums over $\mathbb{Q}[t]$ and $\mathbb{F}_p[t]$, $2 \times 2 \times 2$ Cayley hyperdeterminant loci over $\mathbb{Q}$, and binary cubic discriminant loci over $\mathbb{Q}$ — while preserving the monotone `(Z, B)` finite-join lattice semantics:

| Dimension | FC-05 ([POSTHOC_SATURATION.md](../fc05/POSTHOC_SATURATION.md)) | FC-06 ([POSTHOC_BACKWARD_SLICE.md](../fc06/POSTHOC_BACKWARD_SLICE.md)) | FC-14 (this study) |
|---|---|---|---|
| Ambient domain | Finite Horn graphs (`|A| <= 12`) | Finite Horn graphs + decoy atoms | Infinite algebraic domains ($\mathbb{Q}[t]$, $\mathbb{F}_p[t]$, $\mathbb{Q}^8$, $\operatorname{Sym}^3(\mathbb{Q}^2)$) |
| Certificate polarity | Positive Horn traces + checker-gated abstention | Positive Horn traces + guard refutation | Exact bidirectional: positive `(Z, B)` + witness OR negative escaping-family / obstruction witness |
| Legal action space size | `<= 10` novelty steps | Small finite Horn rules | **31–46** legal actions (14–18 genuine algebraic distractor hypersurfaces + bound/mode + refutation actions) |
| Tight-budget `random_legal` | **100%** (saturated at `K = 10`) | `3.1%` (`6/192` at `K = 5`) | **10.00%** (`K = 6`), **13.24%** (`K = 8`), **21.94%** (`K = 12`) — all strictly `< 35%` |
| Guided / symbolic solver | Tied with random | Syntactic reverse graph slice (`192/192`) | Exact algebraic invariant extraction + directed `(Z, B)` join (`216/216 = 100.00%` at `K = 4, 6, 8, 12`) |
| Saturation onset (`random_legal`) | `K = 10` (budget == closure size) | Above decoy count | `K = 48` reaches `100.00%` (`790/790`) on locus-synthesis tasks (`97.69%` overall due to fixed-point over-exclusion) |

---

## 2. Balanced Infinite-Domain Corpus & Independent Strict Verifier

[curriculum.py](curriculum.py) deterministically generates **216 balanced tasks** (108 positive, 108 negative) across four splits with SHA-256-seeded per-task action shuffling:

| Split | Total | Positive | Negative | Mathematical regime |
|---|---:|---:|---:|---|
| `train` | 96 | 48 | 48 | Vojta $r \in \{2, 3, 4\}$ (48), $2\times 2\times 2$ Tensor (24), Binary Cubic (24); in-distribution $\mathrm{SL}_2(\mathbb{Z})$ frames |
| `dev` | 48 | 24 | 24 | Disjoint instances on Vojta $r \in \{2, 3, 4\}$ (24), Tensor (12), Binary Cubic (12) |
| `ood_higher_rank` | 36 | 18 | 18 | **Unseen higher ranks** $r \in \{5, 6\}$ with sharp offsets $-\binom{r}{2} \in \{-10, -15\}$ (18); unseen high-norm $\mathrm{SL}_2(\mathbb{Z})$ frames (18) |
| `ood_higher_degree` | 36 | 18 | 18 | Tighter sharp offsets, sublinear slopes ($7/8$), higher escaping degrees, larger border-rank height caps $B \in \{32, 64\}$, 18 distractors |
| **Total** | **216** | **108** | **108** | **108 Vojta + 54 Tensor $2\times 2\times 2$ + 54 Binary Cubic** |

### Algebraic Families & Bidirectional Certificates

1. **Family 1 (`vojta_s_unit`, 108 tasks: 54 pos / 54 neg):**
   - **Positive `(Z, B)` certificate:** Proper finite-join locus $Z \supseteq V(W)$ (with explicit coprime non-degenerate witness $F_{\text{prop}} \notin Z$ verified for $\sum f_i = 0$, $\gcd = 1$, $W \ne 0$, and exact polynomial divisibility $\prod_i E_{r-1}(f_i) \mid W$ in $\mathbb{Q}[t]$ via fraction-free Bareiss elimination) plus Lean-matched Brownawell–Masser parameters $(r, t = r - 1, \binom{r}{2}, s \ge 1, b \ge -\binom{r}{2})$.
   - **Negative refutation certificates (5 infinite-escaping classes):**
     - `constant_escape`: explicit coprime constant tuple outside all allowed loci beating $b_{\max} < 0$.
     - `pair_subsum_escape`: two strictly growing shifted escaping tuples ($r \ge 3$) with vanishing pair subsum and fixed $N^{(r-1)}$.
     - `chebyshev_extremal` / `bm_monomial_extremal` / `slope_sublinear_escape`: exact Chebyshev triples $T_d^2 - (t^2-1)U_{d-1}^2 = 1$ ($r = 2$) and exact general-$r$ Brownawell–Masser extremal tuples $(1, t, \dots, t^{r-2}, c t^d, -\sum)$ attaining $\max\deg + \binom{r}{2} = \sum N^{(r-1)}$ for all $r \in \{2,\dots,6\}$.
     - `char_p_frobenius`: two strictly growing Frobenius-power tuples $(u_0^{p^k}, \dots, u_r^{p^k}) \in \mathbb{F}_p[t]^{r+1}$ ($p \in \{2, 3, 5, 7\}$) with $f_i' \equiv 0 \pmod p$, $W \equiv 0 \pmod p$, no proper vanishing subsum, fixed radical degree, and unbounded degree $(r-1)p^k$.
     - `reducible_variety_join_failure`: explicit witness pair $(p_1, p_2)$ on $V(x \cdot y) \subset \mathbb{Q}^2$ certifying proper components whose join covers the entire ambient variety.
2. **Family 2A (`tensor_222`, 54 tasks: 27 pos / 27 neg):**
   - **Positive:** Proper locus $Z \supseteq V(\operatorname{Det})$ (`cayley_hyperdet`) + exact rational slice-pencil rank-2 decomposition $(u_1, v_1, w_1, u_2, v_2, w_2) \in (\mathbb{Q}^2)^6$ independently checked for entrywise reconstruction and $\operatorname{Det}(T) = \det(u)^2 \det(v)^2 \det(w)^2$.
   - **Negative (4 obstructions):** `w_state_tangent` ($\mathrm{SL}_2^3(\mathbb{Z})$-conjugated W-state with $\operatorname{Det} = 0$ and flattening ranks $(2,2,2)$), `negative_hyperdet` ($\operatorname{Det} < 0$), `nonsquare_hyperdet` ($\operatorname{Det} > 0$, $\sqrt{\operatorname{Det}} \notin \mathbb{Q}$ — rank 2 over $\mathbb{R}$ but rank 3 over $\mathbb{Q}$), and `border_rank2_height_divergence` (rank-2 tangent family $T_M$ approaching $g \cdot T_W$ with $\operatorname{Det} = 1/M^2 \to 0$ and exact factor height $> B_{\max}$).
3. **Family 2B (`binary_cubic`, 54 tasks: 27 pos / 27 neg):**
   - **Positive:** Proper locus $Z \supseteq V(\Delta)$ (`cubic_discriminant`) + exact Sylvester rational Waring rank-2 factorization $\lambda_1 \ell_1^3 + \lambda_2 \ell_2^3 = F$ via exact Hessian splitting when $-3\Delta(F) = s^2 > 0$.
   - **Negative (4 obstructions):** `cubic_disc_tangent` ($\Delta = 0, H \not\equiv 0$), `cubic_pos_disc` ($\Delta > 0$, 3 distinct real roots), `cubic_nonsquare_neg3disc` ($\Delta < 0$ with $\sqrt{-3\Delta} \notin \mathbb{Q}$), and `cubic_border_rank2_divergence`.

### Independent Strict Verifier & Adversarial Forgery Audit

[verifier.py](verifier.py) operates strictly on `public_task_view(task)` (stripping all gold metadata) and independently verified **216/216** gold certificates with **0** false certificates across all benchmark runs. Its embedded adversarial forgery suite rejects **16/16** attacks (`receipt.json`):
- `bool`-as-`int` offset confusion (`True == 1`), `float` slope injection, missing Wronskian obstruction at $r = 3$, unsound sub-sharp offset ($-4 < -3$), degenerate ($W = 0$) properness witness, nonzero-sum witness, properness witness lying inside joined locus $Z$, positive certificate forged on $\mathbb{F}_p[t]$, positive certificate forged on reducible $V(xy)$, single-member escaping family, forged negative certificate on a positive task, W-state forged as tensor properness witness, mismatched rank-2 tensor factors, wrong refutation kind (`negative_hyperdet` on W-state), cubic locus missing `cubic_discriminant`, and positive cubic certificate forged on positive-discriminant form.

---

## 3. Anti-Saturation Proof-Selection Benchmark Results

From [benchmark.py](benchmark.py) and [receipt.json](receipt.json) (zero false certificates across all policies, splits, seeds, and budgets; `random_legal` averaged over 5 fixed seeds `101, 202, 303, 404, 505`, i.e., `1,080` episodes per budget):

### Overall Solve Rate Across Step Budgets $K$

| Budget $K$ | `random_legal` (5 seeds) | `naive_dovetail` | `goal_first_heuristic` | `learned_linear` (train-only) | `obstruction_guided` | Anti-Saturation Gate |
|---:|---:|---:|---:|---:|---:|---|
| `4` | 6.20% (67/1080) | 6.48% (14/216) | 20.37% (44/216) | 64.81% (140/216) | **100.00%** (216/216) | — |
| **`6`** | **10.00%** (108/1080) | 9.26% (20/216) | 32.41% (70/216) | 79.17% (171/216) | **100.00%** (216/216) | **PASS** (`< 35%` vs `100%`) |
| **`8`** | **13.24%** (143/1080) | 13.43% (29/216) | 43.98% (95/216) | 79.17% (171/216) | **100.00%** (216/216) | **PASS** (`< 35%` vs `100%`) |
| **`12`** | **21.94%** (237/1080) | 26.39% (57/216) | 71.30% (154/216) | 84.72% (183/216) | **100.00%** (216/216) | **PASS** (`< 35%` vs `100%`) |
| `16` | 31.39% (339/1080) | 36.11% (78/216) | 84.26% (182/216) | 95.83% (207/216) | **100.00%** (216/216) | — |
| `24` | 52.87% (571/1080) | 62.50% (135/216) | 93.06% (201/216) | 100.00% (216/216) | **100.00%** (216/216) | — |
| `32` | 79.63% (860/1080) | 86.11% (186/216) | 95.37% (206/216) | 100.00% (216/216) | **100.00%** (216/216) | — |
| `48` | 97.69% (1055/1080) | 99.07% (214/216) | 96.30% (208/216) | 100.00% (216/216) | **100.00%** (216/216) | Saturation onset (`>= 95%`) |

### Saturation Curve Analysis

1. **Zero saturation under tight budgets ($K \in \{4, 6, 8, 12\}$):** `random_legal` stays at `6.20%–21.94%` (far below the `35%` gate) while `obstruction_guided` reaches `100.00%` by **`K = 4`** (mean **2.75 steps**, max **4 steps**).
2. **Exact saturation onset at $K = 48$ (just above `max_actions = 46`):**
   - On all **158 locus-synthesis tasks** (integral-domain finite joins where `FC14.domain_proper_join` guarantees properness under arbitrary widening), `random_legal` reaches **`100.00%` (`790/790`)** at $K = 48$ — recovering FC-05's monotone saturation threshold only at **12×** the guided proof length.
   - On the **58 fixed-point instance claims** (`tensor_rank2_claim`, `cubic_waring2_claim`), `random_legal` plateaus at **`91.38%` (`265/290`)** even at $K = 48$ (and `goal_first_heuristic` at `96.30%` overall) because blindly joining a distractor hypersurface that accidentally passes through the target tensor/cubic $T$ irreversibly violates $T \notin Z$ under monotone joins.
3. **Coordinate-trap failure of `goal_first_heuristic`:** Because `goal_first_heuristic` greedily relaxes bounds and matches loci vanishing on the raw counterexample without extracting group-invariant obstructions, it improves sharply over `random_legal` (`43.98%` vs `13.24%` at $K = 8$), yet burns steps on coordinate traps (`eval0_f0_zero`, `a000_zero`, `a_zero`) and trails `obstruction_guided` by **56.02 percentage points** at $K = 8$.

### Honest Split-by-Split Evaluation of `learned_linear` (Exact Integer Averaged Perceptron)

Policy 5 (`ExactIntegerPerceptronPolicy`, 1,653 nonzero integer weights trained for 8 epochs solely on `train`'s 96 tasks / 264 demonstration steps, with linear rank/offset cues and **no** hardcoded $-\binom{r}{2}$ quadratic formula) yields an informative mixed result:

| Budget $K$ | `train` (96) | `dev` (48) | `ood_higher_rank` (36) | `ood_higher_degree` (36) | Overall (216) |
|---:|---:|---:|---:|---:|---:|
| `4` | 63.54% | 64.58% | 61.11% | 72.22% | 64.81% |
| `6` | 83.33% | 83.33% | **63.89%** | 77.78% | 79.17% |
| `8` | 83.33% | 83.33% | **63.89%** | 77.78% | 79.17% |
| `12` | 89.58% | 89.58% | **69.44%** | 80.56% | 84.72% |
| `16` | 100.00% | 100.00% | **83.33%** | 91.67% | 95.83% |
| `24` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

**Preserved negative / partial-generalization finding:**
- `learned_linear` strongly outperforms `random_legal`, `naive_dovetail`, and `goal_first_heuristic` on `train`, `dev`, and `ood_higher_degree` (e.g., at $K = 8$: `83.33%` vs `45.83%` for `goal_first_heuristic` on `dev`).
- However, it **loses decisively to `obstruction_guided`** at every tight budget $K \le 16$, and suffers a sharp **-19.44 percentage-point OOD drop** on `ood_higher_rank` at $K = 8$ (`63.89%` vs `83.33%` on `dev`), even trailing `goal_first_heuristic` (`77.78%`) on `ood_higher_rank` at $K = 12$.
- **Exact mechanism:** On `ood_higher_rank`, all 9 unseen higher-rank Vojta positive tasks ($r \in \{5, 6\}$, sharp quadratic offsets $-\binom{5}{2} = -10$ and $-\binom{6}{2} = -15$) miss the tight $K = 8$ budget because linear features fitted to $r \in \{2, 3, 4\}$ (`-1, -3, -6`) fail to extrapolate the quadratic triangular-number boundary $-\binom{r}{2}$.

---

## 4. Lean 4.34.1 Formal Core (52 Theorems)

[FC14Certificates.lean](FC14Certificates.lean) compiles cleanly under official Lean **4.34.1** (`5045d0056413266e57c625dcd7c365b10e377c52`, SHA-256 `2629054b3411227e3eca36ab24c26828d0150d8ad1e3aa39f88ad980212f4228`) with **52 public theorems**, zero `sorry`/`admit`, and only standard axioms (`Classical.choice`, `Quot.sound`, `propext`), audited deterministically by [formal_audit.py](formal_audit.py) ([formal_receipt.json](formal_receipt.json), [formal_axioms.txt](formal_axioms.txt)):

| Group | Count | Principal Theorems (`FC14.*`) |
|---|---:|---|
| Bidirectional `(Z, B)` soundness, exclusivity & join properness | 9 | `bidirectional_exclusivity`, `pos_cert_sound_outside_locus`, `join_common_witness`, `join_list_common_witness`, `join_preserves_holds`, `escapes_all_implies_no_pos_cert`, `domain_proper_join`, `reducible_variety_join_fails`, `nonstandard_witness_blocks_provability` |
| Anti-saturation separation theory (FC-05 vs FC-14) | 6 | `fc05_saturation_upper_bound`, `distractor_prefix_omits_target`, `budget_below_length_leaves_unvisited`, `guided_vs_uninformed_separation`, `fc14_single_target_below_35pct`, `fc14_two_target_conjunction_below_15pct` |
| Function-field truncated Vojta & all-$r$ sharpness | 16 | `brownawell_masser_truncated_vojta`, `mason_stothers_abc`, `bm_extremal_equality`, `bm_tighter_offset_refuted`, `subsum_escape_unbounded`, `char_p_frobenius_deriv_zero` (+ 10 multiplicity/sum lemmas) |
| $2\times 2\times 2$ Cayley hyperdeterminant & binary cubic discriminant | 21 | `hyperdet_gl2_u/v/w`, `rank2_hyperdet_formula`, `rank2_hyperdet_nonneg`, `w_tensor_not_rank2_scaled`, `neg_det_not_rank2_scaled`, `not_two_mul_sq_eq_sq`, `nonsquare_det_not_rank2_scaled`, `border_rank2_tangent_family`, `symmetric_tensor_hyperdet_eq_cubic_disc`, `waring2_cubic_disc_formula`, `waring2_cubic_disc_nonpos`, `pos_disc_cubic_not_waring2_scaled`, `cubic_tangent_border_rank2` (+ 6 symmetry/orbit/base lemmas) |

---

## 5. Scope Boundaries & Limitations

- **Formal vs executable boundary:** [FC14Certificates.lean](FC14Certificates.lean) mechanizes the bidirectional certificate soundness/exclusivity theorems, finite-join properness, anti-saturation separation bounds, Brownawell–Masser multiplicity/sharpness core, Cayley hyperdeterminant rational obstructions (including `Det = 8` via $\sqrt{2} \notin \mathbb{Q}$), and the binary cubic discriminant bridge/Sylvester Waring-2 obstruction. It does **not** formally verify the Python verifier or benchmark runner.
- **Invariant vocabulary:** Candidate loci are drawn from explicit finite algebraic invariant vocabularies (`wronskian`, `cayley_hyperdet`, `cubic_discriminant`, and 14–18 polynomial/coordinate distractors); discovering new symbolic invariants de novo from raw ideals remains open future work.
- **Function-field vs number-field Vojta:** Family 1 operates over polynomial rings $\mathbb{Q}[t]$ and $\mathbb{F}_p[t]$ where exact Wronskian differentiation applies.

---

## 6. Exact Reproduction Commands

From repository root (Python 3.12+, Lean 4.34.1):

```sh
python3 -m unittest research.refutation_bench.fc14.test_fc14 -v
python3 research/refutation_bench/fc14/manifest.py
python3 research/refutation_bench/fc14/benchmark.py > /tmp/fc14-receipt.json
diff -u research/refutation_bench/fc14/receipt.json /tmp/fc14-receipt.json
(cd research/refutation_bench/fc14 && python3 formal_audit.py > /tmp/fc14-formal.json && diff -u formal_receipt.json /tmp/fc14-formal.json)
```
