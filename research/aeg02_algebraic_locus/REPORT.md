# AEG-02: Algebraic Exceptional-Locus Exact Verifier Workload for Authorized Exact Gym

**Status:** Passed (`AEG02_EXACT_AUDIT_PASS`, `AEG02_FORMAL_CORE_PASS`, `AEG02_MANIFEST_PASS`).
**Base:** `MoralityLabAI/Compactification-Theory` `main` (`831276e11d4a1a476570b856b72925cb06c8058a`). CPU-only; pure Python 3.12 standard library (`int` and `fractions.Fraction`, zero floating point in verification) and pure Lean 4.34.1 (no Mathlib, zero external packages, zero GPU/QPU).

AEG-02 extends `AEG-01` (`research/authorized_exact_gym/`, preserved untouched) from finite signed integer-trace verification to a genuinely **algebraic/symbolic `(Z, B)` two-tier authorization workload**: an untrusted solver proposes compact algebraic witnesses (or abstains / routes to a trusted fallback), and an **independent exact verifier** checks every witness from scratch under deterministic scalar operation metering.

---

## 1. Two-Tier Algebraic Authorization Architecture

- **Public/referee separation & one-step Gym API ([algebraic_gym.py](algebraic_gym.py)):** Mirrors AEG-01's canonical JSON serialization (`sort_keys=True`, ASCII, `allow_nan=False`), strict JSON parsing (rejecting duplicate keys, `NaN`, and `Infinity`), atomic first-write (`_write_new`), and `AuthorizedExactAlgebraicGym(public, referee)` (`reset()` deep-copies public observations; `step()` grades actions without leaking referee labels).
- **Three strictly disjoint deterministic splits (144 tasks total):** `train` (48), `development` (48), and `heldout_scale` (48), with zero `instance_sha256` overlap across splits and exact 24/24 family balance and 12/12 verdict balance in every split:
  1. **Task Family 1 (`vojta_wronskian`, 72 tasks):** Coprime zero-sum polynomial tuples $(f_0, \dots, f_r) \in \mathbb{Z}[t]^{r+1}$ ($r \in \{2, 3, 4\}$, degrees up to 24):
     - `OUTSIDE_Z` (36 tasks: 12 sharp Chebyshev extremals $d = 1\dots 12$, 12 shifted-power tuples, 12 mixed-multiplicity tuples): Bézout coprimality $\sum_{i=0}^r b_i f_i = 1$, certified excess-factor GCD chains $E_{r-1}(f_i)$ (`g*q = g_prev`, `g*p = g_prev'`, `u*q + v*p = 1`), exact quotient-multiplication check $\bigl(\prod_{i=0}^r E_{r-1}(f_i)\bigr) \cdot Q = W(f_0, \dots, f_{r-1}) \neq 0$, and exact Brownawell–Masser bound $d_k + \binom{r}{2} \le \sum_{i=0}^r N^{(r-1)}(f_i)$.
     - `ON_EXCEPTIONAL_LOCUS` (36 tasks: 9 constant tuples, 9 pair-subsum tuples, 9 split-Chebyshev non-subsum tuples where no proper subsum vanishes yet $W \equiv 0$, 9 general $\mathbb{Q}$-linear dependencies): Bézout coprimality $\sum b_i f_i = 1$ plus nonzero rational dependence vector $c \in \mathbb{Q}^r \setminus \{0\}$ satisfying $\sum_{i=0}^{r-1} c_i f_i = 0$ (which algebraically forces $W(f_0, \dots, f_{r-1}) \equiv 0$ without computing the $r\times r$ determinant).
  2. **Task Family 2 (`cayley_tensor`, 72 tasks):** Integer $2\times 2\times 2$ tensors $T \in \mathbb{Z}^8$:
     - `RANK2_OVER_Q` (36 tasks: 12 generic $\alpha \neq 0$, 9 singular front-slice $\alpha = 0, \gamma \neq 0$, 6 double-singular-slice $\alpha = \gamma = 0$, 9 border-rank-2 tangent-curve tensors $T_M = (M e_0 + e_1)^{\otimes 3} - (M e_0)^{\otimes 3}$ up to $M = 1024$): explicit rational factors $(u_1, v_1, w_1, u_2, v_2, w_2)$ reconstructing $T$ identically and verifying Cayley's identity $\operatorname{Det}(T) = \det(u)^2 \det(v)^2 \det(w)^2$.
     - `OBSTRUCTED_OVER_Q` (36 tasks: 12 `ON_VDET_RANK3_FLATTENINGS` with $\operatorname{Det}(T) = 0$ and 3 nonzero $2\times 2$ flattening minors, 12 `NEGATIVE_HYPERDET` with $\operatorname{Det}(T) < 0$, 12 `NONSQUARE_POSITIVE_HYPERDET` with exact integer bracket $s \ge 0,\; s^2 < \operatorname{Det}(T) < (s+1)^2$).

---

## 2. Exact Authorization Economics: Verifier vs. From-Scratch Recomputation

Every exact scalar integer and rational operation in [verifier.py](verifier.py) is metered identically across the verifier and the leanest honest from-scratch baseline (`recompute_instance_naive`, which avoids extracting unnecessary Bézout cofactors). All deterministic counts are recorded in [receipt.json](receipt.json).

### 2.1 Policy Comparison across All 144 Tasks

| Policy | Correct | Soundness Violations | Effective Ops (`train` / `dev` / `heldout_scale` / total) | Naive Ops (total) | Naive / Effective Ops |
|---|---:|---:|---:|---:|---:|
| `always_abstain` | 0 / 144 | 0 | `0` / `0` / `0` / `0` | 138,008 | — |
| `trusted_fallback` | 144 / 144 | 0 | `12,855` / `38,980` / `86,173` / `138,008` | 138,008 | `1.0000x` |
| `exact_certified` | 144 / 144 | 0 | `11,150` / `31,772` / `64,072` / `106,994` | 138,008 | **`1.2899x`** |
| `selective_router` | 144 / 144 | 0 | `10,512` / `30,379` / `61,598` / `102,489` | 138,008 | **`1.3466x`** |

By routing regimes where checking does not beat recomputation (`OUTSIDE_Z` with $r \ge 3$ and `NEGATIVE_HYPERDET`) to trusted fallback while verifying witnesses everywhere checking wins, `selective_router` outperforms both `trusted_fallback` (`1.3466x`, scaling from `1.2229x` on `train` to `1.3990x` on `heldout_scale`) and `exact_certified` (`102,489` vs `106,994` ops) with zero soundness violations.

### 2.2 Per-Family & Subtype Op-Count Ratios + Host Wall-Time Diagnostics

Host wall-time ratios below come from a 5-repeat median diagnostic (`python -m research.aeg02_algebraic_locus.algebraic_gym benchmark --repeats 5`, Python 3.12.10, CPU-only) and are intentionally kept outside deterministic [receipt.json](receipt.json).

| Family / Verdict / Subtype | $n$ | Verifier Ops | Naive Ops | Op Ratio (`naive / ver`) | Beats / Ties / Slower | Wall-Time Ratio (`naive / ver`, diagnostic) |
|---|---:|---:|---:|---:|---:|---:|
| `vojta_wronskian :: ON_EXCEPTIONAL_LOCUS` | 36 | 2,687 | 35,865 | **`13.3476x`** (`6.38x` -> `15.75x`) | 27 / 2 / 7 | **`2.5785x`** (`2.24x`–`3.29x`) |
| `vojta_wronskian :: OUTSIDE_Z :: chebyshev_r2` | 12 | 8,565 | 10,047 | **`1.1730x`** (`1.13x` -> `1.18x`) | 12 / 0 / 0 | **`1.2006x`** |
| `vojta_wronskian :: OUTSIDE_Z :: mixed_mult` | 12 | 46,920 | 44,500 | `0.9484x` (isolated `q_div/q_mul = 1.0325x`) | 0 / 0 / 12 | `0.7213x` |
| `vojta_wronskian :: OUTSIDE_Z :: shifted_power_r3_4` | 12 | 44,718 | 42,070 | `0.9408x` (isolated `q_div/q_mul = 1.0332x`) | 0 / 0 / 12 | `0.8101x` |
| `cayley_tensor :: RANK2_OVER_Q` | 36 | 2,772 | 3,936 | **`1.4199x`** (`1.37x` -> `1.47x`) | 36 / 0 / 0 | `0.8899x` |
| `cayley_tensor :: OBSTRUCTED_OVER_Q :: nonsquare_det` | 12 | 432 | 564 | **`1.3056x`** (`1.17x` -> `1.42x`) | 12 / 0 / 0 | `0.8798x` |
| `cayley_tensor :: OBSTRUCTED_OVER_Q :: vdet_rank3` | 12 | 504 | 630 | **`1.2500x`** | 5 / 7 / 0 | `0.9190x` |
| `cayley_tensor :: OBSTRUCTED_OVER_Q :: negative_det` | 12 | 396 | 396 | `1.0000x` | 0 / 12 / 0 | `0.6812x` |

**Honest regime boundary analysis (negative & mixed regimes preserved):**
1. **Both ops and wall time win decisively** on `ON_EXCEPTIONAL_LOCUS` (**`13.35x` ops**, **`2.58x` wall time**, because verifying $\sum_{i<r} c_i f_i = 0$ skips both the $r\times r$ polynomial Wronskian determinant and rational RREF; the only 7 slower + 2 tied instances are the 9 trivial degree-0 constant tuples taking 2–9 ops) and on `chebyshev_r2` (**`1.17x` ops**, **`1.20x` wall time**).
2. **Exact ops win cleanly, while Python string-parsing & `Fraction` overhead offsets microsecond wall time** on $2\times 2\times 2$ tensors: `RANK2_OVER_Q` (**`1.42x` ops**, 36/36 wins, avoiding Newton `isqrt`, quadratic slice-pencil solving, rank-1 factoring, and matrix inversion) and `nonsquare_det` (**`1.31x` ops**, 12/12 wins, replacing big-int Newton `isqrt` with two multiplications $s^2 < D < (s+1)^2$) each take only ~5–200 µs per tensor in Python, so strict canonical regex parsing of witness strings dominates raw wall time.
3. **Checking does not beat recomputation** on `negative_det` (`1.00x` ops — checking `Det(T) < 0` requires computing `Det(T)`) and on $r \ge 3$ `OUTSIDE_Z` tuples (`0.94x–0.95x` ops, `0.72x–0.81x` wall time): although isolated quotient multiplication $\prod E_i \cdot Q = W$ beats polynomial division (`1.033x` ops, zero divisions), certifying the squarefree trailing term $f_r = -\sum_{i<r} f_i$ via dense Bézout cofactors $u f_r + v f_r' = 1$ incurs rational coefficient swell relative to plain Euclidean `gcd(f_r, f_r')`.

---

## 3. Adversarial Forgery Suite (21 / 21 Rejected, 0 False Acceptances)

Every adversarial control in `run_adversarial_forgery_suite()` is rejected fail-closed (`21/21` rejected, `0` false acceptances in [receipt.json](receipt.json)):

1. Perturbed quotient $Q$ in `OUTSIDE_Z` (`prod(E_i)*Q != W`)
2. Zero quotient $Q = []$ in `OUTSIDE_Z`
3. Forged trivial excess factor $E_i = [1]$ when $\deg E_i > 0$
4. Non-coprime polynomial tuple (common factor $t - 1$) with forged Bézout witness
5. Nonzero-sum polynomial tuple ($\sum f_i \neq 0$)
6. Perturbed linear dependence vector ($\sum_{i<r} c_i f_i \neq 0$)
7. All-zero dependence vector $c = \mathbf{0}$
8. Wrong verdict label: `ON_EXCEPTIONAL_LOCUS` on an `OUTSIDE_Z` tuple ($W \neq 0$)
9. Wrong verdict label: `OUTSIDE_Z` on an `ON_EXCEPTIONAL_LOCUS` tuple ($W \equiv 0$)
10. Forged reported Brownawell–Masser `max_degree`
11. Perturbed rank-2 factor vector $u_1$ (reconstruction mismatch)
12. Perturbed `det_product` on valid rank-2 factors
13. Forged non-square bracket $s - 1$ too small ($(s+1)^2 \le D$)
14. Forged non-square bracket on an actual square $\operatorname{Det}(\text{GHZ}) = 1$ ($s^2 < D$ fails)
15. Negative non-square bracket $s = -1$
16. Forged $V(\operatorname{Det})$ minor witness citing a vanishing minor on a rank-1 tensor
17. Wrong verdict label: `NEGATIVE_HYPERDET` on a positive-$\operatorname{Det}$ tensor
18. Type confusion: Python `bool` (`True`) injected in integer tensor entries
19. Type confusion: Python `float` injected in witness integer field
20. Noncanonical unreduced rational string (`"2/4"`)
21. Cross-case action replay rejected by `grade()` (`case_id` / `public_sha256` mismatch)

---

## 4. Lean 4.34.1 Formal Core (45 Theorems)

[AEG02Algebraic.lean](AEG02Algebraic.lean) compiles cleanly under official Lean **4.34.1** (`5045d0056413266e57c625dcd7c365b10e377c52`, SHA-256 `0cf06ad438865565f521464f3b85ab34ab21562730c51612f36c04525f8b43ba`) with **45 theorems**, zero `sorry`/`admit`, and only standard Lean axioms (`Classical.choice`, `Quot.sound`, `propext`), audited deterministically by [formal_audit.py](formal_audit.py) ([formal_receipt.json](formal_receipt.json), [formal_axioms.txt](formal_axioms.txt)).

| Group | Count | Principal Theorems (`AEG02.*`) |
|---|---:|---|
| Non-square bracket & $\mathbb{Z} \subset \mathbb{Q}$ square integrality | 9 | `nonsquare_bracket_sound`, `nat_coprime_sq_dvd_one`, `nat_rat_sq_is_nat_sq`, `int_rat_sq_is_int_sq`, `nonsquare_bracket_blocks_rat_sq` (+ 4 monotonicity/positivity lemmas) |
| Cayley hyperdeterminant, all-6-minor obstructions & `RANK2_OVER_Q` exclusivity | 20 | `hyperdet_gl2_u/v/w`, `hyperdet_scale`, `rank2_hyperdet_formula`, `rank2_all_minorU/V/W_zero`, `rank2_over_q_hyperdet_is_int_sq`, `obstructed_neg_det_sound`, `obstructed_nonsquare_sound`, `obstructed_vdet_minors_sound`, `tensor_verdicts_mutually_exclusive` (+ 7 base/scaling lemmas) |
| Quotient divisibility, Bézout GCD, Wronskian dependence & exclusivity | 15 | `quotient_mul_divides`, `quotient_mul_nonzero_factors`, `quotient_mul_unique`, `bezout_coprime_sound`, `bezout_list_coprime_sound`, `gcd_certificate_sound`, `linear_dep_implies_wronskian2_zero`, `linear_dep_implies_wronskian3_zero`, `vojta_verdicts_exclusive_r2/r3` (+ 5 ring lemmas) |
| Generic two-tier AEG authorization gate | 1 | `two_tier_authorization_sound` |

**Scope boundary (explicit in [formal_receipt.json](formal_receipt.json)):** `AEG02Algebraic.lean` mechanizes the mathematical soundness and mutual exclusivity of the exact algebraic certificates and the abstract two-tier authorization gate; it does not formally verify the Python 3.12 runtime or `verifier.py` source text itself.

---

## 5. Exact Reproduction Commands

From the repository root (Python 3.12 stdlib only for AEG-02; Lean 4.34.1 for formal audit):

```sh
python -m unittest research.aeg02_algebraic_locus.test_aeg02 -v
python -O -m unittest research.aeg02_algebraic_locus.test_aeg02 -v
python research/aeg02_algebraic_locus/manifest.py
python -m research.aeg02_algebraic_locus.algebraic_gym audit > /tmp/aeg02-receipt.json && diff -u research/aeg02_algebraic_locus/receipt.json /tmp/aeg02-receipt.json
python research/aeg02_algebraic_locus/formal_audit.py > /tmp/aeg02-formal.json && diff -u research/aeg02_algebraic_locus/formal_receipt.json /tmp/aeg02-formal.json
```
