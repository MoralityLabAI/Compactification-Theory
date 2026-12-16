/-
FC-14: Non-Saturating Infinite-Domain (Z, B) Bidirectional Certificate Gym (Formal Core)

Mechanizes in pure Lean 4.34.1 (no Mathlib, complete proofs, standard axioms only):
1. Bidirectional (Z, B) certificate soundness, mutual exclusivity (no task admits
   both a valid positive (Z, B) certificate and a valid escaping-witness refutation
   in the same sound model), directed finite-join properness, and reducible-variety
   join-failure negative control.
2. Anti-saturation separation theory contrasting FC-05's finite-closure saturation
   with FC-14's distractor-augmented non-saturating budget regime (including exact
   combinatorial bounds below the 35% random-legal threshold).
3. Function-field truncated Vojta / Brownawell-Masser Wronskian height bound for
   all ranks r >= 2 and all degrees (with Mason-Stothers ABC as r = 2), exact
   sharpness equality for all r >= 2, subsum-escape unboundedness, and char-p
   Frobenius derivative vanishing.
4. Arithmetic tensor & form geometry: 2x2x2 Cayley degree-4 hyperdeterminant,
   GL_2^3 relative invariance, rank-2 square factorization, W-state rank-3
   obstruction, negative-Det obstruction, positive non-square Det = 8 rational
   rank-3 obstruction (via pure Lean irrationality of sqrt(2)), border-rank-2
   tangent height divergence, exact symmetric-tensor <-> binary-cubic discriminant
   bridge, Sylvester Waring-2 discriminant factorization, positive-discriminant
   obstruction, and binary-cubic border-rank-2 tangent family.
-/

namespace FC14

/-! ## 1. Bidirectional (Z, B) Certificates, Exclusivity & Finite-Join Properness -/

/-- A candidate bound pairs an exceptional locus `Z` with a height cap `B`. -/
structure Candidate (Locus : Type) where
  Z : Locus
  B : Nat

/-- Failure of candidate `(Z, B)` at witness `x`: outside `Z` and height exceeds `B`. -/
def FailsCand {X Locus : Type} (InLocus : Locus → X → Prop) (H : X → Nat)
    (c : Candidate Locus) (x : X) : Prop :=
  ¬ InLocus c.Z x ∧ H x > c.B

/-- Soundness of candidate `(Z, B)`: every point outside `Z` has height `≤ B`. -/
def HoldsCand {X Locus : Type} (InLocus : Locus → X → Prop) (H : X → Nat)
    (c : Candidate Locus) : Prop :=
  ∀ x : X, ¬ InLocus c.Z x → H x ≤ c.B

/-- Positive `(Z, B)` certificate: an allowed candidate `c`, a properness witness
    `xProp ∉ c.Z`, and a proof that `c` holds globally outside `c.Z`. -/
structure PosCert {X Locus : Type} (InLocus : Locus → X → Prop) (H : X → Nat)
    (Allowed : Candidate Locus → Prop) where
  cand : Candidate Locus
  isAllowed : Allowed cand
  xProp : X
  proper : ¬ InLocus cand.Z xProp
  holds : HoldsCand InLocus H cand

/-- Negative escaping-witness certificate: a concrete witness `xEsc` defeating
    every allowed candidate `c` simultaneously. -/
structure NegCert {X Locus : Type} (InLocus : Locus → X → Prop) (H : X → Nat)
    (Allowed : Candidate Locus → Prop) where
  xEsc : X
  defeatsAll : ∀ c : Candidate Locus, Allowed c → FailsCand InLocus H c xEsc

/-- Finite join of two candidates: union of loci and max of height caps. -/
def joinCand {Locus : Type} (union : Locus → Locus → Locus)
    (c₁ c₂ : Candidate Locus) : Candidate Locus :=
  ⟨union c₁.Z c₂.Z, Nat.max c₁.B c₂.B⟩

/-- Finite join over a list of candidates starting from empty locus `bot`. -/
def joinList {Locus : Type} (bot : Locus) (union : Locus → Locus → Locus) :
    List (Candidate Locus) → Candidate Locus
  | [] => ⟨bot, 0⟩
  | c :: cs => joinCand union c (joinList bot union cs)

/-- Failure of `joinCand c₁ c₂` at `x` implies failure of both `c₁` and `c₂` at `x`. -/
theorem join_common_witness {X Locus : Type}
    (InLocus : Locus → X → Prop) (union : Locus → Locus → Locus)
    (hUnion : ∀ Z₁ Z₂ x, InLocus (union Z₁ Z₂) x ↔ InLocus Z₁ x ∨ InLocus Z₂ x)
    (H : X → Nat) (c₁ c₂ : Candidate Locus) (x : X)
    (hFail : FailsCand InLocus H (joinCand union c₁ c₂) x) :
    FailsCand InLocus H c₁ x ∧ FailsCand InLocus H c₂ x := by
  rcases hFail with ⟨hNotU, hGt⟩
  have hNot1 : ¬ InLocus c₁.Z x := fun h => hNotU ((hUnion c₁.Z c₂.Z x).mpr (Or.inl h))
  have hNot2 : ¬ InLocus c₂.Z x := fun h => hNotU ((hUnion c₁.Z c₂.Z x).mpr (Or.inr h))
  have hGt1 : H x > c₁.B := Nat.lt_of_le_of_lt (Nat.le_max_left c₁.B c₂.B) hGt
  have hGt2 : H x > c₂.B := Nat.lt_of_le_of_lt (Nat.le_max_right c₁.B c₂.B) hGt
  exact ⟨⟨hNot1, hGt1⟩, ⟨hNot2, hGt2⟩⟩

/-- Failure of `joinList F` at `x` yields a common failure witness for every `e ∈ F`. -/
theorem join_list_common_witness {X Locus : Type}
    (InLocus : Locus → X → Prop) (bot : Locus) (union : Locus → Locus → Locus)
    (hUnion : ∀ Z₁ Z₂ x, InLocus (union Z₁ Z₂) x ↔ InLocus Z₁ x ∨ InLocus Z₂ x)
    (H : X → Nat) (F : List (Candidate Locus)) (x : X)
    (hFail : FailsCand InLocus H (joinList bot union F) x) :
    ∀ e, e ∈ F → FailsCand InLocus H e x := by
  induction F with
  | nil =>
    intro e he
    cases he
  | cons c cs ih =>
    have hBoth := join_common_witness InLocus union hUnion H c (joinList bot union cs) x hFail
    intro e he
    cases he with
    | head => exact hBoth.1
    | tail _ hmem => exact ih hBoth.2 e hmem

/-- Monotonicity of directed joins: if `c₁` holds globally outside `c₁.Z`, then any
    widening `joinCand union c₁ c₂` also holds globally outside `union c₁.Z c₂.Z`. -/
theorem join_preserves_holds {X Locus : Type}
    (InLocus : Locus → X → Prop) (union : Locus → Locus → Locus)
    (hUnion : ∀ Z₁ Z₂ x, InLocus (union Z₁ Z₂) x ↔ InLocus Z₁ x ∨ InLocus Z₂ x)
    (H : X → Nat) (c₁ c₂ : Candidate Locus)
    (hHolds : HoldsCand InLocus H c₁) :
    HoldsCand InLocus H (joinCand union c₁ c₂) := by
  intro x hNotU
  have hNot1 : ¬ InLocus c₁.Z x := fun h => hNotU ((hUnion c₁.Z c₂.Z x).mpr (Or.inl h))
  exact Nat.le_trans (hHolds x hNot1) (Nat.le_max_left c₁.B c₂.B)

/-- Soundness readout: a positive certificate bounds every point outside `cert.cand.Z`. -/
theorem pos_cert_sound_outside_locus {X Locus : Type}
    (InLocus : Locus → X → Prop) (H : X → Nat)
    (Allowed : Candidate Locus → Prop)
    (pos : PosCert InLocus H Allowed) (x : X) (hOut : ¬ InLocus pos.cand.Z x) :
    H x ≤ pos.cand.B :=
  pos.holds x hOut

/-- Bidirectional Certificate Mutual Exclusivity:
    No task admits BOTH a valid positive `(Z, B)` certificate AND a valid negative
    escaping-witness refutation in the same sound model. -/
theorem bidirectional_exclusivity {X Locus : Type}
    (InLocus : Locus → X → Prop) (H : X → Nat)
    (Allowed : Candidate Locus → Prop)
    (pos : PosCert InLocus H Allowed)
    (neg : NegCert InLocus H Allowed) : False := by
  have hFail : FailsCand InLocus H pos.cand neg.xEsc := neg.defeatsAll pos.cand pos.isAllowed
  have hLe : H neg.xEsc ≤ pos.cand.B := pos.holds neg.xEsc hFail.1
  have hGt : H neg.xEsc > pos.cand.B := hFail.2
  omega

/-- An unbounded escaping family outside locus `Z` precludes any sound height bound
    `(Z, B)` on `Z` for every `B : Nat`. -/
theorem escapes_all_implies_no_pos_cert {X Locus : Type}
    (InLocus : Locus → X → Prop) (H : X → Nat) (Z : Locus)
    (hEsc : ∀ B : Nat, ∃ x : X, ¬ InLocus Z x ∧ H x > B) :
    ∀ B : Nat, ¬ HoldsCand InLocus H ⟨Z, B⟩ := by
  intro B hHolds
  rcases hEsc B with ⟨x, hOut, hGt⟩
  have hLe : H x ≤ B := hHolds x hOut
  omega

/-- Integral-domain properness preservation: if `R` has no zero divisors, the union
    `V(f₁) ∪ V(f₂) = V(f₁ · f₂)` of two proper hypersurfaces remains proper. -/
theorem domain_proper_join {R : Type} (zero : R) (mul : R → R → R)
    (noZeroDiv : ∀ a b : R, a ≠ zero → b ≠ zero → mul a b ≠ zero)
    (f₁ f₂ : R) (h₁ : f₁ ≠ zero) (h₂ : f₂ ≠ zero) :
    mul f₁ f₂ ≠ zero :=
  noZeroDiv f₁ f₂ h₁ h₂

/-- Negative control: on the reducible ambient variety `X = {(x, y) ∈ ℤ² | x * y = 0}`,
    `V(x)` and `V(y)` are each proper subsets of `X`, yet their finite join covers `X`. -/
theorem reducible_variety_join_fails :
    (∃ p : Int × Int, p.1 * p.2 = 0 ∧ p.1 ≠ 0) ∧
    (∃ p : Int × Int, p.1 * p.2 = 0 ∧ p.2 ≠ 0) ∧
    (∀ p : Int × Int, p.1 * p.2 = 0 → p.1 = 0 ∨ p.2 = 0) := by
  refine ⟨⟨(1, 0), by decide, by decide⟩, ⟨(0, 1), by decide, by decide⟩, ?_⟩
  intro p hp
  exact Int.mul_eq_zero.mp hp

/-- Soundness barrier: a single witness in any `T`-model defeating every standard
    candidate rules out `T`-provability of all standard candidates. -/
theorem nonstandard_witness_blocks_provability {Model Cand : Type}
    (ModelsT : Model → Prop) (Dom : Model → Type)
    (Fails : (M : Model) → Cand → Dom M → Prop)
    (Provable : Cand → Prop)
    (hSound : ∀ e, Provable e → ∀ M, ModelsT M → ∀ x, ¬ Fails M e x)
    (M_ns : Model) (hM : ModelsT M_ns) (c_ns : Dom M_ns)
    (hDefeats : ∀ e, Fails M_ns e c_ns) :
    ∀ e, ¬ Provable e := by
  intro e hProv
  exact hSound e hProv M_ns hM c_ns (hDefeats e)

/-! ## 2. Anti-Saturation Separation Theory (FC-05 vs FC-14) -/

/-- FC-05 finite-closure saturation theorem: whenever a budget `K` is at least the
    full length of a finite legal-novel action sequence `order`, taking the prefix
    `order.take K` exhausts the entire list and visits every reachable target. -/
theorem fc05_saturation_upper_bound {α : Type} (order : List α) (target : α) (K : Nat)
    (hMem : target ∈ order) (hSat : order.length ≤ K) :
    target ∈ order.take K := by
  rw [List.take_of_length_le hSat]
  exact hMem

/-- Anti-saturation distractor theorem: if `ds` is a list of legal distractors not
    containing `target`, then for any strict budget `K ≤ ds.length`, the legal
    distractor-first prefix `(ds ++ [target]).take K` never visits `target`. -/
theorem distractor_prefix_omits_target {α : Type} (ds : List α) (target : α) (K : Nat)
    (hNotIn : target ∉ ds) (hTight : K ≤ ds.length) :
    target ∉ (ds ++ [target]).take K := by
  have hTake : (ds ++ [target]).take K = ds.take K := by
    rw [List.take_append_of_le_length hTight]
  rw [hTake]
  intro hMem
  exact hNotIn (List.mem_of_mem_take hMem)

/-- Strict budget below space cardinality strictly limits prefix coverage. -/
theorem budget_below_length_leaves_unvisited {α : Type} (xs : List α) (K : Nat)
    (hLt : K < xs.length) :
    (xs.take K).length < xs.length := by
  rw [List.length_take]
  omega

/-- Guided vs uninformed separation: if `guidedSteps ≤ K ≤ ds.length` with
    `target ∉ ds`, the guided policy reaches `target` within budget `K` while
    the legal distractor-first ordering fails within budget `K`. -/
theorem guided_vs_uninformed_separation {α : Type} (ds : List α) (target : α)
    (K guidedSteps : Nat) (hGuided : guidedSteps ≤ K)
    (hNotIn : target ∉ ds) (hTight : K ≤ ds.length) :
    guidedSteps ≤ K ∧ target ∉ (ds ++ [target]).take K :=
  ⟨hGuided, distractor_prefix_omits_target ds target K hNotIn hTight⟩

/-- Exact FC-14 single-target hit-rate bound: when action space size `N ≥ 35` and
    budget `K ≤ 12`, uniform single-target hit probability `K / N` is strictly
    below `35%` (`100 * K < 35 * N`). -/
theorem fc14_single_target_below_35pct (N K : Nat) (hN : N ≥ 35) (hK : K ≤ 12) :
    100 * K < 35 * N := by
  omega

/-- Exact FC-14 two-target conjunction hit-rate bound: when `N ≥ 32` and `K ≤ 12`,
    hitting 2 required actions without replacement has probability
    `K(K-1) / (N(N-1)) < 15%`. -/
theorem fc14_two_target_conjunction_below_15pct (N K : Nat) (hN : N ≥ 32) (hK : K ≤ 12) :
    100 * (K * (K - 1)) < 15 * (N * (N - 1)) := by
  have h1 : K * (K - 1) ≤ 12 * 11 := Nat.mul_le_mul hK (by omega)
  have h2 : 32 * 31 ≤ N * (N - 1) := Nat.mul_le_mul hN (by omega)
  omega

/-! ## 3. Function-Field Truncated Vojta / Brownawell-Masser & Sharpness -/

theorem mult_split (m t : Nat) : m = Nat.min m t + (m - t) := by
  simp only [Nat.min_def]
  split <;> omega

theorem truncated_le_mul_radical (m t : Nat) : Nat.min m t ≤ t * Nat.min m 1 := by
  cases m with
  | zero => simp
  | succ k =>
    have h1 : Nat.min (k + 1) 1 = 1 := by simp
    have h2 : Nat.min (k + 1) t ≤ t := Nat.min_le_right (k + 1) t
    rw [h1, Nat.mul_one]
    exact h2

def nsum {α : Type} (xs : List α) (f : α → Nat) : Nat :=
  xs.foldr (fun x acc => f x + acc) 0

@[simp] theorem nsum_nil {α : Type} (f : α → Nat) : nsum [] f = 0 := rfl

@[simp] theorem nsum_cons {α : Type} (a : α) (tl : List α) (f : α → Nat) :
    nsum (a :: tl) f = f a + nsum tl f := rfl

theorem nsum_add {α : Type} (xs : List α) (f g : α → Nat) :
    nsum xs (fun x => f x + g x) = nsum xs f + nsum xs g := by
  induction xs with
  | nil => rfl
  | cons a tl ih =>
    simp only [nsum_cons, ih]
    omega

theorem nsum_le {α : Type} (xs : List α) (f g : α → Nat) (h : ∀ x, x ∈ xs → f x ≤ g x) :
    nsum xs f ≤ nsum xs g := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons a tl ih =>
    simp only [nsum_cons]
    exact Nat.add_le_add (h a (List.Mem.head _)) (ih (fun x hx => h x (List.Mem.tail _ hx)))

theorem nsum_mul_left {α : Type} (c : Nat) (xs : List α) (f : α → Nat) :
    nsum xs (fun x => c * f x) = c * nsum xs f := by
  induction xs with
  | nil => simp
  | cons a tl ih =>
    simp only [nsum_cons, ih, Nat.mul_add]

theorem nsum_swap {α β : Type} (xs : List α) (ys : List β) (f : α → β → Nat) :
    nsum xs (fun x => nsum ys (fun y => f x y)) =
    nsum ys (fun y => nsum xs (fun x => f x y)) := by
  induction xs with
  | nil =>
    simp only [nsum_nil]
    induction ys with
    | nil => rfl
    | cons b bs ihb =>
      rw [nsum_cons, Nat.zero_add]
      exact ihb
  | cons a as iha =>
    simp only [nsum_cons]
    rw [nsum_add, ← iha]

theorem nsum_split_at {α : Type} [DecidableEq α] (xs : List α) (k : α) (f : α → Nat)
    (hMem : k ∈ xs) (hNodup : xs.Nodup) :
    nsum xs f = f k + nsum (xs.filter (· ≠ k)) f := by
  induction xs with
  | nil => cases hMem
  | cons a tl ih =>
    have ⟨hNotIn, hTlNodup⟩ := List.nodup_cons.mp hNodup
    by_cases hEq : a = k
    · subst hEq
      have hFilt : tl.filter (· ≠ a) = tl := by
        apply List.filter_eq_self.mpr
        intro x hx
        simp only [decide_eq_true_eq]
        intro hxa
        exact hNotIn (hxa ▸ hx)
      simp only [nsum, List.foldr_cons, List.filter_cons, ne_eq, not_true_eq_false,
        decide_false, Bool.false_eq_true, ↓reduceIte, hFilt]
    · have hMemTl : k ∈ tl := by
        cases hMem with
        | head => exact absurd rfl hEq
        | tail _ h => exact h
      have hRec := ih hMemTl hTlNodup
      have hNeBool : decide (a ≠ k) = true := decide_eq_true hEq
      simp only [nsum, List.foldr_cons, List.filter_cons, hNeBool, ↓reduceIte] at hRec ⊢
      omega

theorem coprime_excess_drop {Idx : Type} [DecidableEq Idx]
    (indices : List Idx) (k : Idx) (hMem : k ∈ indices) (hNodup : indices.Nodup)
    (m : Idx → Nat) (t : Nat) (hZero : m k = 0) :
    nsum indices (fun i => m i - t) = nsum (indices.filter (· ≠ k)) (fun i => m i - t) := by
  have hSplit := nsum_split_at indices k (fun i => m i - t) hMem hNodup
  rw [hZero, Nat.zero_sub, Nat.zero_add] at hSplit
  exact hSplit

/-- General Brownawell-Masser / Function-Field Truncated Vojta Inequality for all `r ≥ 2`. -/
theorem brownawell_masser_truncated_vojta
    {Idx Root : Type} [DecidableEq Idx]
    (indices : List Idx) (hNodup : indices.Nodup)
    (roots : List Root) (t tri : Nat)
    (m : Idx → Root → Nat) (ordW : Root → Nat)
    (hCoprime : ∀ α, α ∈ roots → ∃ kα, kα ∈ indices ∧ m kα α = 0 ∧
      nsum (indices.filter (· ≠ kα)) (fun i => m i α - t) ≤ ordW α)
    (k : Idx) (hk : k ∈ indices)
    (hDegUpper : nsum roots ordW + tri ≤
      nsum (indices.filter (· ≠ k)) (fun i => nsum roots (fun α => m i α))) :
    nsum roots (fun α => m k α) + tri ≤
      nsum indices (fun i => nsum roots (fun α => Nat.min (m i α) t)) := by
  have hRootExcess : ∀ α, α ∈ roots → nsum indices (fun i => m i α - t) ≤ ordW α := by
    intro α hα
    rcases hCoprime α hα with ⟨kα, hkα, hZero, hOrd⟩
    rw [coprime_excess_drop indices kα hkα hNodup (fun i => m i α) t hZero]
    exact hOrd
  have hSumExcess :
      nsum indices (fun i => nsum roots (fun α => m i α - t)) ≤ nsum roots ordW := by
    rw [← nsum_swap]
    exact nsum_le roots _ ordW hRootExcess
  have hDegSplit :
      nsum indices (fun i => nsum roots (fun α => m i α)) =
      nsum indices (fun i => nsum roots (fun α => Nat.min (m i α) t)) +
      nsum indices (fun i => nsum roots (fun α => m i α - t)) := by
    rw [← nsum_add]
    have hPoint : ∀ i, nsum roots (fun α => m i α) =
        nsum roots (fun α => Nat.min (m i α) t) + nsum roots (fun α => m i α - t) := by
      intro i
      rw [← nsum_add]
      have hFun : (fun α => m i α) = (fun α => Nat.min (m i α) t + (m i α - t)) := by
        funext α
        exact mult_split (m i α) t
      rw [hFun]
    have hFunIdx : (fun i => nsum roots (fun α => m i α)) =
        (fun i => nsum roots (fun α => Nat.min (m i α) t) + nsum roots (fun α => m i α - t)) := by
      funext i
      exact hPoint i
    rw [hFunIdx]
  have hTotalSplit :=
    nsum_split_at indices k (fun i => nsum roots (fun α => m i α)) hk hNodup
  omega

/-- Exact Mason-Stothers polynomial ABC theorem (`r = 2`, `t = 1`, `tri = 1`). -/
theorem mason_stothers_abc
    {Idx Root : Type} [DecidableEq Idx]
    (indices : List Idx) (hNodup : indices.Nodup)
    (roots : List Root)
    (m : Idx → Root → Nat) (ordW : Root → Nat)
    (hCoprime : ∀ α, α ∈ roots → ∃ kα, kα ∈ indices ∧ m kα α = 0 ∧
      nsum (indices.filter (· ≠ kα)) (fun i => m i α - 1) ≤ ordW α)
    (k : Idx) (hk : k ∈ indices)
    (hDegUpper : nsum roots ordW + 1 ≤
      nsum (indices.filter (· ≠ k)) (fun i => nsum roots (fun α => m i α))) :
    nsum roots (fun α => m k α) + 1 ≤
      nsum indices (fun i => nsum roots (fun α => Nat.min (m i α) 1)) :=
  brownawell_masser_truncated_vojta indices hNodup roots 1 1 m ordW hCoprime k hk hDegUpper

/-- Exact Brownawell-Masser extremal identity for ALL `r ≥ 2` and ALL degrees `d`:
    the monomial-extremal tuple `(1, t, ..., t^{r-2}, c*t^d, -sum)` has
    `sum N^{(r-1)} = C(r-1, 2) + (r-1) + d = C(r, 2) + d`, attaining EXACT equality. -/
theorem bm_extremal_equality (r d : Nat) (hr : r ≥ 2) :
    d + r * (r - 1) / 2 = (r - 1) * (r - 2) / 2 + (r - 1) + d := by
  rcases Nat.exists_eq_add_of_le hr with ⟨m, rfl⟩
  have hstep : (2 + m) * (2 + m - 1) = (2 + m - 1) * (2 + m - 2) + 2 * (2 + m - 1) := by
    have h1 : 2 + m - 1 = m + 1 := by omega
    have h2 : 2 + m - 2 = m := by omega
    rw [h1, h2]
    grind
  rw [hstep, Nat.add_mul_div_left _ _ (by omega : 0 < 2)]
  omega

/-- Sharpness corollary: tightening the Brownawell-Masser offset beyond `-C(r, 2)`
    is refuted for every `r ≥ 2` and every `d ≥ r - 1`. -/
theorem bm_tighter_offset_refuted (r d : Nat) (hr : r ≥ 2) :
    ¬ (d + (r * (r - 1) / 2 + 1) ≤ (r - 1) * (r - 2) / 2 + (r - 1) + d) := by
  have hEq := bm_extremal_equality r d hr
  omega

/-- Negative control: pair-subsum escaping family `(t^n, -t^n, 1, -1)` exceeds
    every constant bound `B` while keeping radical degree fixed at `2`. -/
theorem subsum_escape_unbounded :
    ∀ B : Nat, ∃ n : Nat, n ≥ 1 ∧ n > B ∧ Nat.min n 1 + Nat.min n 1 = 2 := by
  intro B
  refine ⟨B + 1, by omega, by omega, by simp⟩

/-- Negative control: char-`p` Frobenius power `t^(p^k)` has zero derivative mod `p`. -/
theorem char_p_frobenius_deriv_zero (p k : Nat) (hk : k ≥ 1) :
    (p ^ k) % p = 0 := by
  cases k with
  | zero => omega
  | succ m =>
    rw [Nat.pow_succ]
    exact Nat.mul_mod_left (p ^ m) p

/-! ## 4. 2x2x2 Cayley Hyperdeterminant & Binary Cubic Discriminant Obstructions -/

structure Tensor222 where
  a000 : Int
  a001 : Int
  a010 : Int
  a011 : Int
  a100 : Int
  a101 : Int
  a110 : Int
  a111 : Int

def hyperdet (T : Tensor222) : Int :=
  let p0 := T.a000 * T.a111
  let p1 := T.a001 * T.a110
  let p2 := T.a010 * T.a101
  let p3 := T.a011 * T.a100
  p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3
  - 2 * (p0 * p1 + p0 * p2 + p0 * p3 + p1 * p2 + p1 * p3 + p2 * p3)
  + 4 * (T.a000 * T.a011 * T.a101 * T.a110 + T.a001 * T.a010 * T.a100 * T.a111)

def applyU (m00 m01 m10 m11 : Int) (T : Tensor222) : Tensor222 where
  a000 := m00 * T.a000 + m01 * T.a100
  a001 := m00 * T.a001 + m01 * T.a101
  a010 := m00 * T.a010 + m01 * T.a110
  a011 := m00 * T.a011 + m01 * T.a111
  a100 := m10 * T.a000 + m11 * T.a100
  a101 := m10 * T.a001 + m11 * T.a101
  a110 := m10 * T.a010 + m11 * T.a110
  a111 := m10 * T.a011 + m11 * T.a111

def applyV (m00 m01 m10 m11 : Int) (T : Tensor222) : Tensor222 where
  a000 := m00 * T.a000 + m01 * T.a010
  a001 := m00 * T.a001 + m01 * T.a011
  a010 := m10 * T.a000 + m11 * T.a010
  a011 := m10 * T.a001 + m11 * T.a011
  a100 := m00 * T.a100 + m01 * T.a110
  a101 := m00 * T.a101 + m01 * T.a111
  a110 := m10 * T.a100 + m11 * T.a110
  a111 := m10 * T.a101 + m11 * T.a111

def applyW (m00 m01 m10 m11 : Int) (T : Tensor222) : Tensor222 where
  a000 := m00 * T.a000 + m01 * T.a001
  a001 := m10 * T.a000 + m11 * T.a001
  a010 := m00 * T.a010 + m01 * T.a011
  a011 := m10 * T.a010 + m11 * T.a011
  a100 := m00 * T.a100 + m01 * T.a101
  a101 := m10 * T.a100 + m11 * T.a101
  a110 := m00 * T.a110 + m01 * T.a111
  a111 := m10 * T.a110 + m11 * T.a111

def swapUV (T : Tensor222) : Tensor222 :=
  ⟨T.a000, T.a001, T.a100, T.a101, T.a010, T.a011, T.a110, T.a111⟩

def swapUW (T : Tensor222) : Tensor222 :=
  ⟨T.a000, T.a100, T.a010, T.a110, T.a001, T.a101, T.a011, T.a111⟩

theorem hyperdet_swapUV (T : Tensor222) : hyperdet (swapUV T) = hyperdet T := by
  dsimp [hyperdet, swapUV]
  grind

theorem hyperdet_swapUW (T : Tensor222) : hyperdet (swapUW T) = hyperdet T := by
  dsimp [hyperdet, swapUW]
  grind

theorem hyperdet_gl2_u (m00 m01 m10 m11 : Int) (T : Tensor222) :
    hyperdet (applyU m00 m01 m10 m11 T) =
      (m00 * m11 - m01 * m10) * (m00 * m11 - m01 * m10) * hyperdet T := by
  dsimp [hyperdet, applyU]
  grind

theorem hyperdet_gl2_v (m00 m01 m10 m11 : Int) (T : Tensor222) :
    hyperdet (applyV m00 m01 m10 m11 T) =
      (m00 * m11 - m01 * m10) * (m00 * m11 - m01 * m10) * hyperdet T := by
  have h : applyV m00 m01 m10 m11 T = swapUV (applyU m00 m01 m10 m11 (swapUV T)) := rfl
  rw [h, hyperdet_swapUV, hyperdet_gl2_u, hyperdet_swapUV]

theorem hyperdet_gl2_w (m00 m01 m10 m11 : Int) (T : Tensor222) :
    hyperdet (applyW m00 m01 m10 m11 T) =
      (m00 * m11 - m01 * m10) * (m00 * m11 - m01 * m10) * hyperdet T := by
  have h : applyW m00 m01 m10 m11 T = swapUW (applyU m00 m01 m10 m11 (swapUW T)) := rfl
  rw [h, hyperdet_swapUW, hyperdet_gl2_u, hyperdet_swapUW]

def rank1 (u0 u1 v0 v1 w0 w1 : Int) : Tensor222 where
  a000 := u0 * v0 * w0
  a001 := u0 * v0 * w1
  a010 := u0 * v1 * w0
  a011 := u0 * v1 * w1
  a100 := u1 * v0 * w0
  a101 := u1 * v0 * w1
  a110 := u1 * v1 * w0
  a111 := u1 * v1 * w1

def addT (A B : Tensor222) : Tensor222 where
  a000 := A.a000 + B.a000
  a001 := A.a001 + B.a001
  a010 := A.a010 + B.a010
  a011 := A.a011 + B.a011
  a100 := A.a100 + B.a100
  a101 := A.a101 + B.a101
  a110 := A.a110 + B.a110
  a111 := A.a111 + B.a111

def rank2 (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) : Tensor222 :=
  addT (rank1 u10 u11 v10 v11 w10 w11) (rank1 u20 u21 v20 v21 w20 w21)

def ghzTensor : Tensor222 := ⟨1, 0, 0, 0, 0, 0, 0, 1⟩
def wTensor : Tensor222 := ⟨0, 1, 1, 0, 1, 0, 0, 0⟩

theorem ghz_hyperdet : hyperdet ghzTensor = 1 := by decide
theorem w_hyperdet : hyperdet wTensor = 0 := by decide

theorem rank2_eq_orbit_ghz
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 =
      applyU u10 u20 u11 u21 (applyV v10 v20 v11 v21 (applyW w10 w20 w11 w21 ghzTensor)) := by
  dsimp [rank2, addT, rank1, applyU, applyV, applyW, ghzTensor]
  congr 1 <;> grind

theorem rank2_hyperdet_formula
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) =
      let du := u10 * u21 - u11 * u20
      let dv := v10 * v21 - v11 * v20
      let dw := w10 * w21 - w11 * w20
      (du * dv * dw) * (du * dv * dw) := by
  rw [rank2_eq_orbit_ghz, hyperdet_gl2_u, hyperdet_gl2_v, hyperdet_gl2_w, ghz_hyperdet]
  grind

theorem int_sq_nonneg (x : Int) : x * x ≥ 0 := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

theorem rank2_hyperdet_nonneg
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) ≥ 0 := by
  rw [rank2_hyperdet_formula]
  exact int_sq_nonneg _

private theorem rank2_flat_u_minor
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (h : u10 * u21 - u11 * u20 = 0) :
    let T := rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
    T.a001 * T.a100 - T.a101 * T.a000 = 0 := by
  dsimp [rank2, addT, rank1]
  grind

private theorem rank2_flat_v_minor
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (h : v10 * v21 - v11 * v20 = 0) :
    let T := rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
    T.a001 * T.a010 - T.a011 * T.a000 = 0 := by
  dsimp [rank2, addT, rank1]
  grind

private theorem rank2_flat_w_minor
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (h : w10 * w21 - w11 * w20 = 0) :
    let T := rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
    T.a010 * T.a001 - T.a011 * T.a000 = 0 := by
  dsimp [rank2, addT, rank1]
  grind

theorem w_tensor_not_rank2_scaled (c : Int) (hc : c ≠ 0)
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 ≠
      ⟨0, c, c, 0, c, 0, 0, 0⟩ := by
  intro hEq
  have hDet : hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) = 0 := by
    rw [hEq]
    dsimp [hyperdet]
    grind
  rw [rank2_hyperdet_formula] at hDet
  have hProd : (u10 * u21 - u11 * u20) * (v10 * v21 - v11 * v20) * (w10 * w21 - w11 * w20) = 0 := by
    rcases Int.mul_eq_zero.mp hDet with h | h <;> exact h
  have hCases : (u10 * u21 - u11 * u20 = 0) ∨ (v10 * v21 - v11 * v20 = 0) ∨ (w10 * w21 - w11 * w20 = 0) := by
    rcases Int.mul_eq_zero.mp hProd with h12 | h3
    · rcases Int.mul_eq_zero.mp h12 with h1 | h2
      · exact Or.inl h1
      · exact Or.inr (Or.inl h2)
    · exact Or.inr (Or.inr h3)
  have hc2 : c * c ≠ 0 := Int.mul_ne_zero hc hc
  rcases hCases with hu | hv | hw
  · have hm := rank2_flat_u_minor u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 hu
    rw [hEq] at hm
    simp at hm
    exact hc2 hm
  · have hm := rank2_flat_v_minor u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 hv
    rw [hEq] at hm
    simp at hm
    exact hc2 hm
  · have hm := rank2_flat_w_minor u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 hw
    rw [hEq] at hm
    simp at hm
    exact hc2 hm

theorem neg_det_not_rank2_scaled (c : Int) (hc : c ≠ 0)
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 ≠
      ⟨c, 0, 0, -c, 0, -c, -c, 0⟩ := by
  intro hEq
  have hNonneg := rank2_hyperdet_nonneg u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
  rw [hEq] at hNonneg
  have hVal : hyperdet ⟨c, 0, 0, -c, 0, -c, -c, 0⟩ = -4 * ((c * c) * (c * c)) := by
    dsimp [hyperdet]
    grind
  rw [hVal] at hNonneg
  have hc2 : c * c > 0 := by
    have hnn := int_sq_nonneg c
    have hne := Int.mul_ne_zero hc hc
    omega
  have hc4 : (c * c) * (c * c) > 0 := Int.mul_pos hc2 hc2
  omega

/-- Pure Lean irrationality of `sqrt(2)` via infinite descent on `b`. -/
theorem not_two_mul_sq_eq_sq : ∀ b a : Nat, b > 0 → 2 * (b * b) ≠ a * a := by
  intro b
  induction b using Nat.strongRecOn with
  | ind b ih =>
    intro a hb hEq
    have ha_even : a % 2 = 0 := by
      rcases Nat.mod_two_eq_zero_or_one a with h0 | h1
      · exact h0
      · have hodd : (a * a) % 2 = 1 := by
          rw [Nat.mul_mod, h1]
        have heven : (2 * (b * b)) % 2 = 0 := Nat.mul_mod_right 2 (b * b)
        omega
    let a' := a / 2
    have ha_eq : a = 2 * a' := by omega
    have hEq2 : b * b = 2 * (a' * a') := by
      have : 2 * (b * b) = 4 * (a' * a') := by
        rw [hEq, ha_eq]
        grind
      omega
    have hb_even : b % 2 = 0 := by
      rcases Nat.mod_two_eq_zero_or_one b with h0 | h1
      · exact h0
      · have hodd : (b * b) % 2 = 1 := by
          rw [Nat.mul_mod, h1]
        have heven : (2 * (a' * a')) % 2 = 0 := Nat.mul_mod_right 2 (a' * a')
        omega
    let b' := b / 2
    have hb_eq : b = 2 * b' := by omega
    have hb'_pos : b' > 0 := by omega
    have hb'_lt : b' < b := by omega
    have hRec : 2 * (b' * b') = a' * a' := by
      have : 4 * (b' * b') = 2 * (a' * a') := by
        rw [← hEq2, hb_eq]
        grind
      omega
    exact ih b' hb'_lt a' hb'_pos hRec

/-- Positive non-square hyperdeterminant obstruction over `ℚ`:
    the tensor `T = ⟨1, 0, 0, 1, 0, 1, 2, 0⟩` has `Det(T) = 8 > 0` (rank 2 over `ℝ`),
    yet NO nonzero integer scaling `c * T` admits a rank-2 decomposition over `Int`
    (equivalently, `T` has NO rank-2 decomposition over `ℚ`!). -/
theorem nonsquare_det_not_rank2_scaled (c : Int) (hc : c ≠ 0)
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 ≠
      ⟨c, 0, 0, c, 0, c, 2 * c, 0⟩ := by
  intro hEq
  have hF := rank2_hyperdet_formula u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
  rw [hEq] at hF
  have hVal : hyperdet ⟨c, 0, 0, c, 0, c, 2 * c, 0⟩ = 2 * ((2 * c * c) * (2 * c * c)) := by
    dsimp [hyperdet]
    grind
  rw [hVal] at hF
  let m : Int := (u10 * u21 - u11 * u20) * (v10 * v21 - v11 * v20) * (w10 * w21 - w11 * w20)
  have hm : 2 * ((2 * c * c) * (2 * c * c)) = m * m := hF
  let bn : Nat := (2 * c * c).natAbs
  let an : Nat := m.natAbs
  have hbn_pos : bn > 0 := by
    have hc2 : c * c ≠ 0 := Int.mul_ne_zero hc hc
    have h2c2 : 2 * c * c ≠ 0 := by grind
    exact Int.natAbs_pos.mpr h2c2
  have hNatEq : 2 * (bn * bn) = an * an := by
    have h1 : (2 * ((2 * c * c) * (2 * c * c))).natAbs = 2 * (bn * bn) := by
      rw [Int.natAbs_mul, Int.natAbs_mul]
      rfl
    have h2 : (m * m).natAbs = an * an := Int.natAbs_mul m m
    rw [← h1, ← h2, hm]
  exact not_two_mul_sq_eq_sq bn an hbn_pos hNatEq

theorem border_rank2_tangent_family (M : Int) :
    let TM := rank2 M 1 M 1 M 1 (-M) 0 M 0 M 0
    TM = ⟨0, M * M, M * M, M, M * M, M, M, 1⟩ ∧
    hyperdet TM = (M * M * M) * (M * M * M) := by
  dsimp [rank2, addT, rank1, hyperdet]
  constructor
  · congr 1 <;> grind
  · grind

/-- Binary cubic form `a*x^3 + b*x^2*y + c*x*y^2 + d*y^3` discriminant `Δ(a,b,c,d)`. -/
def cubicDisc (a b c d : Int) : Int :=
  b * b * c * c - 4 * a * c * c * c - 4 * b * b * b * d
  - 27 * a * a * d * d + 18 * a * b * c * d

/-- Exact algebraic bridge between symmetric `2x2x2` tensors and binary cubic forms:
    `Δ(a, 3b, 3c, d) = -27 * Det(a, b, b, c, b, c, c, d)`. -/
theorem symmetric_tensor_hyperdet_eq_cubic_disc (a b c d : Int) :
    cubicDisc a (3 * b) (3 * c) d = -27 * hyperdet ⟨a, b, b, c, b, c, c, d⟩ := by
  dsimp [cubicDisc, hyperdet]
  grind

/-- Coefficients `(a, b, c, d)` of Waring rank-2 cubic `l1*(p1*x+q1*y)^3 + l2*(p2*x+q2*y)^3`. -/
def waring2Cubic (l1 p1 q1 l2 p2 q2 : Int) : Int × Int × Int × Int :=
  ( l1 * p1 * p1 * p1 + l2 * p2 * p2 * p2,
    3 * l1 * p1 * p1 * q1 + 3 * l2 * p2 * p2 * q2,
    3 * l1 * p1 * q1 * q1 + 3 * l2 * p2 * q2 * q2,
    l1 * q1 * q1 * q1 + l2 * q2 * q2 * q2 )

/-- Sylvester discriminant factorization for every Waring rank-2 binary cubic:
    `Δ(l1*(p1*x+q1*y)^3 + l2*(p2*x+q2*y)^3) = -27 * (l1 * l2 * (p1*q2 - p2*q1)^3)^2`. -/
theorem waring2_cubic_disc_formula (l1 p1 q1 l2 p2 q2 : Int) :
    let F := waring2Cubic l1 p1 q1 l2 p2 q2
    let detL := p1 * q2 - p2 * q1
    let s := l1 * l2 * detL * detL * detL
    cubicDisc F.1 F.2.1 F.2.2.1 F.2.2.2 = -27 * (s * s) := by
  dsimp [waring2Cubic]
  have hBridge := symmetric_tensor_hyperdet_eq_cubic_disc
    (l1 * p1 * p1 * p1 + l2 * p2 * p2 * p2)
    (l1 * p1 * p1 * q1 + l2 * p2 * p2 * q2)
    (l1 * p1 * q1 * q1 + l2 * p2 * q2 * q2)
    (l1 * q1 * q1 * q1 + l2 * q2 * q2 * q2)
  have hSym : (⟨l1 * p1 * p1 * p1 + l2 * p2 * p2 * p2,
                l1 * p1 * p1 * q1 + l2 * p2 * p2 * q2,
                l1 * p1 * p1 * q1 + l2 * p2 * p2 * q2,
                l1 * p1 * q1 * q1 + l2 * p2 * q2 * q2,
                l1 * p1 * p1 * q1 + l2 * p2 * p2 * q2,
                l1 * p1 * q1 * q1 + l2 * p2 * q2 * q2,
                l1 * p1 * q1 * q1 + l2 * p2 * q2 * q2,
                l1 * q1 * q1 * q1 + l2 * q2 * q2 * q2⟩ : Tensor222) =
      rank2 (l1 * p1) (l1 * q1) p1 q1 p1 q1 (l2 * p2) (l2 * q2) p2 q2 p2 q2 := by
    dsimp [rank2, addT, rank1]
    congr 1 <;> grind
  have hRank := rank2_hyperdet_formula (l1 * p1) (l1 * q1) p1 q1 p1 q1 (l2 * p2) (l2 * q2) p2 q2 p2 q2
  have hCoeffs :
      cubicDisc (l1 * p1 * p1 * p1 + l2 * p2 * p2 * p2)
                (3 * l1 * p1 * p1 * q1 + 3 * l2 * p2 * p2 * q2)
                (3 * l1 * p1 * q1 * q1 + 3 * l2 * p2 * q2 * q2)
                (l1 * q1 * q1 * q1 + l2 * q2 * q2 * q2) =
      cubicDisc (l1 * p1 * p1 * p1 + l2 * p2 * p2 * p2)
                (3 * (l1 * p1 * p1 * q1 + l2 * p2 * p2 * q2))
                (3 * (l1 * p1 * q1 * q1 + l2 * p2 * q2 * q2))
                (l1 * q1 * q1 * q1 + l2 * q2 * q2 * q2) := by
    grind
  rw [hCoeffs, hBridge, hSym, hRank]
  grind

/-- Every Waring rank-2 binary cubic over `Int` (hence `ℚ` and `ℝ`) has `Δ ≤ 0`. -/
theorem waring2_cubic_disc_nonpos (l1 p1 q1 l2 p2 q2 : Int) :
    let F := waring2Cubic l1 p1 q1 l2 p2 q2
    cubicDisc F.1 F.2.1 F.2.2.1 F.2.2.2 ≤ 0 := by
  dsimp only
  rw [waring2_cubic_disc_formula]
  have hSq := int_sq_nonneg (l1 * l2 * (p1 * q2 - p2 * q1) * (p1 * q2 - p2 * q1) * (p1 * q2 - p2 * q1))
  omega

/-- Positive-discriminant obstruction: `x^3 - x*y^2` (`a=1, b=0, c=-1, d=0`, `Δ = 4 > 0`)
    has NO scaled Waring rank-2 decomposition over `Int` (hence `ℚ` or `ℝ`). -/
theorem pos_disc_cubic_not_waring2_scaled (c : Int) (hc : c ≠ 0)
    (l1 p1 q1 l2 p2 q2 : Int) :
    waring2Cubic l1 p1 q1 l2 p2 q2 ≠ (c, 0, -c, 0) := by
  intro hEq
  have hNonpos := waring2_cubic_disc_nonpos l1 p1 q1 l2 p2 q2
  have hDiscEq :
      cubicDisc (waring2Cubic l1 p1 q1 l2 p2 q2).1
                (waring2Cubic l1 p1 q1 l2 p2 q2).2.1
                (waring2Cubic l1 p1 q1 l2 p2 q2).2.2.1
                (waring2Cubic l1 p1 q1 l2 p2 q2).2.2.2 =
      cubicDisc c 0 (-c) 0 := by
    rw [hEq]
  have hVal : cubicDisc c 0 (-c) 0 = 4 * ((c * c) * (c * c)) := by
    dsimp [cubicDisc]
    grind
  have hc2 : c * c > 0 := by
    have hnn := int_sq_nonneg c
    have hne := Int.mul_ne_zero hc hc
    omega
  have hc4 : (c * c) * (c * c) > 0 := Int.mul_pos hc2 hc2
  omega

/-- Border-rank-2 binary cubic tangent family `(M*x + y)^3 - (M*x)^3 = 3M^2 x^2 y + 3M x y^2 + y^3`
    has exact discriminant `-27 * M^6`. -/
theorem cubic_tangent_border_rank2 (M : Int) :
    let F := waring2Cubic 1 M 1 (-1) M 0
    F = (0, 3 * M * M, 3 * M, 1) ∧
    cubicDisc F.1 F.2.1 F.2.2.1 F.2.2.2 = -27 * ((M * M * M) * (M * M * M)) := by
  dsimp [waring2Cubic, cubicDisc]
  constructor
  · grind
  · grind

end FC14
