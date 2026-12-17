import Init

/-!
# DCF-25: Structural Spectral-Regime Exceptional Locus Z for Wide-Graph BP Failure

Pure Lean 4.34.1 formalization (no Mathlib, zero `sorry`/`admit`, standard axioms only)
of CHS-01's `(exceptional locus Z, error bound B)` regime framework specialized to
Dobrushin / Non-Backtracking Belief Propagation contraction certificates.

## Mechanized Core
1. **Weighted & Unweighted Dobrushin / Non-Backtracking Contraction Certificate:**
   For any finite edge-coupling operator `M : Fin m → Fin m → Nat` with denominator `den > 0`
   and positive gauge weights `w : Fin m → Nat` satisfying
     `∀ i, ∑ j, M i j * w j ≤ num * w i` with `num < den`
   (setting `w = 1` recovers unweighted `ℓ_∞` Dobrushin contraction; general `w > 0`
   mechanizes the Collatz–Wielandt / Perron–Frobenius spectral witness for `ρ(M) < 1`):
   - strict weighted `ℓ_∞` contraction at every message-passing step `t`,
   - exact fixed-point uniqueness outside `Z = {ρ(M) ≥ 1}`,
   - exact Banach a posteriori residual error bound `(den - num) * |x i - x* i| ≤ den * Δ * w i`,
   - explicit finite-step error bound `B(t)` decaying as `(num / den)^t`,
   - contraction preservation under 1/2-damped BP updates (matching `fg.loopy_bp(damping=0.5)`).
2. **Directed `(Z, B)` Regime-Patch Join Algebra & Safe-Routing Soundness:**
   Joining two certified safe patches `(U₁, B₁)` and `(U₂, B₂)` yields `(U₁ ∪ U₂, max B₁ B₂)`
   with residual exceptional locus `Z = Z₁ ∩ Z₂`, finite atlas fold, and unconditional
   zero-false-safe soundness for exact-escalation routing.
3. **Non-Contractive Escape Witnesses Inside `Z = {ρ(M) ≥ 1}` (Negative Controls):**
   - Explicit frustrated odd 3-cycle (`ρ = 1 ∈ Z`): permanent period-6 oscillation that never
     converges and admits **no** weighted contraction certificate for any positive `w` and `num < den`.
   - Explicit saturated ferromagnetic 2-cycle (`ρ = 2 > 1 ∈ Z`): three pairwise distinct fixed
     points `(-B, -B)`, `(0, 0)`, `(+B, +B)`, proving loss of fixed-point uniqueness and
     impossibility of any contraction certificate inside `Z`.
-/

namespace DCF25.SpectralRegimeLocus

/-! ## Section 1: Finite Sums, Products, Maxima & Exact Nat Power Gap -/

/-- Exact recursive sum over `Fin n`. -/
def finSum : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum, ih, Nat.add_zero]

theorem finSum_le_finSum {n : Nat} {f g : Fin n → Nat}
    (h : ∀ i, f i ≤ g i) : finSum n f ≤ finSum n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [finSum]
    exact Nat.add_le_add (ih (fun i => h i.castSucc)) (h ⟨n, Nat.lt_succ_self n⟩)

theorem finSum_mul_left (n : Nat) (c : Nat) (f : Fin n → Nat) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih, Nat.mul_add]

theorem finSum_mul_right (n : Nat) (c : Nat) (f : Fin n → Nat) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih, Nat.add_mul]

theorem finSum_add (n : Nat) (f g : Fin n → Nat) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum, ih]
    omega

/-- Exact recursive product over `Fin n`. -/
def finProd : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 1
  | n + 1, f => finProd n (fun i => f i.castSucc) * f ⟨n, Nat.lt_succ_self n⟩

theorem finProd_pos {n : Nat} {f : Fin n → Nat} (h : ∀ i, 0 < f i) :
    0 < finProd n f := by
  induction n with
  | zero => exact Nat.zero_lt_one
  | succ n ih =>
    simp only [finProd]
    exact Nat.mul_pos (ih (fun i => h i.castSucc)) (h ⟨n, Nat.lt_succ_self n⟩)

theorem dvd_finProd {n : Nat} (f : Fin n → Nat) (i : Fin n) :
    f i ∣ finProd n f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [finProd]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ i.isLt) with hlt | heq
    · have hi : i = (⟨i.val, hlt⟩ : Fin n).castSucc := by
        cases i; rfl
      rw [hi]
      exact Nat.dvd_trans (ih (fun j => f j.castSucc) ⟨i.val, hlt⟩)
        (Nat.dvd_mul_right _ _)
    · have hi : i = ⟨n, Nat.lt_succ_self n⟩ := by
        cases i; simp only [Fin.mk.injEq]; exact heq
      rw [hi]
      exact Nat.dvd_mul_left _ _

/-- Exact recursive maximum over `Fin n`. -/
def finMax : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => Nat.max (finMax n (fun i => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem le_finMax {n : Nat} (f : Fin n → Nat) (i : Fin n) :
    f i ≤ finMax n f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [finMax]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ i.isLt) with hlt | heq
    · have hi : i = (⟨i.val, hlt⟩ : Fin n).castSucc := by cases i; rfl
      rw [hi]
      exact Nat.le_trans (ih (fun j => f j.castSucc) ⟨i.val, hlt⟩) (Nat.le_max_left _ _)
    · have hi : i = ⟨n, Nat.lt_succ_self n⟩ := by
        cases i; simp only [Fin.mk.injEq]; exact heq
      rw [hi]
      exact Nat.le_max_right _ _

theorem exists_eq_finMax {n : Nat} (hn : 0 < n) (f : Fin n → Nat) :
    ∃ i : Fin n, f i = finMax n f := by
  induction n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ n ih =>
    cases n with
    | zero =>
      refine ⟨⟨0, Nat.zero_lt_one⟩, ?_⟩
      simp [finMax]
    | succ k =>
      rcases Nat.le_total (finMax (k + 1) (fun i => f i.castSucc))
          (f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩) with hle | hge
      · refine ⟨⟨k + 1, Nat.lt_succ_self (k + 1)⟩, ?_⟩
        change f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ =
          Nat.max (finMax (k + 1) (fun i => f i.castSucc)) (f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩)
        exact (Nat.max_eq_right hle).symm
      · rcases ih (Nat.succ_pos k) (fun i => f i.castSucc) with ⟨j, hj⟩
        refine ⟨j.castSucc, ?_⟩
        change f j.castSucc =
          Nat.max (finMax (k + 1) (fun i => f i.castSucc)) (f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩)
        exact hj.trans (Nat.max_eq_left hge).symm

/-- Elementary `Nat` inequality `(a + 1)^t * a ≥ a^t * t` (no subtraction, no reals). -/
theorem nat_pow_linear_bound (a t : Nat) : a ^ t * t ≤ (a + 1) ^ t * a := by
  induction t with
  | zero => simp
  | succ t ih =>
    have hpow : a ^ t ≤ (a + 1) ^ t := Nat.pow_le_pow_left (Nat.le_succ a) t
    calc
      a ^ (t + 1) * (t + 1)
          = (a ^ t * t) * a + a ^ t * a := by
            rw [Nat.pow_succ]
            have h1 : a ^ t * a * (t + 1) = a ^ t * a * t + a ^ t * a := Nat.mul_succ _ _
            have h2 : a ^ t * a * t = a ^ t * t * a := by
              rw [Nat.mul_assoc, Nat.mul_comm a t, ← Nat.mul_assoc]
            omega
      _ ≤ ((a + 1) ^ t * a) * a + (a + 1) ^ t * a :=
            Nat.add_le_add (Nat.mul_le_mul_right a ih) (Nat.mul_le_mul_right a hpow)
      _ = (a + 1) ^ (t + 1) * a := by
            rw [Nat.pow_succ]
            have h3 : ((a + 1) ^ t * a) * a + (a + 1) ^ t * a = ((a + 1) ^ t * a + (a + 1) ^ t) * a := by
              rw [Nat.add_mul]
            have h4 : (a + 1) ^ t * (a + 1) = (a + 1) ^ t * a + (a + 1) ^ t := Nat.mul_succ _ _
            rw [h3, ← h4]

/-- Exact `Nat` Archimedean power gap: whenever `a < b`, `(a / b)^t` beats any multiplier `K`. -/
theorem exists_pow_gap (a b K : Nat) (h : a < b) : ∃ t : Nat, a ^ t * K < b ^ t := by
  cases a with
  | zero =>
    refine ⟨1, ?_⟩
    simp only [Nat.pow_one, Nat.zero_mul]
    exact h
  | succ a' =>
    let a := a' + 1
    have ha : 0 < a := Nat.succ_pos a'
    have hab : a + 1 ≤ b := h
    refine ⟨a * K + 1, ?_⟩
    have h1 : a ^ (a * K + 1) * (a * K) < a ^ (a * K + 1) * (a * K + 1) :=
      Nat.mul_lt_mul_of_pos_left (Nat.lt_succ_self (a * K)) (Nat.pow_pos ha)
    have h2 : a ^ (a * K + 1) * (a * K + 1) ≤ (a + 1) ^ (a * K + 1) * a :=
      nat_pow_linear_bound a (a * K + 1)
    have h3 : (a + 1) ^ (a * K + 1) * a ≤ b ^ (a * K + 1) * a :=
      Nat.mul_le_mul_right a (Nat.pow_le_pow_left hab (a * K + 1))
    have hlt : (a ^ (a * K + 1) * K) * a < b ^ (a * K + 1) * a := by
      have hcomm : (a ^ (a * K + 1) * K) * a = a ^ (a * K + 1) * (a * K) := by
        rw [Nat.mul_assoc, Nat.mul_comm K a]
      rw [hcomm]
      exact Nat.lt_of_lt_of_le h1 (Nat.le_trans h2 h3)
    exact Nat.lt_of_mul_lt_mul_right hlt

/-- Triangle inequality on `Int` via `natAbs`. -/
theorem int_natAbs_sub_triangle (x y z : Int) :
    (x - z).natAbs ≤ (x - y).natAbs + (y - z).natAbs := by
  have heq : x - z = (x - y) + (y - z) := by omega
  rw [heq]
  exact Int.natAbs_add_le (x - y) (y - z)

/-! ## Section 2: Dobrushin / Non-Backtracking Contraction Certificate -/

/-- Repeated application of a message-passing operator `T`. -/
def iterate {α : Type} (T : α → α) : Nat → α → α
  | 0, x => x
  | t + 1, x => T (iterate T t x)

theorem iterate_fixed {α : Type} (T : α → α) (x : α) (h : T x = x) (t : Nat) :
    iterate T t x = x := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [iterate, ih, h]

/-- Integer-scaled weighted `ℓ_∞` contraction certificate for a nonnegative operator `M / den`.
    Setting `w = fun _ => 1` recovers unweighted Dobrushin row-sum contraction `∑_j M_{ij} ≤ num < den`.
    General positive integer weights `w > 0` certify the Collatz–Wielandt spectral bound `ρ(M) ≤ num/den < 1`. -/
structure ContractionCert (m : Nat) where
  M : Fin m → Fin m → Nat
  w : Fin m → Nat
  num : Nat
  den : Nat
  hw_pos : ∀ i, 0 < w i
  hden_pos : 0 < den
  hcontr : num < den
  hrow : ∀ i, finSum m (fun j => M i j * w j) ≤ num * w i

/-- Construct an unweighted Dobrushin `ℓ_∞` certificate (`w_i = 1`) from row-sum bounds. -/
def mkUnweightedCert {m : Nat} (M : Fin m → Fin m → Nat) (num den : Nat)
    (hden_pos : 0 < den) (hcontr : num < den)
    (hrow : ∀ i, finSum m (fun j => M i j) ≤ num) : ContractionCert m where
  M := M
  w := fun _ => 1
  num := num
  den := den
  hw_pos := fun _ => Nat.zero_lt_one
  hden_pos := hden_pos
  hcontr := hcontr
  hrow := fun i => by
    simpa [Nat.mul_one] using hrow i

/-- Coordinatewise Lipschitz domination of a message-passing update `T` by `(M, den)`. -/
def LipschitzDom (m : Nat) (M : Fin m → Fin m → Nat) (den : Nat)
    (T : (Fin m → Int) → (Fin m → Int)) : Prop :=
  ∀ x y : Fin m → Int, ∀ i : Fin m,
    den * (T x i - T y i).natAbs ≤ finSum m (fun j => M i j * (x j - y j).natAbs)

/-- Theorem 1: One-step weighted `ℓ_∞` contraction under `ContractionCert`. -/
theorem weighted_one_step_contraction {m : Nat} (cert : ContractionCert m)
    (T : (Fin m → Int) → (Fin m → Int))
    (hLip : LipschitzDom m cert.M cert.den T)
    (x y : Fin m → Int) (S R : Nat)
    (hxy : ∀ j, S * (x j - y j).natAbs ≤ R * cert.w j) :
    ∀ i, (cert.den * S) * (T x i - T y i).natAbs ≤ (cert.num * R) * cert.w i := by
  intro i
  have h1 : S * (cert.den * (T x i - T y i).natAbs) ≤
      S * finSum m (fun j => cert.M i j * (x j - y j).natAbs) :=
    Nat.mul_le_mul_left S (hLip x y i)
  have h2 : S * finSum m (fun j => cert.M i j * (x j - y j).natAbs) =
      finSum m (fun j => cert.M i j * (S * (x j - y j).natAbs)) := by
    rw [← finSum_mul_left]
    congr 1
    funext j
    rw [Nat.mul_left_comm]
  have h3 : finSum m (fun j => cert.M i j * (S * (x j - y j).natAbs)) ≤
      finSum m (fun j => cert.M i j * (R * cert.w j)) :=
    finSum_le_finSum (fun j => Nat.mul_le_mul_left (cert.M i j) (hxy j))
  have h4 : finSum m (fun j => cert.M i j * (R * cert.w j)) =
      R * finSum m (fun j => cert.M i j * cert.w j) := by
    rw [← finSum_mul_left]
    congr 1
    funext j
    rw [Nat.mul_left_comm]
  have h5 : R * finSum m (fun j => cert.M i j * cert.w j) ≤ R * (cert.num * cert.w i) :=
    Nat.mul_le_mul_left R (cert.hrow i)
  have hL : (cert.den * S) * (T x i - T y i).natAbs = S * (cert.den * (T x i - T y i).natAbs) := by
    rw [Nat.mul_comm cert.den S, Nat.mul_assoc]
  have hR : R * (cert.num * cert.w i) = (cert.num * R) * cert.w i := by
    rw [← Nat.mul_assoc, Nat.mul_comm R cert.num]
  rw [hL, ← hR]
  exact Nat.le_trans h1 (by rw [h2]; exact Nat.le_trans h3 (by rw [h4]; exact h5))

/-- Theorem 2: Unweighted Dobrushin one-step `ℓ_∞` contraction (special case `w = 1`, `S = 1`). -/
theorem unweighted_one_step_contraction {m : Nat} (M : Fin m → Fin m → Nat) (num den : Nat)
    (hden_pos : 0 < den) (hcontr : num < den)
    (hrow : ∀ i, finSum m (fun j => M i j) ≤ num)
    (T : (Fin m → Int) → (Fin m → Int))
    (hLip : LipschitzDom m M den T)
    (x y : Fin m → Int) (D : Nat)
    (hxy : ∀ j, (x j - y j).natAbs ≤ D) :
    ∀ i, den * (T x i - T y i).natAbs ≤ num * D := by
  let cert := mkUnweightedCert M num den hden_pos hcontr hrow
  have h := weighted_one_step_contraction cert T hLip x y 1 D (fun j => by simpa [cert, mkUnweightedCert] using hxy j)
  intro i
  simpa [cert, mkUnweightedCert] using h i

/-- Theorem 3: `t`-step geometric weighted `ℓ_∞` contraction. -/
theorem weighted_iter_contraction {m : Nat} (cert : ContractionCert m)
    (T : (Fin m → Int) → (Fin m → Int))
    (hLip : LipschitzDom m cert.M cert.den T)
    (x y : Fin m → Int) (S R : Nat)
    (hxy : ∀ j, S * (x j - y j).natAbs ≤ R * cert.w j) :
    ∀ t i, (cert.den ^ t * S) * (iterate T t x i - iterate T t y i).natAbs ≤
           (cert.num ^ t * R) * cert.w i := by
  intro t
  induction t with
  | zero =>
    intro i
    simpa [iterate] using hxy i
  | succ t ih =>
    intro i
    have hstep := weighted_one_step_contraction cert T hLip
      (iterate T t x) (iterate T t y) (cert.den ^ t * S) (cert.num ^ t * R) ih i
    have hL : cert.den * (cert.den ^ t * S) = cert.den ^ (t + 1) * S := by
      rw [Nat.pow_succ, Nat.mul_comm (cert.den ^ t) cert.den, Nat.mul_assoc]
    have hR : cert.num * (cert.num ^ t * R) = cert.num ^ (t + 1) * R := by
      rw [Nat.pow_succ, Nat.mul_comm (cert.num ^ t) cert.num, Nat.mul_assoc]
    simpa only [iterate, hL, hR] using hstep

/-- Theorem 4: Uniqueness of the BP fixed point outside the exceptional locus `Z = {ρ(M) ≥ 1}`. -/
theorem fixed_point_unique {m : Nat} (cert : ContractionCert m)
    (T : (Fin m → Int) → (Fin m → Int))
    (hLip : LipschitzDom m cert.M cert.den T)
    (x y : Fin m → Int) (hx : T x = x) (hy : T y = y) :
    x = y := by
  funext i
  let D := finMax m (fun j => (x j - y j).natAbs)
  have hxy : ∀ j, 1 * (x j - y j).natAbs ≤ D * cert.w j := by
    intro j
    rw [Nat.one_mul]
    have h1 : (x j - y j).natAbs ≤ D := le_finMax (fun k => (x k - y k).natAbs) j
    have h2 : D ≤ D * cert.w j := Nat.le_mul_of_pos_right D (cert.hw_pos j)
    exact Nat.le_trans h1 h2
  have hdist : (x i - y i).natAbs = 0 := by
    rcases Nat.eq_zero_or_pos (x i - y i).natAbs with hzero | hpos
    · exact hzero
    · rcases exists_pow_gap cert.num cert.den (D * cert.w i) cert.hcontr with ⟨t, ht⟩
      have hiter := weighted_iter_contraction cert T hLip x y 1 D hxy t i
      rw [iterate_fixed T x hx t, iterate_fixed T y hy t, Nat.mul_one] at hiter
      have hle1 : cert.den ^ t ≤ cert.den ^ t * (x i - y i).natAbs :=
        Nat.le_mul_of_pos_right (cert.den ^ t) hpos
      have hle2 : cert.den ^ t * (x i - y i).natAbs ≤ cert.num ^ t * (D * cert.w i) := by
        simpa [Nat.mul_assoc] using hiter
      exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_le_of_lt (Nat.le_trans hle1 hle2) ht))
  have hsub : x i - y i = 0 := Int.natAbs_eq_zero.mp hdist
  omega

/-- Theorem 5: Exact Banach a posteriori residual error bound `B` to the unique fixed point.
    If `T x* = x*` and one-step residual satisfies `|(T x)_j - x_j| ≤ Δ * w_j`, then
    `(den - num) * |x_i - x*_i| ≤ den * Δ * w_i` for every coordinate `i`. -/
theorem a_posteriori_fixed_point_bound {m : Nat} (cert : ContractionCert m)
    (T : (Fin m → Int) → (Fin m → Int))
    (hLip : LipschitzDom m cert.M cert.den T)
    (x xStar : Fin m → Int) (hfix : T xStar = xStar) (delta : Nat)
    (hres : ∀ j, (T x j - x j).natAbs ≤ delta * cert.w j) :
    ∀ i, (cert.den - cert.num) * (x i - xStar i).natAbs ≤ cert.den * delta * cert.w i := by
  intro i
  cases m with
  | zero => exact Fin.elim0 i
  | succ m' =>
    let W := finProd (m' + 1) cert.w
    have hWpos : 0 < W := finProd_pos cert.hw_pos
    have hdiv : ∀ j, cert.w j ∣ W := fun j => dvd_finProd cert.w j
    let q : Fin (m' + 1) → Nat := fun j => (x j - xStar j).natAbs * (W / cert.w j)
    have hq_eq : ∀ j, q j * cert.w j = W * (x j - xStar j).natAbs := by
      intro j
      dsimp only [q]
      rw [Nat.mul_assoc, Nat.div_mul_cancel (hdiv j), Nat.mul_comm]
    let Q := finMax (m' + 1) q
    have hbound_all : ∀ j, W * (x j - xStar j).natAbs ≤ Q * cert.w j := by
      intro j
      rw [← hq_eq j]
      exact Nat.mul_le_mul_right (cert.w j) (le_finMax q j)
    rcases exists_eq_finMax (Nat.succ_pos m') q with ⟨i0, hi0⟩
    have htri : (x i0 - xStar i0).natAbs ≤
        (x i0 - T x i0).natAbs + (T x i0 - T xStar i0).natAbs := by
      rw [hfix]
      exact int_natAbs_sub_triangle (x i0) (T x i0) (xStar i0)
    have hsym : (x i0 - T x i0).natAbs = (T x i0 - x i0).natAbs := by
      have : x i0 - T x i0 = -(T x i0 - x i0) := by omega
      rw [this, Int.natAbs_neg]
    have hstep : cert.den * (x i0 - xStar i0).natAbs ≤
        cert.den * (delta * cert.w i0) + finSum (m' + 1) (fun j => cert.M i0 j * (x j - xStar j).natAbs) := by
      have hm := Nat.mul_le_mul_left cert.den htri
      rw [Nat.mul_add, hsym] at hm
      exact Nat.le_trans hm (Nat.add_le_add (Nat.mul_le_mul_left cert.den (hres i0)) (hLip x xStar i0))
    have hWstep : cert.den * (W * (x i0 - xStar i0).natAbs) ≤
        W * (cert.den * delta * cert.w i0) + cert.num * Q * cert.w i0 := by
      have hmul := Nat.mul_le_mul_left W hstep
      rw [Nat.mul_add] at hmul
      have hLHS : W * (cert.den * (x i0 - xStar i0).natAbs) = cert.den * (W * (x i0 - xStar i0).natAbs) := by
        rw [Nat.mul_left_comm]
      have hSum1 : W * finSum (m' + 1) (fun j => cert.M i0 j * (x j - xStar j).natAbs) =
          finSum (m' + 1) (fun j => cert.M i0 j * (W * (x j - xStar j).natAbs)) := by
        rw [← finSum_mul_left]
        congr 1; funext j; rw [Nat.mul_left_comm]
      have hSum2 : finSum (m' + 1) (fun j => cert.M i0 j * (W * (x j - xStar j).natAbs)) ≤
          finSum (m' + 1) (fun j => cert.M i0 j * (Q * cert.w j)) :=
        finSum_le_finSum (fun j => Nat.mul_le_mul_left (cert.M i0 j) (hbound_all j))
      have hSum3 : finSum (m' + 1) (fun j => cert.M i0 j * (Q * cert.w j)) =
          Q * finSum (m' + 1) (fun j => cert.M i0 j * cert.w j) := by
        rw [← finSum_mul_left]
        congr 1; funext j; rw [Nat.mul_left_comm]
      have hSum4 : Q * finSum (m' + 1) (fun j => cert.M i0 j * cert.w j) ≤
          Q * (cert.num * cert.w i0) :=
        Nat.mul_le_mul_left Q (cert.hrow i0)
      have hSum5 : Q * (cert.num * cert.w i0) = cert.num * Q * cert.w i0 := by
        rw [← Nat.mul_assoc, Nat.mul_comm Q cert.num]
      rw [← hLHS]
      have hRHS1 : W * (cert.den * (delta * cert.w i0)) = W * (cert.den * delta * cert.w i0) := by
        rw [Nat.mul_assoc cert.den delta (cert.w i0)]
      rw [hRHS1] at hmul
      exact Nat.le_trans hmul (Nat.add_le_add_left
        (by rw [hSum1]; exact Nat.le_trans hSum2 (by rw [hSum3, ← hSum5]; exact hSum4)) _)
    have hQeq : W * (x i0 - xStar i0).natAbs = Q * cert.w i0 := by
      rw [← hq_eq i0, hi0]
    rw [hQeq] at hWstep
    have hkey_w : ((cert.den - cert.num) * Q) * cert.w i0 ≤ (W * (cert.den * delta)) * cert.w i0 := by
      have hsub_mul : (cert.den - cert.num) * Q + cert.num * Q = cert.den * Q := by
        rw [← Nat.add_mul, Nat.sub_add_cancel (Nat.le_of_lt cert.hcontr)]
      have hadd : ((cert.den - cert.num) * Q) * cert.w i0 + cert.num * Q * cert.w i0 =
          cert.den * (Q * cert.w i0) := by
        rw [← Nat.add_mul, hsub_mul, Nat.mul_assoc]
      have hWstep' : cert.den * (Q * cert.w i0) ≤
          (W * (cert.den * delta)) * cert.w i0 + cert.num * Q * cert.w i0 := by
        simpa only [Nat.mul_assoc] using hWstep
      omega
    have hQ_le : (cert.den - cert.num) * Q ≤ W * (cert.den * delta) :=
      Nat.le_of_mul_le_mul_right hkey_w (cert.hw_pos i0)
    have hfinal_W : W * ((cert.den - cert.num) * (x i - xStar i).natAbs) ≤
        W * (cert.den * delta * cert.w i) := by
      calc
        W * ((cert.den - cert.num) * (x i - xStar i).natAbs)
            = (cert.den - cert.num) * (W * (x i - xStar i).natAbs) := by rw [Nat.mul_left_comm]
        _ ≤ (cert.den - cert.num) * (Q * cert.w i) :=
              Nat.mul_le_mul_left (cert.den - cert.num) (hbound_all i)
        _ = ((cert.den - cert.num) * Q) * cert.w i := by rw [Nat.mul_assoc]
        _ ≤ (W * (cert.den * delta)) * cert.w i := Nat.mul_le_mul_right (cert.w i) hQ_le
        _ = W * (cert.den * delta * cert.w i) := by rw [Nat.mul_assoc]
    exact Nat.le_of_mul_le_mul_left hfinal_W hWpos

/-- Theorem 6: Explicit finite-step error bound `B(t)` after `t` message-passing iterations. -/
theorem finite_step_error_bound {m : Nat} (cert : ContractionCert m)
    (T : (Fin m → Int) → (Fin m → Int))
    (hLip : LipschitzDom m cert.M cert.den T)
    (x0 xStar : Fin m → Int) (hfix : T xStar = xStar) (delta0 : Nat)
    (hres0 : ∀ j, (T x0 j - x0 j).natAbs ≤ delta0 * cert.w j) :
    ∀ t i,
      (cert.den ^ t * (cert.den - cert.num)) * (iterate T t x0 i - xStar i).natAbs ≤
      (cert.num ^ t * (cert.den * delta0)) * cert.w i := by
  have h0 := a_posteriori_fixed_point_bound cert T hLip x0 xStar hfix delta0 hres0
  intro t i
  have h := weighted_iter_contraction cert T hLip x0 xStar (cert.den - cert.num) (cert.den * delta0) h0 t i
  rw [iterate_fixed T xStar hfix t] at h
  exact h

/-- Theorem 7: Half-damped BP contraction preservation (matches `fg.loopy_bp(damping=0.5)`).
    If `T` is `(num / den)`-contractive (`num < den`), any 1/2-damped update `T_d` satisfying
    `2 * |T_d x i - T_d y i| ≤ |x i - y i| + |T x i - T y i|` is strictly contractive with
    effective factor `(den + num) / (2 * den) < 1`. -/
theorem damped_operator_contraction {m : Nat} (cert : ContractionCert m)
    (T T_d : (Fin m → Int) → (Fin m → Int))
    (hLip : LipschitzDom m cert.M cert.den T)
    (hdamp : ∀ x y i, 2 * (T_d x i - T_d y i).natAbs ≤
      (x i - y i).natAbs + (T x i - T y i).natAbs)
    (x y : Fin m → Int) (S R : Nat)
    (hxy : ∀ j, S * (x j - y j).natAbs ≤ R * cert.w j) :
    (cert.den + cert.num < 2 * cert.den) ∧
    (∀ i, (2 * cert.den * S) * (T_d x i - T_d y i).natAbs ≤
          ((cert.den + cert.num) * R) * cert.w i) := by
  constructor
  · have := cert.hcontr; omega
  · intro i
    have hT := weighted_one_step_contraction cert T hLip x y S R hxy i
    have hX : (cert.den * S) * (x i - y i).natAbs ≤ (cert.den * R) * cert.w i := by
      have hm := Nat.mul_le_mul_left cert.den (hxy i)
      simpa only [Nat.mul_assoc] using hm
    have hD := Nat.mul_le_mul_left (cert.den * S) (hdamp x y i)
    have hL : (cert.den * S) * (2 * (T_d x i - T_d y i).natAbs) =
        (2 * cert.den * S) * (T_d x i - T_d y i).natAbs := by
      rw [Nat.mul_left_comm, ← Nat.mul_assoc, Nat.mul_assoc 2 cert.den S]
    have hR : (cert.den * R) * cert.w i + (cert.num * R) * cert.w i =
        ((cert.den + cert.num) * R) * cert.w i := by
      rw [← Nat.add_mul, ← Nat.add_mul]
    rw [hL, Nat.mul_add] at hD
    rw [← hR]
    exact Nat.le_trans hD (Nat.add_le_add hX hT)

/-! ## Section 3: CHS-01 Directed `(Z, B)` Regime-Patch Algebra & Safe Routing -/

/-- A certified CHS-01 regime patch `(U, B)` on graph universe `G` with error metric `err`. -/
structure RegimePatch (G : Type) (err : G → Nat) where
  safe : G → Prop
  bound : Nat
  sound : ∀ g, safe g → err g ≤ bound

/-- Residual exceptional locus `Z = G \ U` of a certified patch. -/
def exceptionalLocus {G : Type} {err : G → Nat} (p : RegimePatch G err) (g : G) : Prop :=
  ¬ p.safe g

/-- Theorem 8: Directed `(Z, B)` Regime-Patch Join Lemma.
    Joining `(U₁, B₁)` and `(U₂, B₂)` produces `(U₁ ∪ U₂, max B₁ B₂)`. -/
def regimePatchJoin {G : Type} {err : G → Nat}
    (p₁ p₂ : RegimePatch G err) : RegimePatch G err where
  safe := fun g => p₁.safe g ∨ p₂.safe g
  bound := Nat.max p₁.bound p₂.bound
  sound := fun g h => by
    rcases h with h1 | h2
    · exact Nat.le_trans (p₁.sound g h1) (Nat.le_max_left _ _)
    · exact Nat.le_trans (p₂.sound g h2) (Nat.le_max_right _ _)

/-- Theorem 9: Joining patches intersects their residual exceptional loci `Z(p₁ ∪ p₂) ↔ Z(p₁) ∧ Z(p₂)`. -/
theorem regime_patch_join_locus {G : Type} {err : G → Nat}
    (p₁ p₂ : RegimePatch G err) (g : G) :
    exceptionalLocus (regimePatchJoin p₁ p₂) g ↔
      (exceptionalLocus p₁ g ∧ exceptionalLocus p₂ g) := by
  simp only [exceptionalLocus, regimePatchJoin]
  constructor
  · intro h
    exact ⟨fun h1 => h (Or.inl h1), fun h2 => h (Or.inr h2)⟩
  · intro ⟨h1, h2⟩ hor
    rcases hor with a | b
    · exact h1 a
    · exact h2 b

/-- Theorem 10: Commutativity and associativity of regime-patch join on safe sets and bounds. -/
theorem regime_patch_join_comm_safe {G : Type} {err : G → Nat}
    (p₁ p₂ : RegimePatch G err) (g : G) :
    (regimePatchJoin p₁ p₂).safe g ↔ (regimePatchJoin p₂ p₁).safe g := by
  simp only [regimePatchJoin, Or.comm]

theorem regime_patch_join_bound_comm {G : Type} {err : G → Nat}
    (p₁ p₂ : RegimePatch G err) :
    (regimePatchJoin p₁ p₂).bound = (regimePatchJoin p₂ p₁).bound := by
  simp only [regimePatchJoin, Nat.max_comm]

theorem regime_patch_join_assoc_safe {G : Type} {err : G → Nat}
    (p₁ p₂ p₃ : RegimePatch G err) (g : G) :
    (regimePatchJoin (regimePatchJoin p₁ p₂) p₃).safe g ↔
    (regimePatchJoin p₁ (regimePatchJoin p₂ p₃)).safe g := by
  simp only [regimePatchJoin, or_assoc]

/-- Empty regime patch `(∅, 0)` (universal exceptional locus `Z = G`). -/
def emptyPatch (G : Type) (err : G → Nat) : RegimePatch G err where
  safe := fun _ => False
  bound := 0
  sound := fun _ h => False.elim h

/-- Theorem 11: Finite atlas fold over a list of certified regime patches. -/
def regimePatchAtlas {G : Type} {err : G → Nat} :
    List (RegimePatch G err) → RegimePatch G err
  | [] => emptyPatch G err
  | p :: ps => regimePatchJoin p (regimePatchAtlas ps)

theorem regime_patch_atlas_sound {G : Type} {err : G → Nat}
    (ps : List (RegimePatch G err)) (g : G)
    (h : ∃ p, p ∈ ps ∧ p.safe g) :
    (regimePatchAtlas ps).safe g ∧ err g ≤ (regimePatchAtlas ps).bound := by
  induction ps with
  | nil =>
    rcases h with ⟨_, hmem, _⟩
    cases hmem
  | cons p ps ih =>
    rcases h with ⟨q, hmem, hsafe⟩
    have hjoin : (regimePatchAtlas (p :: ps)).safe g := by
      simp only [regimePatchAtlas, regimePatchJoin]
      cases hmem with
      | head => exact Or.inl hsafe
      | tail _ htail => exact Or.inr (ih ⟨q, htail, hsafe⟩).1
    exact ⟨hjoin, (regimePatchAtlas (p :: ps)).sound g hjoin⟩

/-- Theorem 12: Zero false-safe routing soundness.
    Routing `g ∉ Z` to fast BP and `g ∈ Z` to exact (error 0) guarantees error `≤ B` everywhere
    and zero false-safe escapes. -/
theorem safe_router_zero_false_safe {G : Type} {err : G → Nat}
    (p : RegimePatch G err) (isSafe : G → Bool)
    (hcert : ∀ g, isSafe g = true → p.safe g) :
    (∀ g, (if isSafe g then err g else 0) ≤ p.bound) ∧
    (¬ ∃ g, isSafe g = true ∧ p.bound < err g) := by
  constructor
  · intro g
    cases h : isSafe g with
    | false => exact Nat.zero_le p.bound
    | true => exact p.sound g (hcert g h)
  · intro ⟨g, htrue, hgt⟩
    have hle := p.sound g (hcert g htrue)
    exact Nat.not_lt_of_ge hle hgt

/-- Theorem 13: Spectral-contraction bridge into CHS-01 `RegimePatch`.
    Any family of message-passing systems with a uniform `ContractionCert` and bounded
    one-step residual `Δ` forms a certified safe regime patch outside `Z = {ρ(M) ≥ 1}`. -/
structure BPInstance (m : Nat) where
  T : (Fin m → Int) → (Fin m → Int)
  x : Fin m → Int
  xStar : Fin m → Int
  hfix : T xStar = xStar
  target : Fin m

def bpCoordErr {m : Nat} (inst : BPInstance m) : Nat :=
  (inst.x inst.target - inst.xStar inst.target).natAbs

def spectralRegimePatch (m num den delta Wmax : Nat) :
    RegimePatch (BPInstance m) (fun inst => (den - num) * bpCoordErr inst) where
  safe := fun inst =>
    ∃ (cert : ContractionCert m),
      cert.num = num ∧ cert.den = den ∧
      LipschitzDom m cert.M cert.den inst.T ∧
      (∀ j, (inst.T inst.x j - inst.x j).natAbs ≤ delta * cert.w j) ∧
      cert.w inst.target ≤ Wmax
  bound := den * delta * Wmax
  sound := fun inst h => by
    rcases h with ⟨cert, hnum, hden_eq, hLip, hres, hw⟩
    have hb := a_posteriori_fixed_point_bound cert inst.T hLip inst.x inst.xStar inst.hfix delta hres inst.target
    rw [hnum, hden_eq] at hb
    exact Nat.le_trans hb (Nat.mul_le_mul_left (den * delta) hw)

/-! ## Section 4: Non-Contractive Escape Witnesses Inside `Z = {ρ(M) ≥ 1}` -/

/-- Witness A: Frustrated odd 3-cycle message-passing operator (`ρ(M) = 1 ∈ Z`).
    Two ferromagnetic couplings `(+1, +1)` and one antiferromagnetic coupling `(-1)`. -/
def T_frust (x : Fin 3 → Int) : Fin 3 → Int
  | ⟨0, _⟩ => -(x ⟨2, by decide⟩)
  | ⟨1, _⟩ => x ⟨0, by decide⟩
  | ⟨2, _⟩ => x ⟨1, by decide⟩

/-- Initial uniform nonzero state `(c, c, c)` on the frustrated 3-cycle. -/
def x0_frust (c : Int) : Fin 3 → Int := fun _ => c

theorem frustrated_cycle_three_step (c : Int) :
    iterate T_frust 3 (x0_frust c) = fun _ => -c := by
  funext i
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => rfl

theorem frustrated_cycle_six_step (c : Int) :
    iterate T_frust 6 (x0_frust c) = x0_frust c := by
  funext i
  match i with
  | ⟨0, _⟩ => simp [iterate, T_frust, x0_frust]
  | ⟨1, _⟩ => simp [iterate, T_frust, x0_frust]
  | ⟨2, _⟩ => simp [iterate, T_frust, x0_frust]

theorem iterate_add {α : Type} (f : α → α) (a b : Nat) (x : α) :
    iterate f (a + b) x = iterate f b (iterate f a x) := by
  induction b with
  | zero => rfl
  | succ b ih =>
    change iterate f ((a + b) + 1) x = f (iterate f b (iterate f a x))
    rw [iterate, ih]

theorem frustrated_cycle_six_mul (c : Int) (k : Nat) :
    iterate T_frust (6 * k) (x0_frust c) = x0_frust c := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hadd : 6 * (k + 1) = 6 * k + 6 := by omega
    rw [hadd, iterate_add, ih]
    exact frustrated_cycle_six_step c

/-- Theorem 14: On the frustrated 3-cycle (`ρ = 1 ∈ Z`), every trajectory from `(c, c, c)`
    with `c ≠ 0` oscillates permanently (never reaches a fixed point at any multiple of 6). -/
theorem frustrated_cycle_oscillates (c : Int) (hc : c ≠ 0) (k : Nat) :
    iterate T_frust (6 * k + 3) (x0_frust c) ⟨0, by decide⟩ ≠
    iterate T_frust (6 * k) (x0_frust c) ⟨0, by decide⟩ := by
  rw [iterate_add, frustrated_cycle_six_mul c k, frustrated_cycle_three_step c]
  simp only [x0_frust]
  omega

/-- Theorem 15: No weighted contraction certificate `ContractionCert 3` of ANY positive weight
    vector `w` and ANY `num < den` can dominate the frustrated 3-cycle `T_frust`. -/
theorem frustrated_cycle_no_contraction_cert :
    ¬ ∃ (cert : ContractionCert 3), LipschitzDom 3 cert.M cert.den T_frust := by
  rintro ⟨cert, hLip⟩
  let x := x0_frust 1
  let y : Fin 3 → Int := fun _ => 0
  have hy_fix : T_frust y = y := by
    funext i
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl
    | ⟨2, _⟩ => rfl
  have hxy : ∀ j : Fin 3, 1 * (x j - y j).natAbs ≤ 1 * cert.w j := by
    intro j
    have : (x j - y j).natAbs = 1 := by simp [x, y, x0_frust]
    rw [this, Nat.one_mul, Nat.one_mul]
    exact cert.hw_pos j
  rcases exists_pow_gap cert.num cert.den (cert.w ⟨0, by decide⟩) cert.hcontr with ⟨t, ht⟩
  have hmul_lt : cert.num ^ (6 * t) * cert.w ⟨0, by decide⟩ < cert.den ^ (6 * t) := by
    cases t with
    | zero =>
      simp only [Nat.pow_zero, Nat.one_mul] at ht
      have hw := cert.hw_pos ⟨0, by decide⟩
      omega
    | succ t' =>
      let m1 := t' + 1
      let m5 := 5 * m1
      have hdiff : 6 * m1 = m1 + m5 := by omega
      have ht' : cert.num ^ m1 * cert.w ⟨0, by decide⟩ < cert.den ^ m1 := ht
      have hle_tail : cert.num ^ m5 ≤ cert.den ^ m5 :=
        Nat.pow_le_pow_left (Nat.le_of_lt cert.hcontr) m5
      have hpos_den : 0 < cert.den ^ m5 := Nat.pow_pos cert.hden_pos
      have hstep : cert.num ^ (m1 + m5) * cert.w ⟨0, by decide⟩ < cert.den ^ (m1 + m5) := by
        rw [Nat.pow_add cert.num m1 m5, Nat.pow_add cert.den m1 m5]
        calc
          cert.num ^ m1 * cert.num ^ m5 * cert.w ⟨0, by decide⟩
              = (cert.num ^ m1 * cert.w ⟨0, by decide⟩) * cert.num ^ m5 := by
                rw [Nat.mul_right_comm]
          _ ≤ (cert.num ^ m1 * cert.w ⟨0, by decide⟩) * cert.den ^ m5 :=
                Nat.mul_le_mul_left _ hle_tail
          _ < cert.den ^ m1 * cert.den ^ m5 :=
                Nat.mul_lt_mul_of_pos_right ht' hpos_den
      simpa only [← hdiff] using hstep
  have hiter := weighted_iter_contraction cert T_frust hLip x y 1 1 hxy (6 * t) ⟨0, by decide⟩
  rw [frustrated_cycle_six_mul 1 t, iterate_fixed T_frust y hy_fix (6 * t)] at hiter
  have hval : (x ⟨0, by decide⟩ - y ⟨0, by decide⟩).natAbs = 1 := by simp [x, y, x0_frust]
  rw [hval, Nat.mul_one, Nat.mul_one, Nat.mul_one] at hiter
  exact Nat.lt_irrefl _ (Nat.lt_of_le_of_lt hiter hmul_lt)

/-- Symmetric integer saturation clamp `[-B, +B]`. -/
def clamp (B : Nat) (z : Int) : Int :=
  if z > (B : Int) then (B : Int)
  else if z < -(B : Int) then -(B : Int)
  else z

/-- Witness B: Saturated ferromagnetic 2-cycle (`ρ(M) = 2 > 1 ∈ Z`, spontaneous bifurcation). -/
def T_ferro (B : Nat) (x : Fin 2 → Int) : Fin 2 → Int
  | ⟨0, _⟩ => clamp B (2 * x ⟨1, by decide⟩)
  | ⟨1, _⟩ => clamp B (2 * x ⟨0, by decide⟩)

/-- Theorem 16: For any `B > 0`, the ferromagnetic 2-cycle in `Z` admits three pairwise distinct
    fixed points `(-B, -B)`, `(0, 0)`, and `(+B, +B)`. -/
theorem ferromagnetic_loop_three_fixed_points (B : Nat) (hB : 0 < B) :
    let xNeg : Fin 2 → Int := fun _ => -(B : Int)
    let xZero : Fin 2 → Int := fun _ => 0
    let xPos : Fin 2 → Int := fun _ => (B : Int)
    T_ferro B xNeg = xNeg ∧
    T_ferro B xZero = xZero ∧
    T_ferro B xPos = xPos ∧
    xNeg ≠ xZero ∧ xZero ≠ xPos ∧ xNeg ≠ xPos := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · funext i
    match i with
    | ⟨0, _⟩ => simp only [T_ferro, clamp]; split; omega; split; rfl; omega
    | ⟨1, _⟩ => simp only [T_ferro, clamp]; split; omega; split; rfl; omega
  · funext i
    match i with
    | ⟨0, _⟩ => simp only [T_ferro, clamp]; split; omega; split; omega; rfl
    | ⟨1, _⟩ => simp only [T_ferro, clamp]; split; omega; split; omega; rfl
  · funext i
    match i with
    | ⟨0, _⟩ => simp only [T_ferro, clamp]; split; rfl; omega
    | ⟨1, _⟩ => simp only [T_ferro, clamp]; split; rfl; omega
  · intro h; have h0 := congrFun h ⟨0, by decide⟩; omega
  · intro h; have h0 := congrFun h ⟨0, by decide⟩; omega
  · intro h; have h0 := congrFun h ⟨0, by decide⟩; omega

/-- Theorem 17: Because uniqueness fails inside `Z`, NO weighted contraction certificate
    `ContractionCert 2` can dominate `T_ferro B` for any `B > 0`. -/
theorem ferromagnetic_loop_no_contraction_cert (B : Nat) (hB : 0 < B) :
    ¬ ∃ (cert : ContractionCert 2), LipschitzDom 2 cert.M cert.den (T_ferro B) := by
  rintro ⟨cert, hLip⟩
  have h3 := ferromagnetic_loop_three_fixed_points B hB
  rcases h3 with ⟨_, hZero, hPos, _, hNe, _⟩
  exact hNe (fixed_point_unique cert (T_ferro B) hLip _ _ hZero hPos)

/-! ## Section 5: Strict Separation Between Weighted Spectral and Unweighted Dobrushin Certificates -/

/-- Asymmetric 2-edge coupling matrix `M_asym / 20 = [[0, 3/2], [1/2, 0]]`, with
    unweighted row-sum norm `ρ_∞ = 3/2 > 1` yet spectral radius `ρ = √3 / 2 < 9/10 < 1`. -/
def M_asym : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨1, _⟩ => 30
  | ⟨1, _⟩, ⟨0, _⟩ => 10
  | _, _ => 0

def w_asym : Fin 2 → Nat
  | ⟨0, _⟩ => 9
  | ⟨1, _⟩ => 5

/-- Theorem 18: Weighted spectral certificates (`w > 0`) are strictly less conservative than
    unweighted Dobrushin `ℓ_∞` certificates (`w = 1`): `M_asym / 20` fails every unweighted
    contraction bound (`∑_j M_{0,j} = 30 > 20`) yet admits an exact weighted `ContractionCert`
    with `num = 18 < 20 = den` (`ρ_w = 0.9 < 1`). -/
theorem weighted_cert_strictly_stronger_than_unweighted :
    (∀ num, num < 20 → ¬ ∀ i, finSum 2 (fun j => M_asym i j) ≤ num) ∧
    (∃ cert : ContractionCert 2, cert.M = M_asym ∧ cert.den = 20 ∧ cert.num = 18) := by
  constructor
  · intro num hlt hall
    have h0 := hall ⟨0, by decide⟩
    have hsum : finSum 2 (fun j => M_asym ⟨0, by decide⟩ j) = 30 := by decide
    omega
  · refine ⟨{
      M := M_asym
      w := w_asym
      num := 18
      den := 20
      hw_pos := fun i => by
        rcases i with ⟨v, hv⟩
        match v with
        | 0 => exact Nat.zero_lt_succ 8
        | 1 => exact Nat.zero_lt_succ 4
        | v + 2 => omega
      hden_pos := by decide
      hcontr := by decide
      hrow := fun i => by
        rcases i with ⟨v, hv⟩
        match v with
        | 0 =>
          change finSum 2 (fun j => M_asym ⟨0, by decide⟩ j * w_asym j) ≤ 18 * w_asym ⟨0, by decide⟩
          decide
        | 1 =>
          change finSum 2 (fun j => M_asym ⟨1, by decide⟩ j * w_asym j) ≤ 18 * w_asym ⟨1, by decide⟩
          decide
        | v + 2 => omega
    }, rfl, rfl, rfl⟩

/-- Theorem 19: Acyclic (strictly lower-triangular) non-backtracking coupling operators
    — corresponding to trees, chains, and stars in topological order — ALWAYS admit an
    exact positive-gauge `ContractionCert` with arbitrarily strong contraction ratio
    `1 / den < 1`, regardless of how large the unweighted row sums `∑_j M_{ij}` are. -/
theorem acyclic_nonbacktracking_admits_contraction_cert {m : Nat}
    (M : Fin m → Fin m → Nat) (den : Nat) (hden : 1 < den)
    (hacyc : ∀ i j : Fin m, i.val ≤ j.val → M i j = 0) :
    ∃ cert : ContractionCert m, cert.M = M ∧ cert.num = 1 ∧ cert.den = den := by
  let K := finMax m (fun i => finSum m (fun j => M i j))
  let B := K + 1
  have hBpos : 0 < B := Nat.succ_pos K
  let w : Fin m → Nat := fun i => B ^ i.val
  have hw_pos : ∀ i : Fin m, 0 < w i := fun i => Nat.pow_pos hBpos
  have hrow : ∀ i : Fin m, finSum m (fun j => M i j * w j) ≤ 1 * w i := by
    intro i
    rw [Nat.one_mul]
    rcases i with ⟨iv, hiv⟩
    cases iv with
    | zero =>
      have hzero : ∀ j : Fin m, M ⟨0, hiv⟩ j * w j = 0 := by
        intro j
        have hm : M ⟨0, hiv⟩ j = 0 := hacyc ⟨0, hiv⟩ j (Nat.zero_le j.val)
        simp [hm]
      have hsum0 : finSum m (fun j => M ⟨0, hiv⟩ j * w j) ≤ finSum m (fun _ => 0) :=
        finSum_le_finSum (fun j => by rw [hzero j]; exact Nat.le_refl 0)
      rw [finSum_zero] at hsum0
      exact Nat.le_trans hsum0 (Nat.zero_le _)
    | succ k =>
      have hterm : ∀ j : Fin m, M ⟨k + 1, hiv⟩ j * w j ≤ M ⟨k + 1, hiv⟩ j * B ^ k := by
        intro j
        rcases Nat.lt_or_ge j.val (k + 1) with hlt | hge
        · have hle : j.val ≤ k := Nat.le_of_lt_succ hlt
          have hpow : B ^ j.val ≤ B ^ k := Nat.pow_le_pow_right hBpos hle
          exact Nat.mul_le_mul_left (M ⟨k + 1, hiv⟩ j) hpow
        · have hm : M ⟨k + 1, hiv⟩ j = 0 := hacyc ⟨k + 1, hiv⟩ j hge
          simp [hm]
      have h1 : finSum m (fun j => M ⟨k + 1, hiv⟩ j * w j) ≤
          finSum m (fun j => M ⟨k + 1, hiv⟩ j * B ^ k) :=
        finSum_le_finSum hterm
      rw [finSum_mul_right] at h1
      have h2 : finSum m (fun j => M ⟨k + 1, hiv⟩ j) ≤ K :=
        le_finMax (fun r => finSum m (fun j => M r j)) ⟨k + 1, hiv⟩
      have h3 : K ≤ B := Nat.le_succ K
      have h4 : finSum m (fun j => M ⟨k + 1, hiv⟩ j) * B ^ k ≤ B * B ^ k :=
        Nat.mul_le_mul_right (B ^ k) (Nat.le_trans h2 h3)
      have h5 : B * B ^ k = B ^ (k + 1) := by
        rw [Nat.pow_succ, Nat.mul_comm]
      have h6 : finSum m (fun j => M ⟨k + 1, hiv⟩ j) * B ^ k ≤ w ⟨k + 1, hiv⟩ := by
        dsimp only [w]
        rw [← h5]
        exact h4
      exact Nat.le_trans h1 h6
  exact ⟨{
    M := M
    w := w
    num := 1
    den := den
    hw_pos := hw_pos
    hden_pos := Nat.lt_trans Nat.zero_lt_one hden
    hcontr := hden
    hrow := hrow
  }, rfl, rfl, rfl⟩

/-- Theorem 20: Directed join of two spectral regime patches `(U₁, B₁)` and `(U₂, B₂)`
    preserves certified error bounds on `U₁ ∪ U₂` and shrinks the residual locus to `Z₁ ∩ Z₂`. -/
theorem spectral_patch_join_sound {m num den delta1 delta2 W1 W2 : Nat}
    (inst : BPInstance m) :
    let p1 := spectralRegimePatch m num den delta1 W1
    let p2 := spectralRegimePatch m num den delta2 W2
    ((regimePatchJoin p1 p2).safe inst →
      (den - num) * bpCoordErr inst ≤ Nat.max (den * delta1 * W1) (den * delta2 * W2)) ∧
    (exceptionalLocus (regimePatchJoin p1 p2) inst ↔
      (exceptionalLocus p1 inst ∧ exceptionalLocus p2 inst)) := by
  intro p1 p2
  exact ⟨(regimePatchJoin p1 p2).sound inst, regime_patch_join_locus p1 p2 inst⟩

/-! ## Axiom Audit Declarations -/

#print axioms weighted_one_step_contraction
#print axioms unweighted_one_step_contraction
#print axioms weighted_iter_contraction
#print axioms fixed_point_unique
#print axioms a_posteriori_fixed_point_bound
#print axioms finite_step_error_bound
#print axioms damped_operator_contraction
#print axioms regime_patch_join_locus
#print axioms regime_patch_join_comm_safe
#print axioms regime_patch_join_bound_comm
#print axioms regime_patch_join_assoc_safe
#print axioms regime_patch_atlas_sound
#print axioms safe_router_zero_false_safe
#print axioms frustrated_cycle_oscillates
#print axioms frustrated_cycle_no_contraction_cert
#print axioms ferromagnetic_loop_three_fixed_points
#print axioms ferromagnetic_loop_no_contraction_cert
#print axioms weighted_cert_strictly_stronger_than_unweighted
#print axioms acyclic_nonbacktracking_admits_contraction_cert
#print axioms spectral_patch_join_sound

end DCF25.SpectralRegimeLocus
