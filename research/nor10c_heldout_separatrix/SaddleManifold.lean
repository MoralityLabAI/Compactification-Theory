/-
  NOR-10C: Local Hyperbolic Saddle Geometry, 2nd-Order Stable-Manifold Sylvester
  Invariance, Far-Field Quadratic Fold-Back, and CHS-01 Tube-Abstention Soundness.

  Pure Lean 4.34.1 (zero imports / zero Mathlib, zero sorry/admit, standard axioms only).

  Mechanizes four theorem families over general ordered rings / ordered fields
  (constructively witnessed by `Int` and exact rational equivalence classes `ExactRat`):
    1. Left Unstable Eigenvector Linear Amplification & Sign Invariance:
       phi_1(L^n(h)) = mu^n * phi_1(h), tangent-plane invariance, sign invariance,
       Bernoulli separation lower bound, and logarithmic escape-step lower bound.
    2. Scalar & General d-Dimensional Matrix Sylvester Quadratic-Manifold Invariance:
       mu * Q - J_s^T Q J_s = -H_yy cancels all 2nd-order drift along W^s(s*), giving
       Phi_2(F_2^n(xi, y)) = mu^n * Phi_2(xi, y) for arbitrary tangent dimension d
       (specialized to d = 11 for the frozen 12D RRC-25 GRU), uniqueness/existence
       when mu > lambda_s^2, and constructive far-field quadratic fold-back sign flip
       when a principal curvature is negative (explaining RRC-25's far-field failure of phi_2).
    3. Nonlinear Remainder & CHS-01 (Z_tau, B) Tube-Abstention Soundness:
       Outside Z_tau = {h | |phi(h)| <= tau} with (mu - 1) * tau >= eta, sign and
       outside-tube membership persist for all n, margin grows exponentially (>= tau + mu^n delta),
       zero false-basin errors occur against separated basins, coverage is antitone in tau,
       and smaller local remainders strictly shrink the minimal sound tube threshold tau*.
-/

namespace NOR10C

/-! ## Section 0: Iteration and Ordered Ring / Field Foundations -/

def iter {X : Type} (f : X → X) : Nat → X → X
  | 0, x => x
  | n + 1, x => f (iter f n x)

theorem iter_zero {X : Type} (f : X → X) (x : X) :
    iter f 0 x = x := rfl

theorem iter_succ {X : Type} (f : X → X) (n : Nat) (x : X) :
    iter f (n + 1) x = f (iter f n x) := rfl

class OrdRing (R : Type) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  le : R → R → Prop
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  le_total : ∀ a b, le a b ∨ le b a
  add_le_add_left : ∀ {a b}, le a b → ∀ c, le (add c a) (add c b)
  mul_nonneg : ∀ {a b}, le zero a → le zero b → le zero (mul a b)
  mul_pos : ∀ {a b}, (le zero a ∧ zero ≠ a) → (le zero b ∧ zero ≠ b) →
      (le zero (mul a b) ∧ zero ≠ mul a b)
  zero_lt_one : le zero one ∧ zero ≠ one

class OrdField (R : Type) extends OrdRing R where
  inv : R → R
  mul_inv_cancel : ∀ {a : R}, a ≠ OrdRing.zero → OrdRing.mul a (inv a) = OrdRing.one

namespace OrdRing

variable {R : Type} [OrdRing R]

def sub (a b : R) : R := add a (neg b)
def lt (a b : R) : Prop := le a b ∧ a ≠ b

def pow (a : R) : Nat → R
  | 0 => one
  | n + 1 => mul a (pow a n)

def natMul : Nat → R → R
  | 0, _ => zero
  | n + 1, a => add (natMul n a) a

theorem add_zero (a : R) : add a zero = a := by
  rw [add_comm, zero_add]

theorem neg_add (a : R) : add (neg a) a = zero := by
  rw [add_comm, add_neg]

theorem mul_one (a : R) : mul a one = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : R} (h : add c a = add c b) : a = b := by
  have h1 : add (neg c) (add c a) = add (neg c) (add c b) := congrArg (add (neg c)) h
  rw [← add_assoc, ← add_assoc, neg_add, zero_add, zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : add a c = add b c) : a = b := by
  rw [add_comm a c, add_comm b c] at h
  exact add_left_cancel h

theorem mul_zero (a : R) : mul a zero = zero := by
  have h : add (mul a zero) (mul a zero) = add (mul a zero) zero := by
    rw [← left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : R) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem neg_unique {a b : R} (h : add a b = zero) : b = neg a := by
  have h1 : add a b = add a (neg a) := by rw [h, add_neg]
  exact add_left_cancel h1

theorem neg_zero : neg (zero : R) = zero :=
  (neg_unique (zero_add zero)).symm

theorem neg_neg (a : R) : neg (neg a) = a :=
  (neg_unique (neg_add a)).symm

theorem neg_add_distrib (a b : R) : neg (add a b) = add (neg a) (neg b) := by
  apply Eq.symm
  apply neg_unique
  calc add (add a b) (add (neg a) (neg b))
      = add a (add b (add (neg a) (neg b))) := add_assoc _ _ _
    _ = add a (add (add (neg a) (neg b)) b) := by rw [add_comm b]
    _ = add a (add (neg a) (add (neg b) b)) := by rw [add_assoc]
    _ = add a (add (neg a) zero) := by rw [neg_add]
    _ = add a (neg a) := by rw [add_zero]
    _ = zero := add_neg a

theorem mul_neg (a b : R) : mul a (neg b) = neg (mul a b) := by
  apply neg_unique
  rw [← left_distrib, add_neg, mul_zero]

theorem neg_mul (a b : R) : mul (neg a) b = neg (mul a b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_mul_neg (a b : R) : mul (neg a) (neg b) = mul a b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem sub_self (a : R) : sub a a = zero :=
  add_neg a

theorem sub_zero (a : R) : sub a zero = a := by
  unfold sub
  rw [neg_zero, add_zero]

theorem zero_sub (a : R) : sub zero a = neg a := by
  unfold sub
  rw [zero_add]

theorem mul_sub (a b c : R) : mul a (sub b c) = sub (mul a b) (mul a c) := by
  unfold sub
  rw [left_distrib, mul_neg]

theorem sub_mul (a b c : R) : mul (sub a b) c = sub (mul a c) (mul b c) := by
  unfold sub
  rw [right_distrib, neg_mul]

theorem sub_add_cancel (a b : R) : add (sub a b) b = a := by
  unfold sub
  rw [add_assoc, neg_add, add_zero]

theorem add_sub_cancel (a b : R) : sub (add a b) b = a := by
  unfold sub
  rw [add_assoc, add_neg, add_zero]

theorem eq_of_sub_eq_zero {a b : R} (h : sub a b = zero) : a = b := by
  have h1 : add (sub a b) b = add zero b := congrArg (fun x => add x b) h
  rw [sub_add_cancel, zero_add] at h1
  exact h1

theorem sub_eq_zero_of_eq {a b : R} (h : a = b) : sub a b = zero := by
  rw [h, sub_self]

theorem add_le_add_right {a b : R} (h : le a b) (c : R) : le (add a c) (add b c) := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : R} (h1 : le a b) (h2 : le c d) : le (add a c) (add b d) :=
  le_trans (add_le_add_right h1 c) (add_le_add_left h2 b)

theorem lt_of_le_of_lt {a b c : R} (hab : le a b) (hbc : lt b c) : lt a c := by
  refine ⟨le_trans hab hbc.1, ?_⟩
  intro hac
  subst hac
  exact hbc.2 (le_antisymm hbc.1 hab)

theorem lt_of_lt_of_le {a b c : R} (hab : lt a b) (hbc : le b c) : lt a c := by
  refine ⟨le_trans hab.1 hbc, ?_⟩
  intro hac
  subst hac
  exact hab.2 (le_antisymm hab.1 hbc)

theorem lt_trans {a b c : R} (hab : lt a b) (hbc : lt b c) : lt a c :=
  lt_of_le_of_lt hab.1 hbc

theorem le_of_lt {a b : R} (h : lt a b) : le a b := h.1

theorem not_lt_of_le {a b : R} (h : le a b) : ¬ lt b a := by
  intro hba
  exact hba.2 (le_antisymm hba.1 h)

theorem add_lt_add_left {a b : R} (h : lt a b) (c : R) : lt (add c a) (add c b) := by
  refine ⟨add_le_add_left h.1 c, ?_⟩
  intro heq
  exact h.2 (add_left_cancel heq)

theorem add_lt_add_right {a b : R} (h : lt a b) (c : R) : lt (add a c) (add b c) := by
  rw [add_comm a c, add_comm b c]
  exact add_lt_add_left h c

theorem sub_nonneg_of_le {a b : R} (h : le a b) : le zero (sub b a) := by
  have h1 := add_le_add_right h (neg a)
  rw [add_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : le zero (sub b a)) : le a b := by
  have h1 := add_le_add_right h a
  rw [zero_add, sub_add_cancel] at h1
  exact h1

theorem sub_pos_of_lt {a b : R} (h : lt a b) : lt zero (sub b a) := by
  refine ⟨sub_nonneg_of_le h.1, ?_⟩
  intro heq
  exact h.2 (eq_of_sub_eq_zero heq.symm).symm

theorem lt_of_sub_pos {a b : R} (h : lt zero (sub b a)) : lt a b := by
  refine ⟨le_of_sub_nonneg h.1, ?_⟩
  intro heq
  exact h.2 (sub_eq_zero_of_eq heq.symm).symm

theorem neg_le_neg {a b : R} (h : le a b) : le (neg b) (neg a) := by
  have h1 := add_le_add_left h (neg b)
  rw [neg_add] at h1
  have h2 := add_le_add_right h1 (neg a)
  rw [add_assoc, add_neg, add_zero, zero_add] at h2
  exact h2

theorem neg_lt_neg {a b : R} (h : lt a b) : lt (neg b) (neg a) := by
  refine ⟨neg_le_neg h.1, ?_⟩
  intro heq
  have h1 := congrArg neg heq
  rw [neg_neg, neg_neg] at h1
  exact h.2 h1.symm

theorem neg_pos_of_neg {a : R} (h : lt a zero) : lt zero (neg a) := by
  have h1 := neg_lt_neg h
  rw [neg_zero] at h1
  exact h1

theorem neg_of_neg_pos {a : R} (h : lt zero (neg a)) : lt a zero := by
  have h1 := neg_lt_neg h
  rw [neg_neg, neg_zero] at h1
  exact h1

theorem mul_le_mul_left {c a b : R} (hc : le zero c) (hab : le a b) :
    le (mul c a) (mul c b) := by
  have hs : le zero (sub b a) := sub_nonneg_of_le hab
  have hm : le zero (mul c (sub b a)) := mul_nonneg hc hs
  rw [mul_sub] at hm
  exact le_of_sub_nonneg hm

theorem mul_le_mul_right {c a b : R} (hc : le zero c) (hab : le a b) :
    le (mul a c) (mul b c) := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_le_mul_left hc hab

theorem mul_lt_mul_left {c a b : R} (hc : lt zero c) (hab : lt a b) :
    lt (mul c a) (mul c b) := by
  have hs : lt zero (sub b a) := sub_pos_of_lt hab
  have hm : lt zero (mul c (sub b a)) := mul_pos hc hs
  rw [mul_sub] at hm
  exact lt_of_sub_pos hm

theorem mul_lt_mul_right {c a b : R} (hc : lt zero c) (hab : lt a b) :
    lt (mul a c) (mul b c) := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_lt_mul_left hc hab

theorem mul_neg_of_pos_of_neg {a b : R} (ha : lt zero a) (hb : lt b zero) :
    lt (mul a b) zero := by
  have hnb : lt zero (neg b) := neg_pos_of_neg hb
  have hprod : lt zero (mul a (neg b)) := mul_pos ha hnb
  rw [mul_neg] at hprod
  exact neg_of_neg_pos hprod

theorem pow_zero (a : R) : pow a 0 = one := rfl
theorem pow_succ (a : R) (n : Nat) : pow a (n + 1) = mul a (pow a n) := rfl

theorem pow_pos {a : R} (ha : lt zero a) (n : Nat) : lt zero (pow a n) := by
  induction n with
  | zero => exact zero_lt_one
  | succ n ih => exact mul_pos ha ih

theorem pow_nonneg {a : R} (ha : le zero a) (n : Nat) : le zero (pow a n) := by
  induction n with
  | zero => exact zero_lt_one.1
  | succ n ih => exact mul_nonneg ha ih

theorem pow_ge_one {a : R} (ha : le one a) (n : Nat) : le one (pow a n) := by
  induction n with
  | zero => exact le_refl one
  | succ n ih =>
    have ha0 : le zero a := le_trans zero_lt_one.1 ha
    have h1 : le (mul a one) (mul a (pow a n)) := mul_le_mul_left ha0 ih
    rw [mul_one] at h1
    exact le_trans ha h1

theorem natMul_nonneg {d : R} (hd : le zero d) (n : Nat) :
    le zero (natMul n d) := by
  induction n with
  | zero => exact le_refl zero
  | succ k ihk =>
    change le zero (add (natMul k d) d)
    have h := add_le_add ihk hd
    rw [zero_add] at h
    exact h

theorem bernoulli_ineq {d : R} (hd : le zero d) (n : Nat) :
    le (add one (natMul n d)) (pow (add one d) n) := by
  induction n with
  | zero =>
    change le (add one zero) one
    rw [add_zero]
    exact le_refl one
  | succ n ih =>
    have h1d0 : le zero (add one d) := by
      have := add_le_add zero_lt_one.1 hd
      rw [zero_add] at this
      exact this
    have hmul : le (mul (add one d) (add one (natMul n d))) (pow (add one d) (n + 1)) :=
      mul_le_mul_left h1d0 ih
    have hexp : mul (add one d) (add one (natMul n d)) =
        add (add one (natMul (n + 1) d)) (mul d (natMul n d)) := by
      change mul (add one d) (add one (natMul n d)) =
        add (add one (add (natMul n d) d)) (mul d (natMul n d))
      rw [right_distrib, one_mul, left_distrib, mul_one]
      calc add (add one (natMul n d)) (add d (mul d (natMul n d)))
          = add (add (add one (natMul n d)) d) (mul d (natMul n d)) := (add_assoc _ _ _).symm
        _ = add (add one (add (natMul n d) d)) (mul d (natMul n d)) := by rw [add_assoc one]
    have hdnd : le zero (mul d (natMul n d)) := mul_nonneg hd (natMul_nonneg hd n)
    have hdrop : le (add one (natMul (n + 1) d))
        (add (add one (natMul (n + 1) d)) (mul d (natMul n d))) := by
      have := add_le_add_left hdnd (add one (natMul (n + 1) d))
      rw [add_zero] at this
      exact this
    rw [hexp] at hmul
    exact le_trans hdrop hmul

theorem square_nonneg (a : R) : le zero (mul a a) := by
  cases le_total zero a with
  | inl h => exact mul_nonneg h h
  | inr h =>
    have hneg : le zero (neg a) := by
      have := sub_nonneg_of_le h
      rw [zero_sub] at this
      exact this
    rw [← neg_mul_neg]
    exact mul_nonneg hneg hneg

end OrdRing

namespace OrdField

variable {R : Type} [OrdField R]

theorem inv_pos {a : R} (ha : OrdRing.lt OrdRing.zero a) :
    OrdRing.lt OrdRing.zero (inv a) := by
  have hne : a ≠ OrdRing.zero := ha.2.symm
  cases OrdRing.le_total OrdRing.zero (inv a) with
  | inl hge =>
    refine ⟨hge, ?_⟩
    intro h0
    have h1 := mul_inv_cancel hne
    rw [← h0, OrdRing.mul_zero] at h1
    exact OrdRing.zero_lt_one.2 h1
  | inr hle =>
    have hprod : OrdRing.le (OrdRing.mul a (inv a)) OrdRing.zero := by
      have := OrdRing.mul_le_mul_left ha.1 hle
      rw [OrdRing.mul_zero] at this
      exact this
    rw [mul_inv_cancel hne] at hprod
    exact False.elim (OrdRing.not_lt_of_le hprod OrdRing.zero_lt_one)

end OrdField

/-! ### Constructive Inhabitance Witness: `Int` satisfies `OrdRing` -/

instance instOrdRingInt : OrdRing Int where
  zero := 0
  one := 1
  add := (· + ·)
  neg := (- ·)
  mul := (· * ·)
  le := (· ≤ ·)
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_neg := Int.add_right_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add
  le_refl := Int.le_refl
  le_trans := Int.le_trans
  le_antisymm := Int.le_antisymm
  le_total := Int.le_total
  add_le_add_left := fun h c => Int.add_le_add_left h c
  mul_nonneg := Int.mul_nonneg
  mul_pos := fun ha hb => by
    have ha' : (0 : Int) < _ := Int.lt_iff_le_and_ne.mpr ha
    have hb' : (0 : Int) < _ := Int.lt_iff_le_and_ne.mpr hb
    exact Int.lt_iff_le_and_ne.mp (Int.mul_pos ha' hb')
  zero_lt_one := by decide

/-! ### Constructive Inhabitance Witness: Exact Rationals `ExactRat` satisfy `OrdField` -/

structure RatPair where
  num : Int
  den : Nat
  den_pos : 0 < den

def ratEqv (a b : RatPair) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

def ExactRat : Type := Quot ratEqv

namespace ExactRat

def mk (n : Int) (d : Nat) (hd : 0 < d) : ExactRat :=
  Quot.mk ratEqv ⟨n, d, hd⟩

private theorem den_pos_int (a : RatPair) : (0 : Int) < (a.den : Int) :=
  Int.natCast_pos.mpr a.den_pos

private theorem den_ne_zero (a : RatPair) : (a.den : Int) ≠ 0 :=
  Int.ne_of_gt (den_pos_int a)

private theorem eqv_trans {a b c : RatPair} (hab : ratEqv a b) (hbc : ratEqv b c) :
    ratEqv a c := by
  unfold ratEqv at *
  have h1 : a.num * (c.den : Int) * (b.den : Int) = a.num * (b.den : Int) * (c.den : Int) := by ac_rfl
  have h2 : c.num * (a.den : Int) * (b.den : Int) = c.num * (b.den : Int) * (a.den : Int) := by ac_rfl
  have h3 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by ac_rfl
  have h4 : a.num * (c.den : Int) * (b.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by
    rw [h1, hab, h3, hbc, ← h2]
  exact Int.eq_of_mul_eq_mul_right (den_ne_zero b) h4

private theorem eqv_refl (a : RatPair) : ratEqv a a := rfl
private theorem eqv_symm {a b : RatPair} (h : ratEqv a b) : ratEqv b a := h.symm

private def addPair (a b : RatPair) : RatPair :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den,
    Nat.mul_pos a.den_pos b.den_pos⟩

private def negPair (a : RatPair) : RatPair :=
  ⟨-a.num, a.den, a.den_pos⟩

private def mulPair (a b : RatPair) : RatPair :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def invPair (a : RatPair) : RatPair :=
  if hpos : 0 < a.num then
    ⟨(a.den : Int), a.num.natAbs, by omega⟩
  else if hneg : a.num < 0 then
    ⟨-(a.den : Int), a.num.natAbs, by omega⟩
  else
    ⟨0, 1, by decide⟩

private def lePair (a b : RatPair) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

theorem eqv_of_quot_eq {a b : RatPair} (h : Quot.mk ratEqv a = Quot.mk ratEqv b) :
    ratEqv a b := by
  let P : ExactRat → Prop := Quot.lift (fun x => ratEqv a x) (fun x y hxy =>
    propext ⟨fun hax => eqv_trans hax hxy, fun hay => eqv_trans hay (eqv_symm hxy)⟩)
  have hPa : P (Quot.mk ratEqv a) := eqv_refl a
  rw [h] at hPa
  exact hPa

private theorem add_congr_left {a₁ a₂ : RatPair} (h : ratEqv a₁ a₂) (b : RatPair) :
    ratEqv (addPair a₁ b) (addPair a₂ b) := by
  unfold ratEqv addPair at *
  simp only [Int.natCast_mul, Int.add_mul]
  have t1 : a₁.num * (b.den : Int) * ((a₂.den : Int) * (b.den : Int)) =
            a₁.num * (a₂.den : Int) * ((b.den : Int) * (b.den : Int)) := by ac_rfl
  have t2 : a₂.num * (b.den : Int) * ((a₁.den : Int) * (b.den : Int)) =
            a₂.num * (a₁.den : Int) * ((b.den : Int) * (b.den : Int)) := by ac_rfl
  have t3 : b.num * (a₁.den : Int) * ((a₂.den : Int) * (b.den : Int)) =
            b.num * (a₂.den : Int) * ((a₁.den : Int) * (b.den : Int)) := by ac_rfl
  rw [t1, t2, h, t3]

private theorem add_congr_right (a : RatPair) {b₁ b₂ : RatPair} (h : ratEqv b₁ b₂) :
    ratEqv (addPair a b₁) (addPair a b₂) := by
  unfold ratEqv addPair at *
  simp only [Int.natCast_mul, Int.add_mul]
  have t1 : a.num * (b₁.den : Int) * ((a.den : Int) * (b₂.den : Int)) =
            a.num * (b₂.den : Int) * ((a.den : Int) * (b₁.den : Int)) := by ac_rfl
  have t2 : b₁.num * (a.den : Int) * ((a.den : Int) * (b₂.den : Int)) =
            b₁.num * (b₂.den : Int) * ((a.den : Int) * (a.den : Int)) := by ac_rfl
  have t3 : b₂.num * (a.den : Int) * ((a.den : Int) * (b₁.den : Int)) =
            b₂.num * (b₁.den : Int) * ((a.den : Int) * (a.den : Int)) := by ac_rfl
  rw [t1, t2, t3, h]

private theorem mul_congr_left {a₁ a₂ : RatPair} (h : ratEqv a₁ a₂) (b : RatPair) :
    ratEqv (mulPair a₁ b) (mulPair a₂ b) := by
  unfold ratEqv mulPair at *
  simp only [Int.natCast_mul]
  have t1 : a₁.num * b.num * ((a₂.den : Int) * (b.den : Int)) =
            a₁.num * (a₂.den : Int) * (b.num * (b.den : Int)) := by ac_rfl
  have t2 : a₂.num * b.num * ((a₁.den : Int) * (b.den : Int)) =
            a₂.num * (a₁.den : Int) * (b.num * (b.den : Int)) := by ac_rfl
  rw [t1, t2, h]

private theorem mul_congr_right (a : RatPair) {b₁ b₂ : RatPair} (h : ratEqv b₁ b₂) :
    ratEqv (mulPair a b₁) (mulPair a b₂) := by
  unfold ratEqv mulPair at *
  simp only [Int.natCast_mul]
  have t1 : a.num * b₁.num * ((a.den : Int) * (b₂.den : Int)) =
            b₁.num * (b₂.den : Int) * (a.num * (a.den : Int)) := by ac_rfl
  have t2 : a.num * b₂.num * ((a.den : Int) * (b₁.den : Int)) =
            b₂.num * (b₁.den : Int) * (a.num * (a.den : Int)) := by ac_rfl
  rw [t1, t2, h]

private theorem neg_congr {a b : RatPair} (h : ratEqv a b) :
    ratEqv (negPair a) (negPair b) := by
  unfold ratEqv negPair at *
  rw [Int.neg_mul, Int.neg_mul, h]

private theorem inv_congr {a b : RatPair} (h : ratEqv a b) :
    ratEqv (invPair a) (invPair b) := by
  unfold ratEqv at h
  have ha_pos := den_pos_int a
  have hb_pos := den_pos_int b
  unfold invPair
  split
  · next hap =>
    have hbp : 0 < b.num := by
      have : 0 < b.num * (a.den : Int) := by
        rw [← h]
        exact Int.mul_pos hap hb_pos
      cases Int.lt_trichotomy b.num 0 with
      | inl hlt =>
        have : b.num * (a.den : Int) < 0 := Int.mul_neg_of_neg_of_pos hlt ha_pos
        omega
      | inr hge =>
        cases hge with
        | inl heq => rw [heq, Int.zero_mul] at this; omega
        | inr hgt => exact hgt
    simp only [hbp, ↓reduceDIte]
    unfold ratEqv
    have hna : (a.num.natAbs : Int) = a.num := Int.natAbs_of_nonneg (Int.le_of_lt hap)
    have hnb : (b.num.natAbs : Int) = b.num := Int.natAbs_of_nonneg (Int.le_of_lt hbp)
    dsimp only
    rw [hna, hnb, Int.mul_comm (a.den : Int) b.num, Int.mul_comm (b.den : Int) a.num]
    exact h.symm
  · next hap =>
    split
    · next han =>
      have hbn : b.num < 0 := by
        have : b.num * (a.den : Int) < 0 := by
          rw [← h]
          exact Int.mul_neg_of_neg_of_pos han hb_pos
        cases Int.lt_trichotomy b.num 0 with
        | inl hlt => exact hlt
        | inr hge =>
          cases hge with
          | inl heq => rw [heq, Int.zero_mul] at this; omega
          | inr hgt =>
            have : 0 < b.num * (a.den : Int) := Int.mul_pos hgt ha_pos
            omega
      have hbp_not : ¬ (0 < b.num) := by omega
      simp only [hbp_not, hbn, ↓reduceDIte]
      unfold ratEqv
      have hna : (a.num.natAbs : Int) = -a.num := by omega
      have hnb : (b.num.natAbs : Int) = -b.num := by omega
      dsimp only
      rw [hna, hnb]
      have t1 : -(a.den : Int) * (-b.num) = b.num * (a.den : Int) := by
        rw [Int.neg_mul_neg, Int.mul_comm]
      have t2 : -(b.den : Int) * (-a.num) = a.num * (b.den : Int) := by
        rw [Int.neg_mul_neg, Int.mul_comm]
      rw [t1, t2, h]
    · next han =>
      have ha0 : a.num = 0 := by omega
      have hb0 : b.num = 0 := by
        rw [ha0, Int.zero_mul] at h
        have hba := h.symm
        cases Int.mul_eq_zero.mp hba with
        | inl h1 => exact h1
        | inr h2 => exact False.elim (den_ne_zero a h2)
      have hbp_not : ¬ (0 < b.num) := by omega
      have hbn_not : ¬ (b.num < 0) := by omega
      simp only [hbp_not, hbn_not, ↓reduceDIte]
      rfl

private theorem le_congr_left {a₁ a₂ : RatPair} (h : ratEqv a₁ a₂) (b : RatPair) :
    lePair a₁ b ↔ lePair a₂ b := by
  unfold ratEqv lePair at *
  have ha1 := den_pos_int a₁
  have ha2 := den_pos_int a₂
  have hb := den_pos_int b
  constructor
  · intro hle
    have h1 : a₁.num * (b.den : Int) * (a₂.den : Int) ≤ b.num * (a₁.den : Int) * (a₂.den : Int) :=
      Int.mul_le_mul_of_nonneg_right hle (Int.le_of_lt ha2)
    have hl : a₁.num * (b.den : Int) * (a₂.den : Int) = a₂.num * (b.den : Int) * (a₁.den : Int) := by
      calc a₁.num * (b.den : Int) * (a₂.den : Int)
          = a₁.num * (a₂.den : Int) * (b.den : Int) := by ac_rfl
        _ = a₂.num * (a₁.den : Int) * (b.den : Int) := by rw [h]
        _ = a₂.num * (b.den : Int) * (a₁.den : Int) := by ac_rfl
    have hr : b.num * (a₁.den : Int) * (a₂.den : Int) = b.num * (a₂.den : Int) * (a₁.den : Int) := by
      ac_rfl
    rw [hl, hr] at h1
    exact Int.le_of_mul_le_mul_right h1 ha1
  · intro hle
    have h1 : a₂.num * (b.den : Int) * (a₁.den : Int) ≤ b.num * (a₂.den : Int) * (a₁.den : Int) :=
      Int.mul_le_mul_of_nonneg_right hle (Int.le_of_lt ha1)
    have hl : a₂.num * (b.den : Int) * (a₁.den : Int) = a₁.num * (b.den : Int) * (a₂.den : Int) := by
      calc a₂.num * (b.den : Int) * (a₁.den : Int)
          = a₂.num * (a₁.den : Int) * (b.den : Int) := by ac_rfl
        _ = a₁.num * (a₂.den : Int) * (b.den : Int) := by rw [← h]
        _ = a₁.num * (b.den : Int) * (a₂.den : Int) := by ac_rfl
    have hr : b.num * (a₂.den : Int) * (a₁.den : Int) = b.num * (a₁.den : Int) * (a₂.den : Int) := by
      ac_rfl
    rw [hl, hr] at h1
    exact Int.le_of_mul_le_mul_right h1 ha2

private theorem le_congr_right (a : RatPair) {b₁ b₂ : RatPair} (h : ratEqv b₁ b₂) :
    lePair a b₁ ↔ lePair a b₂ := by
  unfold ratEqv lePair at *
  have hb1 := den_pos_int b₁
  have hb2 := den_pos_int b₂
  constructor
  · intro hle
    have h1 : a.num * (b₁.den : Int) * (b₂.den : Int) ≤ b₁.num * (a.den : Int) * (b₂.den : Int) :=
      Int.mul_le_mul_of_nonneg_right hle (Int.le_of_lt hb2)
    have hl : a.num * (b₁.den : Int) * (b₂.den : Int) = a.num * (b₂.den : Int) * (b₁.den : Int) := by
      ac_rfl
    have hr : b₁.num * (a.den : Int) * (b₂.den : Int) = b₂.num * (a.den : Int) * (b₁.den : Int) := by
      calc b₁.num * (a.den : Int) * (b₂.den : Int)
          = b₁.num * (b₂.den : Int) * (a.den : Int) := by ac_rfl
        _ = b₂.num * (b₁.den : Int) * (a.den : Int) := by rw [h]
        _ = b₂.num * (a.den : Int) * (b₁.den : Int) := by ac_rfl
    rw [hl, hr] at h1
    exact Int.le_of_mul_le_mul_right h1 hb1
  · intro hle
    have h1 : a.num * (b₂.den : Int) * (b₁.den : Int) ≤ b₂.num * (a.den : Int) * (b₁.den : Int) :=
      Int.mul_le_mul_of_nonneg_right hle (Int.le_of_lt hb1)
    have hl : a.num * (b₂.den : Int) * (b₁.den : Int) = a.num * (b₁.den : Int) * (b₂.den : Int) := by
      ac_rfl
    have hr : b₂.num * (a.den : Int) * (b₁.den : Int) = b₁.num * (a.den : Int) * (b₂.den : Int) := by
      calc b₂.num * (a.den : Int) * (b₁.den : Int)
          = b₂.num * (b₁.den : Int) * (a.den : Int) := by ac_rfl
        _ = b₁.num * (b₂.den : Int) * (a.den : Int) := by rw [← h]
        _ = b₁.num * (a.den : Int) * (b₂.den : Int) := by ac_rfl
    rw [hl, hr] at h1
    exact Int.le_of_mul_le_mul_right h1 hb2

def zeroQ : ExactRat := mk 0 1 (by decide)
def oneQ : ExactRat := mk 1 1 (by decide)

def addQ : ExactRat → ExactRat → ExactRat :=
  Quot.lift
    (fun a => Quot.lift (fun b => Quot.mk ratEqv (addPair a b))
      (fun _ _ h => Quot.sound (add_congr_right a h)))
    (fun _ _ h => funext fun q => Quot.inductionOn q fun b =>
      Quot.sound (add_congr_left h b))

def negQ : ExactRat → ExactRat :=
  Quot.lift (fun a => Quot.mk ratEqv (negPair a)) (fun _ _ h => Quot.sound (neg_congr h))

def mulQ : ExactRat → ExactRat → ExactRat :=
  Quot.lift
    (fun a => Quot.lift (fun b => Quot.mk ratEqv (mulPair a b))
      (fun _ _ h => Quot.sound (mul_congr_right a h)))
    (fun _ _ h => funext fun q => Quot.inductionOn q fun b =>
      Quot.sound (mul_congr_left h b))

def invQ : ExactRat → ExactRat :=
  Quot.lift (fun a => Quot.mk ratEqv (invPair a)) (fun _ _ h => Quot.sound (inv_congr h))

def leQ : ExactRat → ExactRat → Prop :=
  Quot.lift
    (fun a => Quot.lift (fun b => lePair a b) (fun _ _ h => propext (le_congr_right a h)))
    (fun _ _ h => funext fun q => Quot.inductionOn q fun b => propext (le_congr_left h b))

instance instOrdFieldExactRat : OrdField ExactRat where
  zero := zeroQ
  one := oneQ
  add := addQ
  neg := negQ
  mul := mulQ
  le := leQ
  inv := invQ
  add_assoc := fun x y z =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => Quot.inductionOn z fun c => by
      apply Quot.sound
      unfold ratEqv addPair
      dsimp only
      simp only [Int.natCast_mul]
      have p1 : (a.den : Int) * ((b.den : Int) * (c.den : Int)) = (a.den : Int) * (b.den : Int) * (c.den : Int) :=
        (Int.mul_assoc _ _ _).symm
      rw [p1]
      congr 1
      rw [Int.add_mul, Int.add_mul]
      have q1 : a.num * (b.den : Int) * (c.den : Int) = a.num * ((b.den : Int) * (c.den : Int)) :=
        Int.mul_assoc _ _ _
      have q2 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by ac_rfl
      have q3 : c.num * ((a.den : Int) * (b.den : Int)) = c.num * (b.den : Int) * (a.den : Int) := by ac_rfl
      rw [q1, q2, q3, Int.add_assoc]
  add_comm := fun x y => Quot.inductionOn x fun a => Quot.inductionOn y fun b => by
    apply Quot.sound
    unfold ratEqv addPair
    dsimp only
    simp only [Int.natCast_mul]
    rw [Int.add_comm (a.num * (b.den : Int)), Int.mul_comm (b.den : Int) (a.den : Int)]
  zero_add := fun x => Quot.inductionOn x fun a => by
    apply Quot.sound
    unfold ratEqv addPair
    simp
  add_neg := fun x => Quot.inductionOn x fun a => by
    apply Quot.sound
    unfold ratEqv addPair negPair
    simp [Int.neg_mul, Int.add_right_neg]
  mul_assoc := fun x y z =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => Quot.inductionOn z fun c => by
      apply Quot.sound
      unfold ratEqv mulPair
      dsimp only
      simp only [Int.natCast_mul]
      ac_rfl
  mul_comm := fun x y => Quot.inductionOn x fun a => Quot.inductionOn y fun b => by
    apply Quot.sound
    unfold ratEqv mulPair
    dsimp only
    simp only [Int.natCast_mul]
    ac_rfl
  one_mul := fun x => Quot.inductionOn x fun a => by
    apply Quot.sound
    unfold ratEqv mulPair
    simp
  left_distrib := fun x y z =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => Quot.inductionOn z fun c => by
      apply Quot.sound
      unfold ratEqv addPair mulPair
      dsimp only
      simp only [Int.natCast_mul, Int.mul_add, Int.add_mul]
      have t1 : a.num * (b.num * (c.den : Int)) * ((a.den : Int) * (b.den : Int) * ((a.den : Int) * (c.den : Int))) =
                a.num * b.num * ((a.den : Int) * (c.den : Int)) * ((a.den : Int) * ((b.den : Int) * (c.den : Int))) := by ac_rfl
      have t2 : a.num * (c.num * (b.den : Int)) * ((a.den : Int) * (b.den : Int) * ((a.den : Int) * (c.den : Int))) =
                a.num * c.num * ((a.den : Int) * (b.den : Int)) * ((a.den : Int) * ((b.den : Int) * (c.den : Int))) := by ac_rfl
      rw [t1, t2]
  le_refl := fun x => Quot.inductionOn x fun a => Int.le_refl _
  le_trans := fun {x y z} =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => Quot.inductionOn z fun c => by
      intro hab hbc
      unfold leQ lePair at *
      have ha := Int.le_of_lt (den_pos_int a)
      have hb := den_pos_int b
      have hc := Int.le_of_lt (den_pos_int c)
      have h1 := Int.mul_le_mul_of_nonneg_right hab hc
      have h2 := Int.mul_le_mul_of_nonneg_right hbc ha
      have hmid : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by ac_rfl
      have h12 := Int.le_trans h1 (hmid ▸ h2)
      have hl : a.num * (b.den : Int) * (c.den : Int) = a.num * (c.den : Int) * (b.den : Int) := by ac_rfl
      have hr : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by ac_rfl
      rw [hl, hr] at h12
      exact Int.le_of_mul_le_mul_right h12 hb
  le_antisymm := fun {x y} =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => by
      intro hab hba
      exact Quot.sound (Int.le_antisymm hab hba)
  le_total := fun x y => Quot.inductionOn x fun a => Quot.inductionOn y fun b =>
    Int.le_total _ _
  add_le_add_left := fun {x y} =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => fun h z =>
      Quot.inductionOn z fun c => by
        change lePair (addPair c a) (addPair c b)
        have hab : a.num * (b.den : Int) ≤ b.num * (a.den : Int) := h
        unfold lePair addPair
        dsimp only
        simp only [Int.natCast_mul, Int.add_mul]
        have hc := Int.le_of_lt (den_pos_int c)
        have h1 := Int.mul_le_mul_of_nonneg_right hab (Int.mul_nonneg hc hc)
        have t0 : c.num * (a.den : Int) * ((c.den : Int) * (b.den : Int)) =
                  c.num * (b.den : Int) * ((c.den : Int) * (a.den : Int)) := by ac_rfl
        have t1 : a.num * (c.den : Int) * ((c.den : Int) * (b.den : Int)) =
                  a.num * (b.den : Int) * ((c.den : Int) * (c.den : Int)) := by ac_rfl
        have t2 : b.num * (c.den : Int) * ((c.den : Int) * (a.den : Int)) =
                  b.num * (a.den : Int) * ((c.den : Int) * (c.den : Int)) := by ac_rfl
        rw [t0, t1, t2]
        exact Int.add_le_add_left h1 _
  mul_nonneg := fun {x y} =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => by
      intro ha hb
      change lePair ⟨0, 1, by decide⟩ (mulPair a b)
      have ha' : 0 ≤ a.num := by
        have : 0 * (a.den : Int) ≤ a.num * ((1 : Nat) : Int) := ha
        omega
      have hb' : 0 ≤ b.num := by
        have : 0 * (b.den : Int) ≤ b.num * ((1 : Nat) : Int) := hb
        omega
      unfold lePair mulPair
      dsimp only
      simp only [Int.zero_mul, Int.ofNat_one, Int.mul_one]
      exact Int.mul_nonneg ha' hb'
  mul_pos := fun {x y} =>
    Quot.inductionOn x fun a => Quot.inductionOn y fun b => by
      intro ⟨ha, hna⟩ ⟨hb, hnb⟩
      have ha' : 0 ≤ a.num := by
        have : 0 * (a.den : Int) ≤ a.num * ((1 : Nat) : Int) := ha
        omega
      have hb' : 0 ≤ b.num := by
        have : 0 * (b.den : Int) ≤ b.num * ((1 : Nat) : Int) := hb
        omega
      have ha_ne : a.num ≠ 0 := fun h0 => hna (Quot.sound (by unfold ratEqv; simp [h0]))
      have hb_ne : b.num ≠ 0 := fun h0 => hnb (Quot.sound (by unfold ratEqv; simp [h0]))
      have ha_pos : 0 < a.num := by omega
      have hb_pos : 0 < b.num := by omega
      have hprod : 0 < a.num * b.num := Int.mul_pos ha_pos hb_pos
      refine ⟨?_, ?_⟩
      · change lePair ⟨0, 1, by decide⟩ (mulPair a b)
        unfold lePair mulPair
        dsimp only
        simp only [Int.zero_mul, Int.ofNat_one, Int.mul_one]
        exact Int.le_of_lt hprod
      · intro heq
        have hq := eqv_of_quot_eq heq
        unfold ratEqv mulPair at hq
        simp at hq
        omega
  zero_lt_one := by
    refine ⟨by unfold leQ lePair zeroQ oneQ mk; decide, ?_⟩
    intro h
    have hq := eqv_of_quot_eq h
    unfold ratEqv at hq
    simp at hq
  mul_inv_cancel := fun {x} => Quot.inductionOn x fun a hne => by
    have ha_ne : a.num ≠ 0 := fun h0 => hne (Quot.sound (by unfold ratEqv; simp [h0]))
    apply Quot.sound
    unfold ratEqv mulPair invPair
    split
    · next hap =>
      have hna : (a.num.natAbs : Int) = a.num := Int.natAbs_of_nonneg (Int.le_of_lt hap)
      dsimp only
      simp only [Int.natCast_mul, Int.ofNat_one, Int.mul_one, Int.one_mul, hna]
      exact Int.mul_comm _ _
    · next hap =>
      have han : a.num < 0 := by omega
      simp only [han, ↓reduceDIte]
      have hna : (a.num.natAbs : Int) = -a.num := by omega
      simp only [Int.natCast_mul, Int.ofNat_one, Int.mul_one, Int.one_mul, hna]
      rw [Int.mul_neg, Int.mul_neg, Int.mul_comm]

theorem mul_mk (n₁ n₂ : Int) (d₁ d₂ : Nat) (hd₁ : 0 < d₁) (hd₂ : 0 < d₂) :
    OrdRing.mul (mk n₁ d₁ hd₁) (mk n₂ d₂ hd₂) = mk (n₁ * n₂) (d₁ * d₂) (Nat.mul_pos hd₁ hd₂) := rfl

theorem lt_of_cross {n₁ n₂ : Int} {d₁ d₂ : Nat} (hd₁ : 0 < d₁) (hd₂ : 0 < d₂)
    (h : n₁ * (d₂ : Int) < n₂ * (d₁ : Int)) :
    OrdRing.lt (mk n₁ d₁ hd₁) (mk n₂ d₂ hd₂) := by
  refine ⟨Int.le_of_lt h, ?_⟩
  intro heq
  have hq : n₁ * (d₂ : Int) = n₂ * (d₁ : Int) := eqv_of_quot_eq heq
  exact Int.ne_of_lt h hq

end ExactRat

/-! ## Section 1: Left Unstable Eigenvector Linear Amplification & Sign Invariance -/

section LinearEigenvector

variable {R : Type} [OrdRing R]
open OrdRing

theorem linear_left_eigenvector_iter {V : Type} (L : V → V) (phi1 : V → R) (mu : R)
    (heig : ∀ h, phi1 (L h) = mul mu (phi1 h)) :
    ∀ (n : Nat) (h : V), phi1 (iter L n h) = mul (pow mu n) (phi1 h) := by
  intro n
  induction n with
  | zero =>
    intro h
    rw [iter_zero, pow_zero, one_mul]
  | succ n ih =>
    intro h
    rw [iter_succ, heig, ih, pow_succ, mul_assoc]

theorem linear_tangent_plane_invariant {V : Type} (L : V → V) (phi1 : V → R) (mu : R)
    (heig : ∀ h, phi1 (L h) = mul mu (phi1 h)) {h : V}
    (h0 : phi1 h = zero) (n : Nat) :
    phi1 (iter L n h) = zero := by
  rw [linear_left_eigenvector_iter L phi1 mu heig n h, h0, mul_zero]

theorem linear_sign_invariant_pos {V : Type} (L : V → V) (phi1 : V → R) (mu : R)
    (heig : ∀ h, phi1 (L h) = mul mu (phi1 h)) (hmu : lt zero mu) {h : V}
    (hpos : lt zero (phi1 h)) (n : Nat) :
    lt zero (phi1 (iter L n h)) := by
  rw [linear_left_eigenvector_iter L phi1 mu heig n h]
  exact mul_pos (pow_pos hmu n) hpos

theorem linear_sign_invariant_neg {V : Type} (L : V → V) (phi1 : V → R) (mu : R)
    (heig : ∀ h, phi1 (L h) = mul mu (phi1 h)) (hmu : lt zero mu) {h : V}
    (hneg : lt (phi1 h) zero) (n : Nat) :
    lt (phi1 (iter L n h)) zero := by
  rw [linear_left_eigenvector_iter L phi1 mu heig n h]
  exact mul_neg_of_pos_of_neg (pow_pos hmu n) hneg

theorem linear_strict_expansion_step_pos {V : Type} (L : V → V) (phi1 : V → R) (mu : R)
    (heig : ∀ h, phi1 (L h) = mul mu (phi1 h)) (hmu : lt one mu) {h : V}
    (hpos : lt zero (phi1 h)) :
    lt (phi1 h) (phi1 (L h)) := by
  rw [heig]
  have h1 := mul_lt_mul_right hpos hmu
  rw [one_mul] at h1
  exact h1

theorem linear_bernoulli_separation_pos {V : Type} (L : V → V) (phi1 : V → R) (delta : R)
    (heig : ∀ h, phi1 (L h) = mul (add one delta) (phi1 h))
    (hd : le zero delta) {h : V} (hnonneg : le zero (phi1 h)) (n : Nat) :
    le (mul (add one (natMul n delta)) (phi1 h)) (phi1 (iter L n h)) := by
  rw [linear_left_eigenvector_iter L phi1 (add one delta) heig n h]
  exact mul_le_mul_right hnonneg (bernoulli_ineq hd n)

theorem linear_entry_step_lower_bound {V : Type} (L : V → V) (phi1 : V → R) (mu eps rad : R)
    (heig : ∀ h, phi1 (L h) = mul mu (phi1 h)) (hmu : le zero mu) {h : V} {T : Nat}
    (hinit : le (phi1 h) eps) (hreach : le rad (phi1 (iter L T h))) :
    le rad (mul (pow mu T) eps) := by
  rw [linear_left_eigenvector_iter L phi1 mu heig T h] at hreach
  exact le_trans hreach (mul_le_mul_left (pow_nonneg hmu T) hinit)

theorem linear_opposite_signs_disjoint_orbits {V : Type} (L : V → V) (phi1 : V → R) (mu : R)
    (heig : ∀ h, phi1 (L h) = mul mu (phi1 h)) (hmu : lt zero mu)
    {h₁ h₂ : V} (h1neg : lt (phi1 h₁) zero) (h2pos : lt zero (phi1 h₂))
    (m n : Nat) :
    iter L m h₁ ≠ iter L n h₂ := by
  intro heq
  have hm := linear_sign_invariant_neg L phi1 mu heig hmu h1neg m
  have hn := linear_sign_invariant_pos L phi1 mu heig hmu h2pos n
  rw [heq] at hm
  exact not_lt_of_le (le_of_lt hn) hm

end LinearEigenvector

/-! ## Section 2: Scalar & General d-Dimensional Matrix Sylvester Quadratic-Manifold Invariance -/

section QuadraticManifold

variable {R : Type} [OrdRing R]
open OrdRing

def scalarQuadMap (mu lam h_yy : R) (p : R × R) : R × R :=
  (add (mul mu p.1) (mul h_yy (mul p.2 p.2)), mul lam p.2)

def scalarPhi2 (q : R) (p : R × R) : R :=
  sub p.1 (mul q (mul p.2 p.2))

/-- Exact scalar Sylvester condition `mu * q - lam^2 * q = -h_yy` cancels all 2nd-order
    drift along the stable manifold, yielding exact 1-step amplification `phi_2(F_2(p)) = mu * phi_2(p)`. -/
theorem scalar_sylvester_cancels_quadratic_drift (mu lam h_yy q : R)
    (hsylv : sub (mul mu q) (mul (mul lam lam) q) = neg h_yy) (p : R × R) :
    scalarPhi2 q (scalarQuadMap mu lam h_yy p) = mul mu (scalarPhi2 q p) := by
  unfold scalarPhi2 scalarQuadMap
  have h1 : mul q (mul (mul lam p.2) (mul lam p.2)) =
      mul (mul (mul lam lam) q) (mul p.2 p.2) := by
    calc mul q (mul (mul lam p.2) (mul lam p.2))
        = mul q (mul (mul lam lam) (mul p.2 p.2)) := by
          congr 1
          calc mul (mul lam p.2) (mul lam p.2)
              = mul lam (mul p.2 (mul lam p.2)) := mul_assoc _ _ _
            _ = mul lam (mul (mul lam p.2) p.2) := by rw [mul_comm p.2 (mul lam p.2)]
            _ = mul lam (mul lam (mul p.2 p.2)) := by rw [mul_assoc lam p.2 p.2]
            _ = mul (mul lam lam) (mul p.2 p.2) := (mul_assoc _ _ _).symm
      _ = mul (mul q (mul lam lam)) (mul p.2 p.2) := (mul_assoc _ _ _).symm
      _ = mul (mul (mul lam lam) q) (mul p.2 p.2) := by rw [mul_comm q]
  have hhyy : h_yy = sub (mul (mul lam lam) q) (mul mu q) := by
    have hneg := congrArg neg hsylv
    rw [neg_neg] at hneg
    rw [← hneg]
    unfold sub
    rw [neg_add_distrib, neg_neg, add_comm]
  rw [h1, hhyy, sub_mul, mul_sub, mul_assoc mu q]
  unfold sub
  rw [add_assoc, add_assoc]
  congr 1
  rw [add_comm (neg (mul mu (mul q (mul p.2 p.2)))), ← add_assoc, add_neg, zero_add]

theorem scalar_quadratic_iter_amplifies (mu lam h_yy q : R)
    (hsylv : sub (mul mu q) (mul (mul lam lam) q) = neg h_yy) (n : Nat) (p : R × R) :
    scalarPhi2 q (iter (scalarQuadMap mu lam h_yy) n p) = mul (pow mu n) (scalarPhi2 q p) :=
  linear_left_eigenvector_iter (scalarQuadMap mu lam h_yy) (scalarPhi2 q) mu
    (scalar_sylvester_cancels_quadratic_drift mu lam h_yy q hsylv) n p

theorem scalar_quadratic_manifold_invariant (mu lam h_yy q : R)
    (hsylv : sub (mul mu q) (mul (mul lam lam) q) = neg h_yy) {p : R × R}
    (hon : scalarPhi2 q p = zero) (n : Nat) :
    scalarPhi2 q (iter (scalarQuadMap mu lam h_yy) n p) = zero :=
  linear_tangent_plane_invariant (scalarQuadMap mu lam h_yy) (scalarPhi2 q) mu
    (scalar_sylvester_cancels_quadratic_drift mu lam h_yy q hsylv) hon n

theorem scalar_quadratic_sign_invariant_pos (mu lam h_yy q : R)
    (hsylv : sub (mul mu q) (mul (mul lam lam) q) = neg h_yy) (hmu : lt zero mu)
    {p : R × R} (hpos : lt zero (scalarPhi2 q p)) (n : Nat) :
    lt zero (scalarPhi2 q (iter (scalarQuadMap mu lam h_yy) n p)) :=
  linear_sign_invariant_pos (scalarQuadMap mu lam h_yy) (scalarPhi2 q) mu
    (scalar_sylvester_cancels_quadratic_drift mu lam h_yy q hsylv) hmu hpos n

theorem scalar_quadratic_sign_invariant_neg (mu lam h_yy q : R)
    (hsylv : sub (mul mu q) (mul (mul lam lam) q) = neg h_yy) (hmu : lt zero mu)
    {p : R × R} (hneg : lt (scalarPhi2 q p) zero) (n : Nat) :
    lt (scalarPhi2 q (iter (scalarQuadMap mu lam h_yy) n p)) zero :=
  linear_sign_invariant_neg (scalarQuadMap mu lam h_yy) (scalarPhi2 q) mu
    (scalar_sylvester_cancels_quadratic_drift mu lam h_yy q hsylv) hmu hneg n

theorem scalar_sylvester_unique (mu lam h_yy q₁ q₂ : R)
    (hgap : lt (mul lam lam) mu)
    (h1 : sub (mul mu q₁) (mul (mul lam lam) q₁) = neg h_yy)
    (h2 : sub (mul mu q₂) (mul (mul lam lam) q₂) = neg h_yy) :
    q₁ = q₂ := by
  have hdiff : mul (sub mu (mul lam lam)) (sub q₁ q₂) = zero := by
    rw [mul_sub, sub_mul, sub_mul, h1, h2, sub_self]
  have hgpos : lt zero (sub mu (mul lam lam)) := sub_pos_of_lt hgap
  cases le_total q₁ q₂ with
  | inl hle =>
    cases le_total q₂ q₁ with
    | inl hge => exact le_antisymm hle hge
    | inr _ =>
      have hne : q₁ ≠ q₂ → False := fun hnq => by
        have hpos : lt zero (sub q₂ q₁) := sub_pos_of_lt ⟨hle, hnq⟩
        have hprod : lt zero (mul (sub mu (mul lam lam)) (sub q₂ q₁)) := mul_pos hgpos hpos
        have hneg0 : mul (sub mu (mul lam lam)) (sub q₂ q₁) = zero := by
          have : sub q₂ q₁ = neg (sub q₁ q₂) := by
            unfold sub
            rw [neg_add_distrib, neg_neg, add_comm]
          rw [this, mul_neg, hdiff, neg_zero]
        exact hprod.2 hneg0.symm
      cases le_total q₂ q₁ with
      | inl hge => exact le_antisymm hle hge
      | inr _ =>
        by_cases h : q₁ = q₂
        · exact h
        · exact False.elim (hne h)
  | inr hle =>
    by_cases h : q₂ = q₁
    · exact h.symm
    · have hpos : lt zero (sub q₁ q₂) := sub_pos_of_lt ⟨hle, h⟩
      have hprod : lt zero (mul (sub mu (mul lam lam)) (sub q₁ q₂)) := mul_pos hgpos hpos
      exact False.elim (hprod.2 hdiff.symm)

/-! ### Finite-Dimensional Matrix Sylvester Invariance (Arbitrary Dimension `d`, incl. `d = 11`) -/

def finSumAux {R : Type} [OrdRing R] : (n : Nat) → (Fin n → R) → R
  | 0, _ => zero
  | n + 1, f => add (finSumAux n (fun i => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem finSum_zero {d : Nat} : finSumAux (R := R) d (fun _ => zero) = zero := by
  induction d with
  | zero => rfl
  | succ n ih =>
    change add (finSumAux n (fun _ => zero)) zero = zero
    rw [ih, add_zero]

theorem finSum_congr {d : Nat} {f g : Fin d → R} (h : ∀ i, f i = g i) :
    finSumAux d f = finSumAux d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    change add (finSumAux n _) (f _) = add (finSumAux n _) (g _)
    rw [ih (fun i => h i.castSucc), h]

theorem finSum_add {d : Nat} (f g : Fin d → R) :
    finSumAux d (fun i => add (f i) (g i)) = add (finSumAux d f) (finSumAux d g) := by
  induction d with
  | zero => exact (add_zero zero).symm
  | succ n ih =>
    change add (finSumAux n (fun i => add (f i.castSucc) (g i.castSucc))) (add (f _) (g _)) =
      add (add (finSumAux n _) (f _)) (add (finSumAux n _) (g _))
    rw [ih]
    calc add (add (finSumAux n (fun i => f i.castSucc)) (finSumAux n (fun i => g i.castSucc)))
             (add (f ⟨n, _⟩) (g ⟨n, _⟩))
        = add (finSumAux n (fun i => f i.castSucc))
              (add (finSumAux n (fun i => g i.castSucc)) (add (f ⟨n, _⟩) (g ⟨n, _⟩))) :=
          add_assoc _ _ _
      _ = add (finSumAux n (fun i => f i.castSucc))
              (add (f ⟨n, _⟩) (add (finSumAux n (fun i => g i.castSucc)) (g ⟨n, _⟩))) := by
          congr 1
          rw [← add_assoc, add_comm (finSumAux n (fun i => g i.castSucc)) (f ⟨n, _⟩), add_assoc]
      _ = add (add (finSumAux n (fun i => f i.castSucc)) (f ⟨n, _⟩))
              (add (finSumAux n (fun i => g i.castSucc)) (g ⟨n, _⟩)) :=
          (add_assoc _ _ _).symm

theorem finSum_sub {d : Nat} (f g : Fin d → R) :
    finSumAux d (fun i => sub (f i) (g i)) = sub (finSumAux d f) (finSumAux d g) := by
  induction d with
  | zero =>
    change zero = sub zero zero
    exact (sub_self zero).symm
  | succ n ih =>
    change add (finSumAux n (fun i => sub (f i.castSucc) (g i.castSucc))) (sub (f _) (g _)) =
      sub (add (finSumAux n _) (f _)) (add (finSumAux n _) (g _))
    rw [ih]
    unfold sub
    rw [neg_add_distrib]
    calc add (add (finSumAux n (fun i => f i.castSucc)) (neg (finSumAux n (fun i => g i.castSucc))))
             (add (f ⟨n, _⟩) (neg (g ⟨n, _⟩)))
        = add (finSumAux n (fun i => f i.castSucc))
              (add (neg (finSumAux n (fun i => g i.castSucc))) (add (f ⟨n, _⟩) (neg (g ⟨n, _⟩)))) :=
          add_assoc _ _ _
      _ = add (finSumAux n (fun i => f i.castSucc))
              (add (f ⟨n, _⟩) (add (neg (finSumAux n (fun i => g i.castSucc))) (neg (g ⟨n, _⟩)))) := by
          congr 1
          rw [← add_assoc, add_comm (neg _) (f ⟨n, _⟩), add_assoc]
      _ = add (add (finSumAux n (fun i => f i.castSucc)) (f ⟨n, _⟩))
              (add (neg (finSumAux n (fun i => g i.castSucc))) (neg (g ⟨n, _⟩))) :=
          (add_assoc _ _ _).symm

theorem finSum_mul_left {d : Nat} (c : R) (f : Fin d → R) :
    mul c (finSumAux d f) = finSumAux d (fun i => mul c (f i)) := by
  induction d with
  | zero => exact mul_zero c
  | succ n ih =>
    change mul c (add (finSumAux n _) (f _)) = add (finSumAux n _) (mul c (f _))
    rw [left_distrib, ih]

theorem finSum_mul_right {d : Nat} (c : R) (f : Fin d → R) :
    mul (finSumAux d f) c = finSumAux d (fun i => mul (f i) c) := by
  rw [mul_comm, finSum_mul_left]
  exact finSum_congr (fun i => mul_comm c (f i))

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → R) :
    finSumAux m (fun i => finSumAux n (fun j => f i j)) =
    finSumAux n (fun j => finSumAux m (fun i => f i j)) := by
  induction m with
  | zero => exact finSum_zero.symm
  | succ k ih =>
    change add (finSumAux k (fun i => finSumAux n (fun j => f i.castSucc j)))
               (finSumAux n (fun j => f ⟨k, Nat.lt_succ_self k⟩ j)) =
           finSumAux n (fun j => add (finSumAux k (fun i => f i.castSucc j))
                                     (f ⟨k, Nat.lt_succ_self k⟩ j))
    rw [ih, ← finSum_add]

def matVec {d : Nat} (A : Fin d → Fin d → R) (y : Fin d → R) : Fin d → R :=
  fun a => finSumAux d (fun i => mul (A a i) (y i))

def quadForm {d : Nat} (Q : Fin d → Fin d → R) (y : Fin d → R) : R :=
  finSumAux d (fun i => finSumAux d (fun j => mul (y i) (mul (Q i j) (y j))))

def matQuadMap {d : Nat} (mu : R) (Js H : Fin d → Fin d → R)
    (p : R × (Fin d → R)) : R × (Fin d → R) :=
  (add (mul mu p.1) (quadForm H p.2), matVec Js p.2)

def matPhi2 {d : Nat} (Q : Fin d → Fin d → R) (p : R × (Fin d → R)) : R :=
  sub p.1 (quadForm Q p.2)

def matCongruence {d : Nat} (Js Q : Fin d → Fin d → R) : Fin d → Fin d → R :=
  fun i j => finSumAux d (fun a => finSumAux d (fun b => mul (Js a i) (mul (Q a b) (Js b j))))

theorem quadForm_matVec {d : Nat} (Js Q : Fin d → Fin d → R) (y : Fin d → R) :
    quadForm Q (matVec Js y) = quadForm (matCongruence Js Q) y := by
  unfold quadForm matVec matCongruence
  calc finSumAux d (fun a => finSumAux d (fun b =>
          mul (finSumAux d (fun i => mul (Js a i) (y i)))
              (mul (Q a b) (finSumAux d (fun j => mul (Js b j) (y j))))))
      = finSumAux d (fun a => finSumAux d (fun b =>
          finSumAux d (fun i => finSumAux d (fun j =>
            mul (y i) (mul (mul (Js a i) (mul (Q a b) (Js b j))) (y j)))))) := by
        refine finSum_congr fun a => finSum_congr fun b => ?_
        rw [finSum_mul_right]
        refine finSum_congr fun i => ?_
        rw [finSum_mul_left (Q a b), finSum_mul_left (mul (Js a i) (y i))]
        refine finSum_congr fun j => ?_
        calc mul (mul (Js a i) (y i)) (mul (Q a b) (mul (Js b j) (y j)))
            = mul (mul (y i) (Js a i)) (mul (mul (Q a b) (Js b j)) (y j)) := by
              rw [mul_comm (Js a i) (y i), mul_assoc (Q a b) (Js b j) (y j)]
          _ = mul (y i) (mul (Js a i) (mul (mul (Q a b) (Js b j)) (y j))) := mul_assoc _ _ _
          _ = mul (y i) (mul (mul (Js a i) (mul (Q a b) (Js b j))) (y j)) := by
              rw [← mul_assoc (Js a i)]
    _ = finSumAux d (fun a => finSumAux d (fun i =>
          finSumAux d (fun b => finSumAux d (fun j =>
            mul (y i) (mul (mul (Js a i) (mul (Q a b) (Js b j))) (y j)))))) := by
        exact finSum_congr fun a => finSum_swap _
    _ = finSumAux d (fun i => finSumAux d (fun a =>
          finSumAux d (fun b => finSumAux d (fun j =>
            mul (y i) (mul (mul (Js a i) (mul (Q a b) (Js b j))) (y j)))))) := by
        exact finSum_swap _
    _ = finSumAux d (fun i => finSumAux d (fun a =>
          finSumAux d (fun j => finSumAux d (fun b =>
            mul (y i) (mul (mul (Js a i) (mul (Q a b) (Js b j))) (y j)))))) := by
        exact finSum_congr fun i => finSum_congr fun a => finSum_swap _
    _ = finSumAux d (fun i => finSumAux d (fun j =>
          finSumAux d (fun a => finSumAux d (fun b =>
            mul (y i) (mul (mul (Js a i) (mul (Q a b) (Js b j))) (y j)))))) := by
        exact finSum_congr fun i => finSum_swap _
    _ = finSumAux d (fun i => finSumAux d (fun j =>
          mul (y i) (mul (finSumAux d (fun a => finSumAux d (fun b =>
            mul (Js a i) (mul (Q a b) (Js b j))))) (y j)))) := by
        refine finSum_congr fun i => finSum_congr fun j => ?_
        rw [finSum_mul_right (y j), finSum_mul_left (y i)]
        refine finSum_congr fun a => ?_
        rw [finSum_mul_right (y j), finSum_mul_left (y i)]

/-- General d-dimensional Matrix Sylvester Invariance Theorem:
    For ANY tangent dimension d (including d = 11 for the frozen 12D RRC-25 GRU),
    if `mu * Q - J_s^T Q J_s = -H` entrywise, then the quadratic manifold coordinate
    `Phi_2(xi, y) = xi - y^T Q y` satisfies `Phi_2(F_2(xi, y)) = mu * Phi_2(xi, y)` identically! -/
theorem matrix_sylvester_cancels_quadratic_drift {d : Nat} (mu : R)
    (Js Q H : Fin d → Fin d → R)
    (hsylv : ∀ i j, sub (mul mu (Q i j)) (matCongruence Js Q i j) = neg (H i j))
    (p : R × (Fin d → R)) :
    matPhi2 Q (matQuadMap mu Js H p) = mul mu (matPhi2 Q p) := by
  unfold matPhi2 matQuadMap
  rw [quadForm_matVec]
  have hQdiff : quadForm H p.2 = sub (quadForm (matCongruence Js Q) p.2) (mul mu (quadForm Q p.2)) := by
    unfold quadForm
    rw [finSum_mul_left mu]
    have hmu_in : finSumAux d (fun i => mul mu (finSumAux d (fun j => mul (p.2 i) (mul (Q i j) (p.2 j))))) =
        finSumAux d (fun i => finSumAux d (fun j => mul (p.2 i) (mul (mul mu (Q i j)) (p.2 j)))) := by
      refine finSum_congr fun i => ?_
      rw [finSum_mul_left mu]
      refine finSum_congr fun j => ?_
      calc mul mu (mul (p.2 i) (mul (Q i j) (p.2 j)))
          = mul (mul mu (p.2 i)) (mul (Q i j) (p.2 j)) := (mul_assoc _ _ _).symm
        _ = mul (mul (p.2 i) mu) (mul (Q i j) (p.2 j)) := by rw [mul_comm mu (p.2 i)]
        _ = mul (p.2 i) (mul mu (mul (Q i j) (p.2 j))) := mul_assoc _ _ _
        _ = mul (p.2 i) (mul (mul mu (Q i j)) (p.2 j)) := by rw [← mul_assoc mu (Q i j)]
    rw [hmu_in, ← finSum_sub]
    refine finSum_congr fun i => ?_
    rw [← finSum_sub]
    refine finSum_congr fun j => ?_
    have hij : H i j = sub (matCongruence Js Q i j) (mul mu (Q i j)) := by
      have hneg := congrArg neg (hsylv i j)
      rw [neg_neg] at hneg
      rw [← hneg]
      unfold sub
      rw [neg_add_distrib, neg_neg, add_comm]
    rw [hij, sub_mul, mul_sub]
  rw [hQdiff, mul_sub]
  unfold sub
  rw [add_assoc, add_assoc]
  congr 1
  rw [add_comm (neg (mul mu (quadForm Q p.2))), ← add_assoc, add_neg, zero_add]

theorem matrix_quadratic_iter_amplifies {d : Nat} (mu : R)
    (Js Q H : Fin d → Fin d → R)
    (hsylv : ∀ i j, sub (mul mu (Q i j)) (matCongruence Js Q i j) = neg (H i j))
    (n : Nat) (p : R × (Fin d → R)) :
    matPhi2 Q (iter (matQuadMap mu Js H) n p) = mul (pow mu n) (matPhi2 Q p) :=
  linear_left_eigenvector_iter (matQuadMap mu Js H) (matPhi2 Q) mu
    (matrix_sylvester_cancels_quadratic_drift mu Js Q H hsylv) n p

theorem matrix_quadratic_manifold_invariant {d : Nat} (mu : R)
    (Js Q H : Fin d → Fin d → R)
    (hsylv : ∀ i j, sub (mul mu (Q i j)) (matCongruence Js Q i j) = neg (H i j))
    {p : R × (Fin d → R)} (hon : matPhi2 Q p = zero) (n : Nat) :
    matPhi2 Q (iter (matQuadMap mu Js H) n p) = zero :=
  linear_tangent_plane_invariant (matQuadMap mu Js H) (matPhi2 Q) mu
    (matrix_sylvester_cancels_quadratic_drift mu Js Q H hsylv) hon n

/-- Specialization to the frozen 12D RRC-25 GRU's 11-dimensional stable tangent space. -/
theorem rrc25_11d_quadratic_manifold_invariant (mu : R)
    (Js Q H : Fin 11 → Fin 11 → R)
    (hsylv : ∀ i j, sub (mul mu (Q i j)) (matCongruence Js Q i j) = neg (H i j))
    {p : R × (Fin 11 → R)} (hon : matPhi2 Q p = zero) (n : Nat) :
    matPhi2 Q (iter (matQuadMap mu Js H) n p) = zero :=
  matrix_quadratic_manifold_invariant mu Js Q H hsylv hon n

end QuadraticManifold

section FieldQuadraticResults

variable {R : Type} [OrdField R]
open OrdRing OrdField

theorem scalar_sylvester_exists_unique_field (mu lam h_yy : R)
    (hgap : lt (mul lam lam) mu) :
    ∃ q : R, sub (mul mu q) (mul (mul lam lam) q) = neg h_yy ∧
      ∀ q', sub (mul mu q') (mul (mul lam lam) q') = neg h_yy → q' = q := by
  let g := sub mu (mul lam lam)
  have hgpos : lt zero g := sub_pos_of_lt hgap
  have hgne : g ≠ zero := hgpos.2.symm
  let q := mul (neg h_yy) (inv g)
  have hsol : sub (mul mu q) (mul (mul lam lam) q) = neg h_yy := by
    rw [← sub_mul]
    change mul g (mul (neg h_yy) (inv g)) = neg h_yy
    calc mul g (mul (neg h_yy) (inv g))
        = mul (neg h_yy) (mul g (inv g)) := by rw [← mul_assoc, mul_comm g (neg h_yy), mul_assoc]
      _ = mul (neg h_yy) one := by rw [mul_inv_cancel hgne]
      _ = neg h_yy := mul_one _
  exact ⟨q, hsol, fun q' hq' => scalar_sylvester_unique mu lam h_yy q' q hgap hq' hsol⟩

/-- Far-field quadratic Taylor fold-back obstruction:
    Whenever a principal curvature is negative (`q < 0`, as in RRC-25 with kappa_1 = -0.3324)
    and a state lies on the negative linear side (`xi < 0`), any sufficiently large tangent
    displacement (`y^2 > (-xi) * (-q)^(-1)`) causes the 2nd-order paraboloid coordinate
    `phi_2(xi, y) = xi - q * y^2` to flip strictly positive (`phi_2 > 0`). -/
theorem quadratic_jet_far_field_sign_flip (xi y q : R)
    (hq : lt q zero) (hfar : lt (mul (neg xi) (inv (neg q))) (mul y y)) :
    lt zero (scalarPhi2 q (xi, y)) := by
  have hnq_pos : lt zero (neg q) := neg_pos_of_neg hq
  have hnq_ne : neg q ≠ zero := hnq_pos.2.symm
  have hmul := mul_lt_mul_left hnq_pos hfar
  have hl : mul (neg q) (mul (neg xi) (inv (neg q))) = neg xi := by
    calc mul (neg q) (mul (neg xi) (inv (neg q)))
        = mul (neg xi) (mul (neg q) (inv (neg q))) := by
          rw [← mul_assoc, mul_comm (neg q) (neg xi), mul_assoc]
      _ = mul (neg xi) one := by rw [mul_inv_cancel hnq_ne]
      _ = neg xi := mul_one _
  rw [hl] at hmul
  have hadd := add_lt_add_left hmul xi
  rw [add_neg] at hadd
  unfold scalarPhi2 sub
  rw [← neg_mul]
  exact hadd

end FieldQuadraticResults

/-! ## Section 3: Nonlinear Remainder & CHS-01 `(Z_tau, B)` Tube-Abstention Soundness -/

section TubeAbstention

variable {R : Type} [OrdRing R]
open OrdRing

def InTube {X : Type} (phi : X → R) (tau : R) (h : X) : Prop :=
  le (neg tau) (phi h) ∧ le (phi h) tau

def RemainderBounded {X : Type} (F : X → X) (phi : X → R) (mu eta : R) : Prop :=
  ∀ h, le (sub (mul mu (phi h)) eta) (phi (F h)) ∧
       le (phi (F h)) (add (mul mu (phi h)) eta)

theorem tube_one_step_preservation_pos {X : Type} (F : X → X) (phi : X → R)
    (mu eta tau : R)
    (hrem : RemainderBounded F phi mu eta)
    (hmu : lt one mu) (htau : le eta (mul (sub mu one) tau))
    {h : X} (hout : lt tau (phi h)) :
    lt tau (phi (F h)) := by
  have hmu0 : lt zero mu := lt_trans zero_lt_one hmu
  have h1 : lt (mul mu tau) (mul mu (phi h)) := mul_lt_mul_left hmu0 hout
  have h2 : lt (sub (mul mu tau) eta) (sub (mul mu (phi h)) eta) :=
    add_lt_add_right h1 (neg eta)
  have h3 : le tau (sub (mul mu tau) eta) := by
    have hs : sub (mul mu tau) tau = mul (sub mu one) tau := by
      rw [sub_mul, one_mul]
    have hle : le eta (sub (mul mu tau) tau) := hs ▸ htau
    have hadd := add_le_add_right hle tau
    rw [sub_add_cancel] at hadd
    have hsub := add_le_add_right hadd (neg eta)
    rw [add_comm eta tau, add_assoc, add_neg, add_zero] at hsub
    exact hsub
  exact lt_of_lt_of_le (lt_of_le_of_lt h3 h2) (hrem h).1

theorem tube_one_step_preservation_neg {X : Type} (F : X → X) (phi : X → R)
    (mu eta tau : R)
    (hrem : RemainderBounded F phi mu eta)
    (hmu : lt one mu) (htau : le eta (mul (sub mu one) tau))
    {h : X} (hout : lt (phi h) (neg tau)) :
    lt (phi (F h)) (neg tau) := by
  have hmu0 : lt zero mu := lt_trans zero_lt_one hmu
  have h1 : lt (mul mu (phi h)) (mul mu (neg tau)) := mul_lt_mul_left hmu0 hout
  have h2 : lt (add (mul mu (phi h)) eta) (add (mul mu (neg tau)) eta) :=
    add_lt_add_right h1 eta
  have h3 : le (add (mul mu (neg tau)) eta) (neg tau) := by
    have hneg_tau : add (mul mu (neg tau)) eta = neg (sub (mul mu tau) eta) := by
      unfold sub
      rw [neg_add_distrib, neg_neg, mul_neg]
    have hbase : le tau (sub (mul mu tau) eta) := by
      have hs : sub (mul mu tau) tau = mul (sub mu one) tau := by
        rw [sub_mul, one_mul]
      have hle : le eta (sub (mul mu tau) tau) := hs ▸ htau
      have hadd := add_le_add_right hle tau
      rw [sub_add_cancel] at hadd
      have hsub := add_le_add_right hadd (neg eta)
      rw [add_comm eta tau, add_assoc, add_neg, add_zero] at hsub
      exact hsub
    rw [hneg_tau]
    exact neg_le_neg hbase
  exact lt_of_le_of_lt (hrem h).2 (lt_of_lt_of_le h2 h3)

theorem tube_all_step_preservation_pos {X : Type} (F : X → X) (phi : X → R)
    (mu eta tau : R)
    (hrem : RemainderBounded F phi mu eta)
    (hmu : lt one mu) (htau : le eta (mul (sub mu one) tau))
    {h : X} (hout : lt tau (phi h)) (n : Nat) :
    lt tau (phi (iter F n h)) := by
  induction n with
  | zero => exact hout
  | succ n ih => exact tube_one_step_preservation_pos F phi mu eta tau hrem hmu htau ih

theorem tube_all_step_preservation_neg {X : Type} (F : X → X) (phi : X → R)
    (mu eta tau : R)
    (hrem : RemainderBounded F phi mu eta)
    (hmu : lt one mu) (htau : le eta (mul (sub mu one) tau))
    {h : X} (hout : lt (phi h) (neg tau)) (n : Nat) :
    lt (phi (iter F n h)) (neg tau) := by
  induction n with
  | zero => exact hout
  | succ n ih => exact tube_one_step_preservation_neg F phi mu eta tau hrem hmu htau ih

theorem tube_exponential_margin_growth_pos {X : Type} (F : X → X) (phi : X → R)
    (mu eta tau delta : R)
    (hrem : RemainderBounded F phi mu eta)
    (hmu : lt one mu) (htau : le eta (mul (sub mu one) tau))
    {h : X} (hinit : le (add tau delta) (phi h)) (n : Nat) :
    le (add tau (mul (pow mu n) delta)) (phi (iter F n h)) := by
  induction n with
  | zero =>
    rw [iter_zero, pow_zero, one_mul]
    exact hinit
  | succ n ih =>
    have hmu0 : le zero mu := le_of_lt (lt_trans zero_lt_one hmu)
    have h1 : le (mul mu (add tau (mul (pow mu n) delta))) (mul mu (phi (iter F n h))) :=
      mul_le_mul_left hmu0 ih
    have h2 : le (sub (mul mu (add tau (mul (pow mu n) delta))) eta)
                 (sub (mul mu (phi (iter F n h))) eta) :=
      add_le_add_right h1 (neg eta)
    have h3 : le tau (sub (mul mu tau) eta) := by
      have hs : sub (mul mu tau) tau = mul (sub mu one) tau := by rw [sub_mul, one_mul]
      have hle : le eta (sub (mul mu tau) tau) := hs ▸ htau
      have hadd := add_le_add_right hle tau
      rw [sub_add_cancel] at hadd
      have hsub := add_le_add_right hadd (neg eta)
      rw [add_comm eta tau, add_assoc, add_neg, add_zero] at hsub
      exact hsub
    have h4 : le (add tau (mul (pow mu (n + 1)) delta))
                 (sub (mul mu (add tau (mul (pow mu n) delta))) eta) := by
      rw [left_distrib, pow_succ, mul_assoc]
      unfold sub
      have hrew : add (add (mul mu tau) (mul mu (mul (pow mu n) delta))) (neg eta) =
                  add (add (mul mu tau) (neg eta)) (mul mu (mul (pow mu n) delta)) := by
        rw [add_assoc, add_comm (mul mu (mul (pow mu n) delta)) (neg eta), ← add_assoc]
      rw [hrew]
      exact add_le_add_right h3 _
    exact le_trans (le_trans h4 h2) (hrem (iter F n h)).1

/-- CHS-01 Tube-Abstention Soundness:
    Against any two basins `B_1 ⊂ {phi < 0}` and `B_2 ⊂ {phi > 0}`, predicting Basin 2
    when `phi(h) > tau` and Basin 1 when `phi(h) < -tau` (abstaining on `Z_tau`) yields
    ZERO false-basin classifications at EVERY future iterate `n : Nat`. -/
theorem tube_abstain_classifier_zero_false_basin {X : Type} (F : X → X) (phi : X → R)
    (B₁ B₂ : X → Prop) (mu eta tau : R)
    (hrem : RemainderBounded F phi mu eta)
    (hmu : lt one mu) (htau0 : le zero tau) (htau : le eta (mul (sub mu one) tau))
    (hB₁ : ∀ x, B₁ x → lt (phi x) zero)
    (hB₂ : ∀ x, B₂ x → lt zero (phi x)) :
    (∀ h, lt tau (phi h) → ∀ n, ¬ B₁ (iter F n h)) ∧
    (∀ h, lt (phi h) (neg tau) → ∀ n, ¬ B₂ (iter F n h)) := by
  constructor
  · intro h hout n hmem
    have hpos := lt_of_le_of_lt htau0 (tube_all_step_preservation_pos F phi mu eta tau hrem hmu htau hout n)
    exact not_lt_of_le (le_of_lt hpos) (hB₁ _ hmem)
  · intro h hout n hmem
    have hnt0 : le (neg tau) zero := by
      have := neg_le_neg htau0
      rw [neg_zero] at this
      exact this
    have hneg := lt_of_lt_of_le (tube_all_step_preservation_neg F phi mu eta tau hrem hmu htau hout n) hnt0
    exact not_lt_of_le (le_of_lt (hB₂ _ hmem)) hneg

theorem tube_exclusion_monotone {X : Type} (phi : X → R) {tau₁ tau₂ : R}
    (hle : le tau₁ tau₂) (h : X) :
    InTube phi tau₁ h → InTube phi tau₂ h := by
  intro ⟨hlo, hhi⟩
  exact ⟨le_trans (neg_le_neg hle) hlo, le_trans hhi hle⟩

theorem tube_nonabstain_expands {X : Type} (phi : X → R) {tau₁ tau₂ : R}
    (hle : le tau₁ tau₂) (h : X) :
    ¬ InTube phi tau₂ h → ¬ InTube phi tau₁ h :=
  fun hnot hin => hnot (tube_exclusion_monotone phi hle h hin)

end TubeAbstention

section FieldTubeResults

variable {R : Type} [OrdField R]
open OrdRing OrdField

theorem tube_minimal_sound_threshold_field (mu eta : R)
    (hmu : lt one mu) (heta : le zero eta) :
    let tau_star := mul eta (inv (sub mu one))
    le zero tau_star ∧
    mul (sub mu one) tau_star = eta ∧
    ∀ tau, le eta (mul (sub mu one) tau) → le tau_star tau := by
  have hgpos : lt zero (sub mu one) := sub_pos_of_lt hmu
  have hgne : sub mu one ≠ zero := hgpos.2.symm
  have hinv_pos : lt zero (inv (sub mu one)) := inv_pos hgpos
  refine ⟨mul_nonneg heta (le_of_lt hinv_pos), ?_, ?_⟩
  · calc mul (sub mu one) (mul eta (inv (sub mu one)))
        = mul eta (mul (sub mu one) (inv (sub mu one))) := by
          rw [← mul_assoc, mul_comm (sub mu one) eta, mul_assoc]
      _ = mul eta one := by rw [mul_inv_cancel hgne]
      _ = eta := mul_one eta
  · intro tau htau
    have hm := mul_le_mul_right (le_of_lt hinv_pos) htau
    have hr : mul (mul (sub mu one) tau) (inv (sub mu one)) = tau := by
      calc mul (mul (sub mu one) tau) (inv (sub mu one))
          = mul tau (mul (sub mu one) (inv (sub mu one))) := by
            rw [mul_comm (sub mu one) tau, mul_assoc]
        _ = mul tau one := by rw [mul_inv_cancel hgne]
        _ = tau := mul_one tau
    rw [hr] at hm
    exact hm

/-- Smaller local nonlinear remainder (`eta_2 < eta_1`, as for `phi_2` vs `phi_1` near `s*`)
    strictly shrinks the minimal sound separatrix tube radius `tau* = eta / (mu - 1)`. -/
theorem tighter_remainder_shrinks_tube_threshold (mu eta₁ eta₂ : R)
    (hmu : lt one mu) (hbetter : lt eta₂ eta₁) :
    lt (mul eta₂ (inv (sub mu one))) (mul eta₁ (inv (sub mu one))) :=
  mul_lt_mul_right (inv_pos (sub_pos_of_lt hmu)) hbetter

end FieldTubeResults

/-- Concrete exact-rational witness instantiated at the frozen RRC-25 GRU saddle gap
    (mu = 1613/1000 > (967/1000)^2 = 935089/1000000): proves existence and uniqueness of
    the Sylvester curvature solution over `ExactRat` for any rational Hessian entry `h_yy`. -/
theorem exactRat_rrc25_sylvester_gap_witness (h_yy : ExactRat) :
    let mu : ExactRat := ExactRat.mk 1613 1000 (by decide)
    let lam : ExactRat := ExactRat.mk 967 1000 (by decide)
    ∃ q : ExactRat,
      OrdRing.sub (OrdRing.mul mu q) (OrdRing.mul (OrdRing.mul lam lam) q) = OrdRing.neg h_yy ∧
      ∀ q', OrdRing.sub (OrdRing.mul mu q') (OrdRing.mul (OrdRing.mul lam lam) q') = OrdRing.neg h_yy →
        q' = q := by
  have hgap : OrdRing.lt
      (OrdRing.mul (ExactRat.mk 967 1000 (by decide)) (ExactRat.mk 967 1000 (by decide)))
      (ExactRat.mk 1613 1000 (by decide)) := by
    rw [ExactRat.mul_mk]
    exact ExactRat.lt_of_cross _ _ (by decide)
  exact scalar_sylvester_exists_unique_field
    (ExactRat.mk 1613 1000 (by decide)) (ExactRat.mk 967 1000 (by decide)) h_yy hgap

/-! ## Section 4: Axiom Audit Prints (31 Public Theorems) -/

#print axioms linear_left_eigenvector_iter
#print axioms linear_tangent_plane_invariant
#print axioms linear_sign_invariant_pos
#print axioms linear_sign_invariant_neg
#print axioms linear_strict_expansion_step_pos
#print axioms linear_bernoulli_separation_pos
#print axioms linear_entry_step_lower_bound
#print axioms linear_opposite_signs_disjoint_orbits
#print axioms scalar_sylvester_cancels_quadratic_drift
#print axioms scalar_quadratic_iter_amplifies
#print axioms scalar_quadratic_manifold_invariant
#print axioms scalar_quadratic_sign_invariant_pos
#print axioms scalar_quadratic_sign_invariant_neg
#print axioms scalar_sylvester_unique
#print axioms scalar_sylvester_exists_unique_field
#print axioms matrix_sylvester_cancels_quadratic_drift
#print axioms matrix_quadratic_iter_amplifies
#print axioms matrix_quadratic_manifold_invariant
#print axioms rrc25_11d_quadratic_manifold_invariant
#print axioms quadratic_jet_far_field_sign_flip
#print axioms tube_one_step_preservation_pos
#print axioms tube_one_step_preservation_neg
#print axioms tube_all_step_preservation_pos
#print axioms tube_all_step_preservation_neg
#print axioms tube_exponential_margin_growth_pos
#print axioms tube_abstain_classifier_zero_false_basin
#print axioms tube_exclusion_monotone
#print axioms tube_nonabstain_expands
#print axioms tube_minimal_sound_threshold_field
#print axioms tighter_remainder_shrinks_tube_threshold
#print axioms exactRat_rrc25_sylvester_gap_witness

end NOR10C
