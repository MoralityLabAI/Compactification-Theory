/-
AEG-02: Algebraic Exceptional-Locus Exact Verifier Soundness (Formal Core)

Mechanizes in pure Lean 4.34.1 (no Mathlib, complete proofs, standard Lean axioms only):
1. Exact non-square bracket certificate soundness (`s >= 0 -> s^2 < D -> D < (s+1)^2 -> k^2 != D`)
   plus integral closure of Z in Q for squares (`p^2 = D * q^2 -> exists k, k^2 = D`),
   proving that an integer square-root bracket blocks rational squares over Q.
2. 2x2x2 Cayley hyperdeterminant GL2^3 invariance, scaling law, exact rank-2 factorization
   `Det(rank2) = det(u)^2 * det(v)^2 * det(w)^2`, all-6-minor flattening obstructions for
   each mode (u, v, w), and full authorization soundness + mutual exclusivity of
   `RANK2_OVER_Q` (`HasRank2OverQ`) vs `OBSTRUCTED_OVER_Q` (`ObstructedOverQ`).
3. Quotient-multiplication divisibility certificate soundness (`E * Q = W`), uniqueness of
   exact quotients, arbitrary-arity Bezout coprimality soundness (`sum b_i f_i = 1`),
   certified GCD-step soundness (`g*q = a, g*p = b, u*q + v*p = 1`), linear dependence ->
   vanishing Wronskian (`r = 2, 3`), mutual exclusivity of `OUTSIDE_Z` vs `ON_EXCEPTIONAL_LOCUS`,
   and generic AEG two-tier authorization soundness (zero false certifications).
-/

namespace AEG02

/-! ## 1. Exact Non-Square Bracket & Rational-Square Integrality Soundness -/

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

theorem int_sq_le_mono (a b : Int) (ha : 0 ≤ a) (hab : a ≤ b) : a * a ≤ b * b := by
  have hb : 0 ≤ b := Int.le_trans ha hab
  have h1 : a * a ≤ a * b := Int.mul_le_mul_of_nonneg_left hab ha
  have h2 : a * b ≤ b * b := Int.mul_le_mul_of_nonneg_right hab hb
  exact Int.le_trans h1 h2

theorem int_sq_strict_mono (a b : Int) (ha : 0 ≤ a) (hab : a < b) : a * a < b * b := by
  have hb : 0 < b := Int.lt_of_le_of_lt ha hab
  have h1 : a * a ≤ a * b := Int.mul_le_mul_of_nonneg_left (Int.le_of_lt hab) ha
  have h2 : a * b < b * b := Int.mul_lt_mul_of_pos_right hab hb
  exact Int.lt_of_le_of_lt h1 h2

theorem nonsquare_bracket_pos (D s : Int) (hlo : s * s < D) : D > 0 := by
  have hnn : 0 ≤ s * s := int_sq_nonneg s
  omega

/-- Exact non-square bracket certificate soundness over `Int`:
    if `s >= 0` and `s^2 < D < (s+1)^2`, then `D` is not the square of any integer `k`. -/
theorem nonsquare_bracket_sound (D s : Int) (hs : s ≥ 0)
    (hlo : s * s < D) (hhi : D < (s + 1) * (s + 1)) :
    ∀ k : Int, k * k ≠ D := by
  intro k hk
  have hNonnegCase : ∀ m : Int, m ≥ 0 → m * m ≠ D := by
    intro m hm hmEq
    by_cases hle : m ≤ s
    · have hsq : m * m ≤ s * s := int_sq_le_mono m s hm hle
      omega
    · have hge : s + 1 ≤ m := by omega
      have hs1 : 0 ≤ s + 1 := by omega
      have hsq : (s + 1) * (s + 1) ≤ m * m := int_sq_le_mono (s + 1) m hs1 hge
      omega
  rcases Int.le_total 0 k with hpos | hneg
  · exact hNonnegCase k hpos hk
  · have hnegEq : (-k) * (-k) = D := by grind
    exact hNonnegCase (-k) (by omega) hnegEq

/-- Coprime square divisibility over `Nat`: if `gcd a b = 1` and `b ∣ a * a`, then `b = 1`. -/
theorem nat_coprime_sq_dvd_one (a b : Nat) (hcop : Nat.gcd a b = 1) (hdvd : b ∣ a * a) :
    b = 1 := by
  have hcb : Nat.Coprime b a := by
    unfold Nat.Coprime
    rw [Nat.gcd_comm]
    exact hcop
  have hdvdA : b ∣ a := Nat.Coprime.dvd_of_dvd_mul_left hcb hdvd
  have hdvdGcd : b ∣ Nat.gcd a b := Nat.dvd_gcd hdvdA (Nat.dvd_refl b)
  rw [hcop] at hdvdGcd
  exact Nat.eq_one_of_dvd_one hdvdGcd

/-- Integral closure of `Nat` squares in `Q`: if `p^2 = d * q^2` with `q != 0`,
    then `d` is already a `Nat` square. -/
theorem nat_rat_sq_is_nat_sq (d p q : Nat) (hq : q ≠ 0) (heq : p * p = d * (q * q)) :
    ∃ k : Nat, k * k = d := by
  let g := Nat.gcd p q
  have hgPos : 0 < g := Nat.gcd_pos_of_pos_right p (Nat.pos_of_ne_zero hq)
  have hgp : g ∣ p := Nat.gcd_dvd_left p q
  have hgq : g ∣ q := Nat.gcd_dvd_right p q
  let p' := p / g
  let q' := q / g
  have hpEq : p = g * p' := (Nat.mul_div_cancel' hgp).symm
  have hqEq : q = g * q' := (Nat.mul_div_cancel' hgq).symm
  have hGcdMul : g * Nat.gcd p' q' = g * 1 := by
    rw [← Nat.gcd_mul_left, ← hpEq, ← hqEq, Nat.mul_one]
  have hcop : Nat.gcd p' q' = 1 := Nat.eq_of_mul_eq_mul_left hgPos hGcdMul
  have hScaled : (g * g) * (p' * p') = (g * g) * (d * (q' * q')) := by
    have h1 : (g * g) * (p' * p') = p * p := by
      rw [hpEq]
      grind
    have h2 : (g * g) * (d * (q' * q')) = d * (q * q) := by
      rw [hqEq]
      grind
    rw [h1, h2, heq]
  have hggPos : 0 < g * g := Nat.mul_pos hgPos hgPos
  have hReduced : p' * p' = d * (q' * q') := Nat.eq_of_mul_eq_mul_left hggPos hScaled
  have hdvd : q' ∣ p' * p' := ⟨d * q', by rw [hReduced]; grind⟩
  have hq'1 : q' = 1 := nat_coprime_sq_dvd_one p' q' hcop hdvd
  rw [hq'1, Nat.mul_one] at hReduced
  exact ⟨p', hReduced⟩

/-- Integral closure of `Int` squares in `Q`: if `p^2 = D * q^2` with `q != 0`,
    then `D = k^2` for some integer `k`. -/
theorem int_rat_sq_is_int_sq (D p q : Int) (hq : q ≠ 0) (heq : p * p = D * (q * q)) :
    ∃ k : Int, k * k = D := by
  have hq2Pos : 0 < q * q := by
    have hnn := int_sq_nonneg q
    have hne : q * q ≠ 0 := Int.mul_ne_zero hq hq
    omega
  have hp2Nonneg : 0 ≤ p * p := int_sq_nonneg p
  have hDNonneg : 0 ≤ D := by
    rcases Int.le_total 0 D with hge | hle
    · exact hge
    · by_cases h0 : D = 0
      · omega
      · have hDNeg : D < 0 := by omega
        have hProdNeg : D * (q * q) < 0 := Int.mul_neg_of_neg_of_pos hDNeg hq2Pos
        omega
  have hDNat : (D.toNat : Int) = D := Int.toNat_of_nonneg hDNonneg
  have hNatEq : p.natAbs * p.natAbs = D.toNat * (q.natAbs * q.natAbs) := by
    have hpAbs : (p.natAbs : Int) * (p.natAbs : Int) = p * p := Int.natAbs_mul_self
    have hqAbs : (q.natAbs : Int) * (q.natAbs : Int) = q * q := Int.natAbs_mul_self
    have hInt : ((p.natAbs * p.natAbs : Nat) : Int) =
        ((D.toNat * (q.natAbs * q.natAbs) : Nat) : Int) := by
      simp only [Int.natCast_mul, hpAbs, hqAbs, hDNat]
      exact heq
    exact Int.ofNat.inj hInt
  have hqNatNe : q.natAbs ≠ 0 := Int.natAbs_ne_zero.mpr hq
  rcases nat_rat_sq_is_nat_sq D.toNat p.natAbs q.natAbs hqNatNe hNatEq with ⟨k, hk⟩
  refine ⟨(k : Int), ?_⟩
  have hInt : ((k * k : Nat) : Int) = (D.toNat : Int) := by rw [hk]
  simp only [Int.natCast_mul, hDNat] at hInt
  exact hInt

/-- An integer bracket `s^2 < D < (s+1)^2` (with `s >= 0`) blocks ALL rational squares `D = (p/q)^2`. -/
theorem nonsquare_bracket_blocks_rat_sq (D s p q : Int) (hs : s ≥ 0)
    (hlo : s * s < D) (hhi : D < (s + 1) * (s + 1)) (hq : q ≠ 0) :
    p * p ≠ D * (q * q) := by
  intro heq
  rcases int_rat_sq_is_int_sq D p q hq heq with ⟨k, hk⟩
  exact nonsquare_bracket_sound D s hs hlo hhi k hk

/-! ## 2. 2x2x2 Cayley Hyperdeterminant, All-Minor Flattening Obstructions & Exclusivity -/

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

def scaleT (c : Int) (T : Tensor222) : Tensor222 where
  a000 := c * T.a000
  a001 := c * T.a001
  a010 := c * T.a010
  a011 := c * T.a011
  a100 := c * T.a100
  a101 := c * T.a101
  a110 := c * T.a110
  a111 := c * T.a111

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

theorem ghz_hyperdet : hyperdet ghzTensor = 1 := by decide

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

theorem hyperdet_scale (c : Int) (T : Tensor222) :
    hyperdet (scaleT c T) = (c * c) * (c * c) * hyperdet T := by
  have h : scaleT c T = applyU c 0 0 c T := by
    dsimp [scaleT, applyU]
    congr 1 <;> grind
  rw [h, hyperdet_gl2_u]
  grind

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

/-- The 6 column pairs `0 <= c1 < c2 < 4` of a `2 x 4` tensor flattening. -/
inductive MinorPair where
  | p01 | p02 | p03 | p12 | p13 | p23
  deriving DecidableEq

/-- Exact `2 x 2` minor of mode-1 (`u`) flattening `[a000,a001,a010,a011; a100,a101,a110,a111]`. -/
def minorU (T : Tensor222) : MinorPair → Int
  | .p01 => T.a000 * T.a101 - T.a001 * T.a100
  | .p02 => T.a000 * T.a110 - T.a010 * T.a100
  | .p03 => T.a000 * T.a111 - T.a011 * T.a100
  | .p12 => T.a001 * T.a110 - T.a010 * T.a101
  | .p13 => T.a001 * T.a111 - T.a011 * T.a101
  | .p23 => T.a010 * T.a111 - T.a011 * T.a110

/-- Exact `2 x 2` minor of mode-2 (`v`) flattening `[a000,a001,a100,a101; a010,a011,a110,a111]`. -/
def minorV (T : Tensor222) : MinorPair → Int
  | .p01 => T.a000 * T.a011 - T.a001 * T.a010
  | .p02 => T.a000 * T.a110 - T.a100 * T.a010
  | .p03 => T.a000 * T.a111 - T.a101 * T.a010
  | .p12 => T.a001 * T.a110 - T.a100 * T.a011
  | .p13 => T.a001 * T.a111 - T.a101 * T.a011
  | .p23 => T.a100 * T.a111 - T.a101 * T.a110

/-- Exact `2 x 2` minor of mode-3 (`w`) flattening `[a000,a010,a100,a110; a001,a011,a101,a111]`. -/
def minorW (T : Tensor222) : MinorPair → Int
  | .p01 => T.a000 * T.a011 - T.a010 * T.a001
  | .p02 => T.a000 * T.a101 - T.a100 * T.a001
  | .p03 => T.a000 * T.a111 - T.a110 * T.a001
  | .p12 => T.a010 * T.a101 - T.a100 * T.a011
  | .p13 => T.a010 * T.a111 - T.a110 * T.a011
  | .p23 => T.a100 * T.a111 - T.a110 * T.a101

theorem minorU_scale (c : Int) (T : Tensor222) (mp : MinorPair) :
    minorU (scaleT c T) mp = (c * c) * minorU T mp := by
  cases mp <;> dsimp [minorU, scaleT] <;> grind

theorem minorV_scale (c : Int) (T : Tensor222) (mp : MinorPair) :
    minorV (scaleT c T) mp = (c * c) * minorV T mp := by
  cases mp <;> dsimp [minorV, scaleT] <;> grind

theorem minorW_scale (c : Int) (T : Tensor222) (mp : MinorPair) :
    minorW (scaleT c T) mp = (c * c) * minorW T mp := by
  cases mp <;> dsimp [minorW, scaleT] <;> grind

/-- If `det(u1, u2) = 0`, EVERY `2 x 2` minor of the mode-1 flattening of `rank2` vanishes. -/
theorem rank2_all_minorU_zero
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (hu : u10 * u21 - u11 * u20 = 0) (mp : MinorPair) :
    minorU (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) mp = 0 := by
  cases mp <;> dsimp [minorU, rank2, addT, rank1] <;> grind

/-- If `det(v1, v2) = 0`, EVERY `2 x 2` minor of the mode-2 flattening of `rank2` vanishes. -/
theorem rank2_all_minorV_zero
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (hv : v10 * v21 - v11 * v20 = 0) (mp : MinorPair) :
    minorV (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) mp = 0 := by
  cases mp <;> dsimp [minorV, rank2, addT, rank1] <;> grind

/-- If `det(w1, w2) = 0`, EVERY `2 x 2` minor of the mode-3 flattening of `rank2` vanishes. -/
theorem rank2_all_minorW_zero
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (hw : w10 * w21 - w11 * w20 = 0) (mp : MinorPair) :
    minorW (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) mp = 0 := by
  cases mp <;> dsimp [minorW, rank2, addT, rank1] <;> grind

/-- Rational rank-<=2 existence over `Q` (via common denominator clearing `c != 0`). -/
def HasRank2OverQ (T : Tensor222) : Prop :=
  ∃ c : Int, c ≠ 0 ∧
    ∃ u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int,
      scaleT c T = rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21

def ObstructedNegDet (T : Tensor222) : Prop :=
  hyperdet T < 0

def ObstructedNonsquare (T : Tensor222) : Prop :=
  ∃ s : Int, s ≥ 0 ∧ s * s < hyperdet T ∧ hyperdet T < (s + 1) * (s + 1)

def ObstructedVDetMinors (T : Tensor222) : Prop :=
  hyperdet T = 0 ∧
    (∃ mu : MinorPair, minorU T mu ≠ 0) ∧
    (∃ mv : MinorPair, minorV T mv ≠ 0) ∧
    (∃ mw : MinorPair, minorW T mw ≠ 0)

def ObstructedOverQ (T : Tensor222) : Prop :=
  ObstructedNegDet T ∨ ObstructedNonsquare T ∨ ObstructedVDetMinors T

/-- Every tensor with a rational rank-2 decomposition has integer-square Cayley hyperdeterminant. -/
theorem rank2_over_q_hyperdet_is_int_sq (T : Tensor222) (h : HasRank2OverQ T) :
    ∃ k : Int, k * k = hyperdet T := by
  rcases h with ⟨c, hc, u10, u11, v10, v11, w10, w11, u20, u21, v20, v21, w20, w21, hEq⟩
  have hDet : hyperdet (scaleT c T) =
      hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) := by
    rw [hEq]
  rw [hyperdet_scale, rank2_hyperdet_formula] at hDet
  let p := (u10 * u21 - u11 * u20) * (v10 * v21 - v11 * v20) * (w10 * w21 - w11 * w20)
  have hc2Ne : c * c ≠ 0 := Int.mul_ne_zero hc hc
  have hRatSq : p * p = hyperdet T * ((c * c) * (c * c)) := by
    dsimp [p]
    grind
  exact int_rat_sq_is_int_sq (hyperdet T) p (c * c) hc2Ne hRatSq

theorem obstructed_neg_det_sound (T : Tensor222) (hNeg : ObstructedNegDet T) :
    ¬ HasRank2OverQ T := by
  intro hR2
  rcases rank2_over_q_hyperdet_is_int_sq T hR2 with ⟨k, hk⟩
  have hnn : 0 ≤ k * k := int_sq_nonneg k
  dsimp [ObstructedNegDet] at hNeg
  omega

theorem obstructed_nonsquare_sound (T : Tensor222) (hNS : ObstructedNonsquare T) :
    ¬ HasRank2OverQ T := by
  intro hR2
  rcases hNS with ⟨s, hs, hlo, hhi⟩
  rcases rank2_over_q_hyperdet_is_int_sq T hR2 with ⟨k, hk⟩
  exact nonsquare_bracket_sound (hyperdet T) s hs hlo hhi k hk

theorem obstructed_vdet_minors_sound (T : Tensor222) (hObs : ObstructedVDetMinors T) :
    ¬ HasRank2OverQ T := by
  intro hR2
  rcases hObs with ⟨hDet0, ⟨mu, hmu⟩, ⟨mv, hmv⟩, ⟨mw, hmw⟩⟩
  rcases hR2 with ⟨c, hc, u10, u11, v10, v11, w10, w11, u20, u21, v20, v21, w20, w21, hEq⟩
  have hScaledDet : hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) = 0 := by
    rw [← hEq, hyperdet_scale, hDet0]
    grind
  rw [rank2_hyperdet_formula] at hScaledDet
  have hProd : (u10 * u21 - u11 * u20) * (v10 * v21 - v11 * v20) * (w10 * w21 - w11 * w20) = 0 := by
    rcases Int.mul_eq_zero.mp hScaledDet with h | h <;> exact h
  have hc2Ne : c * c ≠ 0 := Int.mul_ne_zero hc hc
  rcases Int.mul_eq_zero.mp hProd with h12 | hw
  · rcases Int.mul_eq_zero.mp h12 with hu | hv
    · have hm := rank2_all_minorU_zero u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 hu mu
      rw [← hEq, minorU_scale] at hm
      exact Int.mul_ne_zero hc2Ne hmu hm
    · have hm := rank2_all_minorV_zero u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 hv mv
      rw [← hEq, minorV_scale] at hm
      exact Int.mul_ne_zero hc2Ne hmv hm
  · have hm := rank2_all_minorW_zero u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 hw mw
    rw [← hEq, minorW_scale] at hm
    exact Int.mul_ne_zero hc2Ne hmw hm

/-- Complete mutual exclusivity of `RANK2_OVER_Q` and `OBSTRUCTED_OVER_Q` across all `Tensor222`. -/
theorem tensor_verdicts_mutually_exclusive (T : Tensor222) :
    ¬ (HasRank2OverQ T ∧ ObstructedOverQ T) := by
  rintro ⟨hR2, hNeg | hNS | hVDet⟩
  · exact obstructed_neg_det_sound T hNeg hR2
  · exact obstructed_nonsquare_sound T hNS hR2
  · exact obstructed_vdet_minors_sound T hVDet hR2

/-! ## 3. Quotient-Multiplication Divisibility, Bezout GCD & Linear-Dependence Certificates -/

/-- Minimal commutative ring interface (e.g., `Q[t]`) for polynomial certificate soundness. -/
structure CommRing (R : Type) where
  zero : R
  one : R
  add : R → R → R
  mul : R → R → R
  neg : R → R
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_left_neg : ∀ a, add (neg a) a = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)

def Divides {R : Type} (CR : CommRing R) (d x : R) : Prop :=
  ∃ q : R, CR.mul d q = x

theorem cr_mul_zero {R : Type} (CR : CommRing R) (a : R) : CR.mul a CR.zero = CR.zero := by
  have h1 : CR.mul a (CR.add CR.zero CR.zero) = CR.add (CR.mul a CR.zero) (CR.mul a CR.zero) :=
    CR.left_distrib a CR.zero CR.zero
  rw [CR.zero_add] at h1
  have h2 := congrArg (CR.add (CR.neg (CR.mul a CR.zero))) h1
  rw [CR.add_left_neg, ← CR.add_assoc, CR.add_left_neg, CR.zero_add] at h2
  exact h2.symm

theorem cr_zero_mul {R : Type} (CR : CommRing R) (a : R) : CR.mul CR.zero a = CR.zero := by
  rw [CR.mul_comm]
  exact cr_mul_zero CR a

theorem cr_right_distrib {R : Type} (CR : CommRing R) (a b c : R) :
    CR.mul (CR.add a b) c = CR.add (CR.mul a c) (CR.mul b c) := by
  rw [CR.mul_comm, CR.left_distrib, CR.mul_comm c a, CR.mul_comm c b]

/-- Quotient-multiplication divisibility certificate soundness:
    supplying any `Q` such that `E * Q = W` certifies exact divisibility `E ∣ W`. -/
theorem quotient_mul_divides {R : Type} (CR : CommRing R) (E Q W : R)
    (hCert : CR.mul E Q = W) : Divides CR E W :=
  ⟨Q, hCert⟩

/-- Over an integral domain (no zero divisors), a valid quotient certificate `E * Q = W`
    for a nonzero Wronskian `W != 0` forces both `E != 0` and `Q != 0`. -/
theorem quotient_mul_nonzero_factors {R : Type} (CR : CommRing R)
    (E Q W : R) (hCert : CR.mul E Q = W) (hW : W ≠ CR.zero) :
    E ≠ CR.zero ∧ Q ≠ CR.zero := by
  constructor
  · intro hE
    rw [hE, cr_zero_mul] at hCert
    exact hW hCert.symm
  · intro hQ
    rw [hQ, cr_mul_zero] at hCert
    exact hW hCert.symm

/-- Over an integral domain, the certified quotient `Q` in `E * Q = W` is unique when `E != 0`. -/
theorem quotient_mul_unique {R : Type} (CR : CommRing R)
    (hDomain : ∀ a b : R, CR.mul a b = CR.zero → a = CR.zero ∨ b = CR.zero)
    (E Q₁ Q₂ W : R) (hE : E ≠ CR.zero)
    (h1 : CR.mul E Q₁ = W) (h2 : CR.mul E Q₂ = W) : Q₁ = Q₂ := by
  have hNegMul : ∀ x y : R, CR.mul x (CR.neg y) = CR.neg (CR.mul x y) := by
    intro x y
    have hsum : CR.add (CR.mul x (CR.neg y)) (CR.mul x y) = CR.zero := by
      rw [← CR.left_distrib, CR.add_left_neg, cr_mul_zero]
    have hstep := congrArg (CR.add (CR.neg (CR.mul x y))) hsum
    rw [CR.add_comm (CR.neg (CR.mul x y)) (CR.add _ _), CR.add_assoc,
        CR.add_comm (CR.mul x y) (CR.neg (CR.mul x y)), CR.add_left_neg,
        CR.add_comm _ CR.zero, CR.zero_add, CR.add_comm _ CR.zero, CR.zero_add] at hstep
    exact hstep
  have hDiff : CR.mul E (CR.add (CR.neg Q₂) Q₁) = CR.zero := by
    rw [CR.left_distrib, hNegMul, h1, h2, CR.add_left_neg]
  rcases hDomain E (CR.add (CR.neg Q₂) Q₁) hDiff with hE0 | hQ0
  · exact absurd hE0 hE
  · have hAdd := congrArg (CR.add Q₂) hQ0
    rw [← CR.add_assoc, CR.add_comm Q₂ (CR.neg Q₂), CR.add_left_neg, CR.zero_add,
        CR.add_comm Q₂ CR.zero, CR.zero_add] at hAdd
    exact hAdd

theorem divides_add {R : Type} (CR : CommRing R) (d x y : R)
    (hx : Divides CR d x) (hy : Divides CR d y) : Divides CR d (CR.add x y) := by
  rcases hx with ⟨qx, hqx⟩
  rcases hy with ⟨qy, hqy⟩
  refine ⟨CR.add qx qy, ?_⟩
  rw [CR.left_distrib, hqx, hqy]

theorem divides_mul_left {R : Type} (CR : CommRing R) (d c x : R)
    (hx : Divides CR d x) : Divides CR d (CR.mul c x) := by
  rcases hx with ⟨q, hq⟩
  refine ⟨CR.mul c q, ?_⟩
  rw [← CR.mul_assoc, CR.mul_comm d c, CR.mul_assoc, hq]

/-- Two-term Bezout coprimality certificate soundness: `u*a + v*b = 1` forces every common divisor to divide `1`. -/
theorem bezout_coprime_sound {R : Type} (CR : CommRing R) (a b u v d : R)
    (hBez : CR.add (CR.mul u a) (CR.mul v b) = CR.one)
    (hda : Divides CR d a) (hdb : Divides CR d b) : Divides CR d CR.one := by
  rw [← hBez]
  exact divides_add CR d _ _ (divides_mul_left CR d u a hda) (divides_mul_left CR d v b hdb)

/-- Arbitrary-arity polynomial linear combination `sum_i b_i * f_i`. -/
def ringLinComb {R : Type} (CR : CommRing R) : List (R × R) → R
  | [] => CR.zero
  | (b, f) :: tl => CR.add (CR.mul b f) (ringLinComb CR tl)

/-- Arbitrary-arity Bezout coprimality certificate soundness (`sum_{i=0}^r b_i f_i = 1`):
    every common divisor `d` of all `f_i` divides `1` (proving `gcd(f_0, ..., f_r) = 1`). -/
theorem bezout_list_coprime_sound {R : Type} (CR : CommRing R) (pairs : List (R × R)) (d : R)
    (hBez : ringLinComb CR pairs = CR.one)
    (hDivAll : ∀ bf, bf ∈ pairs → Divides CR d bf.2) :
    Divides CR d CR.one := by
  have hDivComb : ∀ ps : List (R × R),
      (∀ bf, bf ∈ ps → Divides CR d bf.2) → Divides CR d (ringLinComb CR ps) := by
    intro ps
    induction ps with
    | nil =>
      intro _
      exact ⟨CR.zero, cr_mul_zero CR d⟩
    | cons bf tl ih =>
      intro hall
      dsimp [ringLinComb]
      have hHead := divides_mul_left CR d bf.1 bf.2 (hall bf (List.Mem.head _))
      have hTail := ih (fun x hx => hall x (List.Mem.tail _ hx))
      exact divides_add CR d _ _ hHead hTail
  rw [← hBez]
  exact hDivComb pairs hDivAll

/-- Excess-chain GCD-step certificate soundness:
    verifying `g * q = a`, `g * p = b`, and `u * q + v * p = 1` proves that `g` is a greatest
    common divisor of `a` and `b` (it divides both, and every common divisor `d` divides `g`). -/
theorem gcd_certificate_sound {R : Type} (CR : CommRing R) (a b g q p u v : R)
    (hga : CR.mul g q = a) (hgb : CR.mul g p = b)
    (hBez : CR.add (CR.mul u q) (CR.mul v p) = CR.one) :
    (Divides CR g a ∧ Divides CR g b) ∧
    (∀ d : R, Divides CR d a → Divides CR d b → Divides CR d g) := by
  refine ⟨⟨⟨q, hga⟩, ⟨p, hgb⟩⟩, ?_⟩
  intro d hda hdb
  have hLin : CR.add (CR.mul u a) (CR.mul v b) = g := by
    rw [← hga, ← hgb]
    have h1 : CR.mul u (CR.mul g q) = CR.mul (CR.mul u q) g := by
      rw [← CR.mul_assoc, CR.mul_comm u g, CR.mul_assoc, CR.mul_comm g (CR.mul u q)]
    have h2 : CR.mul v (CR.mul g p) = CR.mul (CR.mul v p) g := by
      rw [← CR.mul_assoc, CR.mul_comm v g, CR.mul_assoc, CR.mul_comm g (CR.mul v p)]
    rw [h1, h2, ← cr_right_distrib, hBez, CR.one_mul]
  rw [← hLin]
  exact divides_add CR d _ _ (divides_mul_left CR d u a hda) (divides_mul_left CR d v b hdb)

/-- 2x2 Wronskian vanishing from nontrivial linear dependence (soundness of `ON_EXCEPTIONAL_LOCUS` at `r = 2`). -/
theorem linear_dep_implies_wronskian2_zero (c0 c1 f0 f1 df0 df1 : Int)
    (hNe : c0 ≠ 0 ∨ c1 ≠ 0)
    (h0 : c0 * f0 + c1 * f1 = 0)
    (h1 : c0 * df0 + c1 * df1 = 0) :
    f0 * df1 - df0 * f1 = 0 := by
  rcases hNe with hc0 | hc1
  · have hMul : c0 * (f0 * df1 - df0 * f1) = 0 := by grind
    rcases Int.mul_eq_zero.mp hMul with h | h
    · exact absurd h hc0
    · exact h
  · have hMul : c1 * (f0 * df1 - df0 * f1) = 0 := by grind
    rcases Int.mul_eq_zero.mp hMul with h | h
    · exact absurd h hc1
    · exact h

/-- 3x3 Wronskian determinant for `(f0, f1, f2)` and their first two derivatives. -/
def wronskian3 (f0 f1 f2 df0 df1 df2 d2f0 d2f1 d2f2 : Int) : Int :=
  f0 * (df1 * d2f2 - d2f1 * df2)
  - df0 * (f1 * d2f2 - d2f1 * f2)
  + d2f0 * (f1 * df2 - df1 * f2)

/-- 3x3 Wronskian vanishing from nontrivial linear dependence (soundness of `ON_EXCEPTIONAL_LOCUS` at `r = 3`). -/
theorem linear_dep_implies_wronskian3_zero
    (c0 c1 c2 f0 f1 f2 df0 df1 df2 d2f0 d2f1 d2f2 : Int)
    (hNe : c0 ≠ 0 ∨ c1 ≠ 0 ∨ c2 ≠ 0)
    (h0 : c0 * f0 + c1 * f1 + c2 * f2 = 0)
    (h1 : c0 * df0 + c1 * df1 + c2 * df2 = 0)
    (h2 : c0 * d2f0 + c1 * d2f1 + c2 * d2f2 = 0) :
    wronskian3 f0 f1 f2 df0 df1 df2 d2f0 d2f1 d2f2 = 0 := by
  dsimp [wronskian3]
  rcases hNe with hc0 | hc1 | hc2
  · have hMul : c0 * (f0 * (df1 * d2f2 - d2f1 * df2)
        - df0 * (f1 * d2f2 - d2f1 * f2)
        + d2f0 * (f1 * df2 - df1 * f2)) = 0 := by grind
    rcases Int.mul_eq_zero.mp hMul with h | h
    · exact absurd h hc0
    · exact h
  · have hMul : c1 * (f0 * (df1 * d2f2 - d2f1 * df2)
        - df0 * (f1 * d2f2 - d2f1 * f2)
        + d2f0 * (f1 * df2 - df1 * f2)) = 0 := by grind
    rcases Int.mul_eq_zero.mp hMul with h | h
    · exact absurd h hc1
    · exact h
  · have hMul : c2 * (f0 * (df1 * d2f2 - d2f1 * df2)
        - df0 * (f1 * d2f2 - d2f1 * f2)
        + d2f0 * (f1 * df2 - df1 * f2)) = 0 := by grind
    rcases Int.mul_eq_zero.mp hMul with h | h
    · exact absurd h hc2
    · exact h

/-- Mutual exclusivity of `OUTSIDE_Z` (`W != 0`) and `ON_EXCEPTIONAL_LOCUS` (`exists c != 0, sum c_i f_i = 0`) for `r = 2`. -/
theorem vojta_verdicts_exclusive_r2 (f0 f1 df0 df1 : Int) :
    ¬ ((f0 * df1 - df0 * f1 ≠ 0) ∧
      ∃ c0 c1 : Int, (c0 ≠ 0 ∨ c1 ≠ 0) ∧ c0 * f0 + c1 * f1 = 0 ∧ c0 * df0 + c1 * df1 = 0) := by
  rintro ⟨hW, c0, c1, hNe, h0, h1⟩
  exact hW (linear_dep_implies_wronskian2_zero c0 c1 f0 f1 df0 df1 hNe h0 h1)

/-- Mutual exclusivity of `OUTSIDE_Z` (`W3 != 0`) and `ON_EXCEPTIONAL_LOCUS` (`exists c != 0, sum c_i f_i = 0`) for `r = 3`. -/
theorem vojta_verdicts_exclusive_r3 (f0 f1 f2 df0 df1 df2 d2f0 d2f1 d2f2 : Int) :
    ¬ ((wronskian3 f0 f1 f2 df0 df1 df2 d2f0 d2f1 d2f2 ≠ 0) ∧
      ∃ c0 c1 c2 : Int, (c0 ≠ 0 ∨ c1 ≠ 0 ∨ c2 ≠ 0) ∧
        c0 * f0 + c1 * f1 + c2 * f2 = 0 ∧
        c0 * df0 + c1 * df1 + c2 * df2 = 0 ∧
        c0 * d2f0 + c1 * d2f1 + c2 * d2f2 = 0) := by
  rintro ⟨hW, c0, c1, c2, hNe, h0, h1, h2⟩
  exact hW (linear_dep_implies_wronskian3_zero c0 c1 c2 f0 f1 f2 df0 df1 df2 d2f0 d2f1 d2f2 hNe h0 h1 h2)

/-! ## 4. Generic AEG Two-Tier Authorization Gate Soundness -/

inductive PolicyAction (Verdict Witness : Type) where
  | certify (v : Verdict) (w : Witness)
  | abstain
  | fallback

/-- Outcome emitted by the AEG two-tier authorization gate for any untrusted `PolicyAction`. -/
def GateEmits {Inst Verdict Witness : Type}
    (VerifierAccepts : Inst → Verdict → Witness → Prop)
    (Fallback : Inst → Verdict)
    (x : Inst) (a : PolicyAction Verdict Witness) (vOut : Verdict) : Prop :=
  match a with
  | .certify v w => VerifierAccepts x v w ∧ vOut = v
  | .abstain => False
  | .fallback => vOut = Fallback x

/-- Two-tier AEG authorization soundness: regardless of how adversarial or arbitrary the
    untrusted solver `a` is, every verdict authorized by the gate satisfies `Truth x vOut`
    (zero false certifications!). -/
theorem two_tier_authorization_sound {Inst Verdict Witness : Type}
    (Truth : Inst → Verdict → Prop)
    (VerifierAccepts : Inst → Verdict → Witness → Prop)
    (Fallback : Inst → Verdict)
    (hVerSound : ∀ x v w, VerifierAccepts x v w → Truth x v)
    (hFbSound : ∀ x, Truth x (Fallback x))
    (x : Inst) (a : PolicyAction Verdict Witness) (vOut : Verdict)
    (hEmit : GateEmits VerifierAccepts Fallback x a vOut) :
    Truth x vOut := by
  cases a with
  | certify v w =>
    rcases hEmit with ⟨hAcc, hEq⟩
    rw [hEq]
    exact hVerSound x v w hAcc
  | abstain =>
    exact False.elim hEmit
  | fallback =>
    rw [hEmit]
    exact hFbSound x

end AEG02
