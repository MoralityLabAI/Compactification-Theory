/-
  NOR-10B: Multi-Basin Separatrix Exceptional-Locus (Z, B) Stitching
  Pure Lean 4.34.1 (zero Mathlib, zero sorry/admit, standard axioms only).

  Mechanizes four theorem families:
    1. Multi-Basin Finite-Join Certificate Algebra on X \ Z (binary & finite-list induction,
       semilattice laws, shrinking exceptional locus, post-entry & block-strided persistence).
    2. Disjoint-Basin Obstruction & Separatrix Non-Emptiness (disjoint invariant balls imply
       disjoint basins; discrete intermediate-transition / bisection straddling theorem).
    3. Exact Rational Separatrix Entry-Time Divergence (canonical 1D expanding-saddle map
       over exact rationals proving NO uniform finite bound B holds without excluding a tube
       around Z = {0}, while any dyadic tube exclusion restores a uniform finite-join bound).
    4. All-Depth Multi-Basin Compactification Error Bound (1-bit terminal basin codec error
       <= max(K_i)^d * max(r_i) for all depths t >= max(T_i) + d, plus 0-bit merging obstruction).
-/

namespace NOR10B

/-! ## Section 0: Iteration Primitives and Exact Rational Arithmetic -/

def iter {X : Type} (f : X → X) : Nat → X → X
  | 0, x => x
  | n + 1, x => f (iter f n x)

theorem iter_zero {X : Type} (f : X → X) (x : X) :
    iter f 0 x = x := rfl

theorem iter_succ {X : Type} (f : X → X) (n : Nat) (x : X) :
    iter f (n + 1) x = f (iter f n x) := rfl

theorem iter_add {X : Type} (f : X → X) (m n : Nat) (x : X) :
    iter f (m + n) x = iter f m (iter f n x) := by
  induction m with
  | zero => simp [iter]
  | succ m ih =>
    have h : m + 1 + n = (m + n) + 1 := by omega
    rw [h, iter_succ, iter_succ, ih]

theorem iter_succ_inner {X : Type} (f : X → X) (n : Nat) (x : X) :
    iter f (n + 1) x = iter f n (f x) := by
  rw [iter_add f n 1 x]
  rfl

structure RatVal where
  num : Int
  den : Nat
  den_pos : 0 < den

namespace RatVal

def zero : RatVal := ⟨0, 1, by decide⟩
def one : RatVal := ⟨1, 1, by decide⟩
def negOne : RatVal := ⟨-1, 1, by decide⟩
def half : RatVal := ⟨1, 2, by decide⟩
def negHalf : RatVal := ⟨-1, 2, by decide⟩

def dyadic (k : Nat) : RatVal :=
  ⟨1, 2 ^ k, Nat.pow_pos (by decide)⟩

def negDyadic (k : Nat) : RatVal :=
  ⟨-1, 2 ^ k, Nat.pow_pos (by decide)⟩

def le (a b : RatVal) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

def lt (a b : RatVal) : Prop :=
  a.num * (b.den : Int) < b.num * (a.den : Int)

def eqv (a b : RatVal) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

def nonneg (a : RatVal) : Prop :=
  0 ≤ a.num

def add (a b : RatVal) : RatVal :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den,
    Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : RatVal) : RatVal :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def pow (a : RatVal) : Nat → RatVal
  | 0 => one
  | n + 1 => mul a (pow a n)

def max (a b : RatVal) : RatVal :=
  if a.num * (b.den : Int) ≤ b.num * (a.den : Int) then b else a

theorem den_int_pos (a : RatVal) : (0 : Int) < (a.den : Int) :=
  Int.natCast_pos.mpr a.den_pos

theorem den_int_nonneg (a : RatVal) : (0 : Int) ≤ (a.den : Int) :=
  Int.le_of_lt (den_int_pos a)

theorem le_refl (a : RatVal) : le a a :=
  Int.le_refl _

theorem le_trans {a b c : RatVal} (hab : le a b) (hbc : le b c) : le a c := by
  unfold le at *
  have hc : (0 : Int) ≤ (c.den : Int) := den_int_nonneg c
  have ha : (0 : Int) ≤ (a.den : Int) := den_int_nonneg a
  have hb : (0 : Int) < (b.den : Int) := den_int_pos b
  have h1 : a.num * (b.den : Int) * (c.den : Int) ≤ b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hab hc
  have h2 : b.num * (c.den : Int) * (a.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hbc ha
  have hmid : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by
    ac_rfl
  have h12 : a.num * (b.den : Int) * (c.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.le_trans h1 (hmid ▸ h2)
  have hl : a.num * (b.den : Int) * (c.den : Int) = a.num * (c.den : Int) * (b.den : Int) := by
    ac_rfl
  have hr : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by
    ac_rfl
  rw [hl, hr] at h12
  exact Int.le_of_mul_le_mul_right h12 hb

theorem not_le_of_lt {a b : RatVal} (h : lt a b) : ¬ le b a := by
  unfold lt le at *
  omega

theorem not_lt_of_le {a b : RatVal} (h : le a b) : ¬ lt b a := by
  unfold lt le at *
  omega

theorem nonneg_iff_zero_le (a : RatVal) : nonneg a ↔ le zero a := by
  simp [nonneg, le, zero]

theorem nonneg_of_le {a b : RatVal} (ha : nonneg a) (hab : le a b) : nonneg b := by
  rw [nonneg_iff_zero_le] at *
  exact le_trans ha hab

theorem le_max_left (a b : RatVal) : le a (max a b) := by
  unfold max
  split
  · assumption
  · exact le_refl a

theorem le_max_right (a b : RatVal) : le b (max a b) := by
  unfold max
  split
  · exact le_refl b
  · next h =>
    unfold le
    omega

theorem nonneg_mul {a b : RatVal} (ha : nonneg a) (hb : nonneg b) : nonneg (mul a b) := by
  unfold nonneg mul at *
  exact Int.mul_nonneg ha hb

theorem nonneg_pow {a : RatVal} (ha : nonneg a) (d : Nat) : nonneg (pow a d) := by
  induction d with
  | zero =>
    simp [pow, one, nonneg]
  | succ d ih =>
    exact nonneg_mul ha ih

theorem mul_le_mul_left {c a b : RatVal} (hc : nonneg c) (hab : le a b) :
    le (mul c a) (mul c b) := by
  unfold le mul nonneg at *
  have hden : (0 : Int) ≤ (c.den : Int) := den_int_nonneg c
  have h1 : c.num * (a.num * (b.den : Int)) ≤ c.num * (b.num * (a.den : Int)) :=
    Int.mul_le_mul_of_nonneg_left hab hc
  have h2 : c.num * (a.num * (b.den : Int)) * (c.den : Int) ≤
            c.num * (b.num * (a.den : Int)) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right h1 hden
  simp only [Int.natCast_mul]
  have hl : c.num * a.num * ((c.den : Int) * (b.den : Int)) =
            c.num * (a.num * (b.den : Int)) * (c.den : Int) := by ac_rfl
  have hr : c.num * b.num * ((c.den : Int) * (a.den : Int)) =
            c.num * (b.num * (a.den : Int)) * (c.den : Int) := by ac_rfl
  rw [hl, hr]
  exact h2

theorem mul_le_mul_right {c a b : RatVal} (hc : nonneg c) (hab : le a b) :
    le (mul a c) (mul b c) := by
  unfold le mul nonneg at *
  have hden : (0 : Int) ≤ (c.den : Int) := den_int_nonneg c
  have h1 : a.num * (b.den : Int) * c.num ≤ b.num * (a.den : Int) * c.num :=
    Int.mul_le_mul_of_nonneg_right hab hc
  have h2 : a.num * (b.den : Int) * c.num * (c.den : Int) ≤
            b.num * (a.den : Int) * c.num * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right h1 hden
  simp only [Int.natCast_mul]
  have hl : a.num * c.num * ((b.den : Int) * (c.den : Int)) =
            a.num * (b.den : Int) * c.num * (c.den : Int) := by ac_rfl
  have hr : b.num * c.num * ((a.den : Int) * (c.den : Int)) =
            b.num * (a.den : Int) * c.num * (c.den : Int) := by ac_rfl
  rw [hl, hr]
  exact h2

theorem mul_one_le {a : RatVal} : le (mul one a) a := by
  simp [le, mul, one]

theorem mul_le_right_of_le_one {k r : RatVal} (hk : le k one) (hr : nonneg r) :
    le (mul k r) r := by
  exact le_trans (mul_le_mul_right hr hk) mul_one_le

theorem mul_assoc_le {a b c : RatVal} : le (mul a (mul b c)) (mul (mul a b) c) := by
  unfold le mul
  have h1 : ((a.den * b.den * c.den : Nat) : Int) = ((a.den * (b.den * c.den) : Nat) : Int) := by
    rw [Nat.mul_assoc]
  rw [Int.mul_assoc a.num b.num c.num, h1]
  exact Int.le_refl _

theorem pow_mono_base {a b : RatVal} (ha : nonneg a) (hab : le a b) (d : Nat) :
    le (pow a d) (pow b d) := by
  induction d with
  | zero => exact le_refl one
  | succ d ih =>
    unfold pow
    have hb : nonneg b := nonneg_of_le ha hab
    exact le_trans (mul_le_mul_left ha ih) (mul_le_mul_right (nonneg_pow hb d) hab)

theorem pow_antitone_exp {k : RatVal} (hk0 : nonneg k) (hk1 : le k one) {d₁ d₂ : Nat}
    (h : d₁ ≤ d₂) : le (pow k d₂) (pow k d₁) := by
  induction h with
  | refl => exact le_refl _
  | @step m _ ih =>
    change le (mul k (pow k m)) (pow k d₁)
    exact le_trans (mul_le_right_of_le_one hk1 (nonneg_pow hk0 m)) ih

end RatVal

/-! ## Section 1: Multi-Basin Finite-Join Certificate Algebra on X \ Z -/

def PositivelyInvariant {X : Type} (f : X → X) (B : X → Prop) : Prop :=
  ∀ x, B x → B (f x)

def BlockInvariant {X : Type} (f : X → X) (p : Nat) (B : X → Prop) : Prop :=
  ∀ x, B x → B (iter f p x)

def EntersBy {X : Type} (f : X → X) (B : X → Prop) (T : Nat) (x : X) : Prop :=
  ∃ t, t ≤ T ∧ B (iter f t x)

structure BasinPatch {X : Type} (f : X → X) where
  region : X → Prop
  target : X → Prop
  bound : Nat
  sound : ∀ x, region x → EntersBy f target bound x

theorem entersBy_mono {X : Type} {f : X → X} {B : X → Prop} {T₁ T₂ : Nat} {x : X}
    (hT : T₁ ≤ T₂) (h : EntersBy f B T₁ x) : EntersBy f B T₂ x := by
  obtain ⟨t, ht, hB⟩ := h
  exact ⟨t, Nat.le_trans ht hT, hB⟩

theorem entersBy_target_mono {X : Type} {f : X → X} {B₁ B₂ : X → Prop} {T : Nat} {x : X}
    (hsub : ∀ y, B₁ y → B₂ y) (h : EntersBy f B₁ T x) : EntersBy f B₂ T x := by
  obtain ⟨t, ht, hB⟩ := h
  exact ⟨t, ht, hsub _ hB⟩

def BasinPatch.join {X : Type} {f : X → X} (p₁ p₂ : BasinPatch f) : BasinPatch f where
  region := fun x => p₁.region x ∨ p₂.region x
  target := fun x => p₁.target x ∨ p₂.target x
  bound := Nat.max p₁.bound p₂.bound
  sound := by
    intro x hx
    cases hx with
    | inl h1 =>
      have h := p₁.sound x h1
      exact entersBy_mono (Nat.le_max_left _ _) (entersBy_target_mono (fun _ hy => Or.inl hy) h)
    | inr h2 =>
      have h := p₂.sound x h2
      exact entersBy_mono (Nat.le_max_right _ _) (entersBy_target_mono (fun _ hy => Or.inr hy) h)

theorem basin_join_sound {X : Type} {f : X → X} (p₁ p₂ : BasinPatch f) :
    let Z : X → Prop := fun x => ¬ (p₁.region x ∨ p₂.region x)
    ∀ x, ¬ Z x → EntersBy f (fun y => p₁.target y ∨ p₂.target y) (Nat.max p₁.bound p₂.bound) x := by
  intro Z x hnotZ
  have hreg : p₁.region x ∨ p₂.region x := Classical.byContradiction hnotZ
  exact (p₁.join p₂).sound x hreg

theorem basin_join_comm_bound {X : Type} {f : X → X} (p₁ p₂ : BasinPatch f) :
    (p₁.join p₂).bound = (p₂.join p₁).bound := by
  simp [BasinPatch.join, Nat.max_comm]

theorem basin_join_assoc_bound {X : Type} {f : X → X} (p₁ p₂ p₃ : BasinPatch f) :
    ((p₁.join p₂).join p₃).bound = (p₁.join (p₂.join p₃)).bound := by
  simp [BasinPatch.join, Nat.max_assoc]

theorem basin_join_idem_bound {X : Type} {f : X → X} (p : BasinPatch f) :
    (p.join p).bound = p.bound := by
  simp [BasinPatch.join]

theorem basin_join_comm_region {X : Type} {f : X → X} (p₁ p₂ : BasinPatch f) (x : X) :
    (p₁.join p₂).region x ↔ (p₂.join p₁).region x := by
  simp [BasinPatch.join, Or.comm]

def listUnionRegion {X : Type} {f : X → X} : List (BasinPatch f) → X → Prop
  | [], _ => False
  | p :: ps, x => p.region x ∨ listUnionRegion ps x

def listUnionTarget {X : Type} {f : X → X} : List (BasinPatch f) → X → Prop
  | [], _ => False
  | p :: ps, x => p.target x ∨ listUnionTarget ps x

def listJoinBound {X : Type} {f : X → X} : List (BasinPatch f) → Nat
  | [] => 0
  | p :: ps => Nat.max p.bound (listJoinBound ps)

def exceptionalLocus {X : Type} {f : X → X} (ps : List (BasinPatch f)) (x : X) : Prop :=
  ¬ listUnionRegion ps x

theorem finite_join_sound {X : Type} {f : X → X} (ps : List (BasinPatch f)) :
    ∀ x, listUnionRegion ps x → EntersBy f (listUnionTarget ps) (listJoinBound ps) x := by
  induction ps with
  | nil =>
    intro x hx
    exact False.elim hx
  | cons p ps ih =>
    intro x hx
    cases hx with
    | inl hp =>
      exact entersBy_mono (Nat.le_max_left _ _)
        (entersBy_target_mono (fun _ hy => Or.inl hy) (p.sound x hp))
    | inr hps =>
      exact entersBy_mono (Nat.le_max_right _ _)
        (entersBy_target_mono (fun _ hy => Or.inr hy) (ih x hps))

theorem finite_join_complement_sound {X : Type} {f : X → X} (ps : List (BasinPatch f)) :
    ∀ x, ¬ exceptionalLocus ps x → EntersBy f (listUnionTarget ps) (listJoinBound ps) x := by
  intro x hnotZ
  exact finite_join_sound ps x (Classical.byContradiction hnotZ)

theorem exceptional_locus_antitone {X : Type} {f : X → X}
    (p : BasinPatch f) (ps : List (BasinPatch f)) (x : X) :
    exceptionalLocus (p :: ps) x → exceptionalLocus ps x := by
  intro h hps
  exact h (Or.inr hps)

theorem invariant_persists {X : Type} {f : X → X} {B : X → Prop}
    (hinv : PositivelyInvariant f B) {x : X} (hx : B x) :
    ∀ k, B (iter f k x) := by
  intro k
  induction k with
  | zero => exact hx
  | succ k ih => exact hinv _ ih

theorem enters_and_persists {X : Type} {f : X → X} {B : X → Prop}
    (hinv : PositivelyInvariant f B) {T : Nat} {x : X}
    (hent : EntersBy f B T x) :
    ∀ t, T ≤ t → B (iter f t x) := by
  intro t ht
  obtain ⟨t₀, ht₀, hB⟩ := hent
  have hle : t₀ ≤ t := Nat.le_trans ht₀ ht
  have hsplit : t = (t - t₀) + t₀ := by omega
  rw [hsplit, iter_add]
  exact invariant_persists hinv hB (t - t₀)

theorem block_invariant_persists {X : Type} {f : X → X} {p : Nat} {B : X → Prop}
    (hinv : BlockInvariant f p B) {x : X} (hx : B x) :
    ∀ k, B (iter f (p * k) x) := by
  intro k
  induction k with
  | zero =>
    simpa [iter] using hx
  | succ k ih =>
    have hmul : p * (k + 1) = p + p * k := by
      rw [Nat.mul_succ, Nat.add_comm]
    rw [hmul, iter_add]
    exact hinv _ ih

/-! ## Section 2: Disjoint-Basin Obstruction & Separatrix Non-Emptiness -/

def Basin {X : Type} (f : X → X) (B : X → Prop) (x : X) : Prop :=
  ∃ t, B (iter f t x)

def BlockBasin {X : Type} (f : X → X) (p : Nat) (B : X → Prop) (x : X) : Prop :=
  ∃ k, B (iter f (p * k) x)

def Disjoint {X : Type} (A B : X → Prop) : Prop :=
  ∀ x, ¬ (A x ∧ B x)

theorem disjoint_invariant_balls_disjoint_basins {X : Type} {f : X → X} {B₁ B₂ : X → Prop}
    (hinv₁ : PositivelyInvariant f B₁) (hinv₂ : PositivelyInvariant f B₂)
    (hdisj : Disjoint B₁ B₂) :
    Disjoint (Basin f B₁) (Basin f B₂) := by
  intro x ⟨⟨t₁, h₁⟩, ⟨t₂, h₂⟩⟩
  let tmax := Nat.max t₁ t₂
  have hle1 : t₁ ≤ tmax := Nat.le_max_left t₁ t₂
  have hle2 : t₂ ≤ tmax := Nat.le_max_right t₁ t₂
  have hb1 : B₁ (iter f tmax x) := by
    have hsplit : tmax = (tmax - t₁) + t₁ := by omega
    rw [hsplit, iter_add]
    exact invariant_persists hinv₁ h₁ (tmax - t₁)
  have hb2 : B₂ (iter f tmax x) := by
    have hsplit : tmax = (tmax - t₂) + t₂ := by omega
    rw [hsplit, iter_add]
    exact invariant_persists hinv₂ h₂ (tmax - t₂)
  exact hdisj (iter f tmax x) ⟨hb1, hb2⟩

theorem disjoint_block_invariant_balls_disjoint_basins {X : Type} {f : X → X} {p : Nat}
    {B₁ B₂ : X → Prop}
    (hinv₁ : BlockInvariant f p B₁) (hinv₂ : BlockInvariant f p B₂)
    (hdisj : Disjoint B₁ B₂) :
    Disjoint (BlockBasin f p B₁) (BlockBasin f p B₂) := by
  intro x ⟨⟨k₁, h₁⟩, ⟨k₂, h₂⟩⟩
  let kmax := Nat.max k₁ k₂
  have hle1 : k₁ ≤ kmax := Nat.le_max_left k₁ k₂
  have hle2 : k₂ ≤ kmax := Nat.le_max_right k₁ k₂
  have hb1 : B₁ (iter f (p * kmax) x) := by
    have hsplit : p * kmax = p * (kmax - k₁) + p * k₁ := by
      have hk : kmax = (kmax - k₁) + k₁ := by omega
      calc p * kmax = p * ((kmax - k₁) + k₁) := by rw [← hk]
      _ = p * (kmax - k₁) + p * k₁ := Nat.mul_add p (kmax - k₁) k₁
    rw [hsplit, iter_add]
    exact block_invariant_persists hinv₁ h₁ (kmax - k₁)
  have hb2 : B₂ (iter f (p * kmax) x) := by
    have hsplit : p * kmax = p * (kmax - k₂) + p * k₂ := by
      have hk : kmax = (kmax - k₂) + k₂ := by omega
      calc p * kmax = p * ((kmax - k₂) + k₂) := by rw [← hk]
      _ = p * (kmax - k₂) + p * k₂ := Nat.mul_add p (kmax - k₂) k₂
    rw [hsplit, iter_add]
    exact block_invariant_persists hinv₂ h₂ (kmax - k₂)
  exact hdisj (iter f (p * kmax) x) ⟨hb1, hb2⟩

theorem discrete_intermediate_transition {X : Type} (P : X → Prop) (path : Nat → X) :
    ∀ m, P (path 0) → ¬ P (path m) → ∃ k, k < m ∧ P (path k) ∧ ¬ P (path (k + 1)) := by
  intro m
  induction m with
  | zero =>
    intro h0 hnot0
    exact False.elim (hnot0 h0)
  | succ m ih =>
    intro h0 hnotS
    by_cases hm : P (path m)
    · exact ⟨m, Nat.lt_succ_self m, hm, hnotS⟩
    · obtain ⟨k, hkm, hk, hnotk⟩ := ih h0 hm
      exact ⟨k, Nat.lt_trans hkm (Nat.lt_succ_self m), hk, hnotk⟩

theorem two_basin_separatrix_straddle {X : Type} (Basin₁ Basin₂ : X → Prop)
    (hdisj : Disjoint Basin₁ Basin₂) (path : Nat → X) (m : Nat)
    (hstart : Basin₁ (path 0)) (hend : Basin₂ (path m)) :
    ∃ k, k < m ∧ Basin₁ (path k) ∧ ¬ Basin₁ (path (k + 1)) := by
  have hnotend : ¬ Basin₁ (path m) := fun h1 => hdisj (path m) ⟨h1, hend⟩
  exact discrete_intermediate_transition Basin₁ path m hstart hnotend

theorem two_basin_resolved_straddle {X : Type} (Basin₁ Basin₂ : X → Prop)
    (hdisj : Disjoint Basin₁ Basin₂) (path : Nat → X) (m : Nat)
    (hstart : Basin₁ (path 0)) (hend : Basin₂ (path m))
    (hres : ∀ i, i ≤ m → Basin₁ (path i) ∨ Basin₂ (path i)) :
    ∃ k, k < m ∧ Basin₁ (path k) ∧ Basin₂ (path (k + 1)) := by
  obtain ⟨k, hkm, hk1, hnot1⟩ := two_basin_separatrix_straddle Basin₁ Basin₂ hdisj path m hstart hend
  have hk2 : Basin₂ (path (k + 1)) := by
    cases hres (k + 1) (Nat.succ_le_of_lt hkm) with
    | inl h => exact False.elim (hnot1 h)
    | inr h => exact h
  exact ⟨k, hkm, hk1, hk2⟩

theorem bisection_bracket_invariant {X : Type} (P : X → Prop) (l mid r : X)
    (hl : P l) (hr : ¬ P r) :
    (P mid → P mid ∧ ¬ P r) ∧ (¬ P mid → P l ∧ ¬ P mid) :=
  ⟨fun hm => ⟨hm, hr⟩, fun hnm => ⟨hl, hnm⟩⟩

/-! ## Section 3: Exact Rational Separatrix Entry-Time Divergence Theorem -/

/-- Canonical continuous piecewise-linear expanding-saddle two-attractor map on exact rationals:
    f(x) = 1 if x ≥ 1/2, f(x) = -1 if x ≤ -1/2, and f(x) = 2x if -1/2 < x < 1/2. -/
def saddleMap (x : RatVal) : RatVal :=
  if (x.den : Int) ≤ x.num * 2 then
    RatVal.one
  else if x.num * 2 ≤ -(x.den : Int) then
    RatVal.negOne
  else
    ⟨2 * x.num, x.den, x.den_pos⟩

def saddleB1 (x : RatVal) : Prop := RatVal.le x RatVal.negHalf
def saddleB2 (x : RatVal) : Prop := RatVal.le RatVal.half x

theorem saddleB1_iff (x : RatVal) : saddleB1 x ↔ x.num * 2 ≤ -(x.den : Int) := by
  simp [saddleB1, RatVal.le, RatVal.negHalf]

theorem saddleB2_iff (x : RatVal) : saddleB2 x ↔ (x.den : Int) ≤ x.num * 2 := by
  simp [saddleB2, RatVal.le, RatVal.half]

theorem saddleMap_fix_one : saddleMap RatVal.one = RatVal.one := rfl

theorem saddleMap_fix_negOne : saddleMap RatVal.negOne = RatVal.negOne := rfl

theorem saddleMap_fix_zero : saddleMap RatVal.zero = RatVal.zero := rfl

theorem saddle_balls_disjoint : Disjoint saddleB1 saddleB2 := by
  intro x ⟨h1, h2⟩
  rw [saddleB1_iff] at h1
  rw [saddleB2_iff] at h2
  have hpos : (0 : Int) < (x.den : Int) := RatVal.den_int_pos x
  omega

theorem saddle_B1_invariant : PositivelyInvariant saddleMap saddleB1 := by
  intro x hx
  rw [saddleB1_iff] at hx
  have hpos : (0 : Int) < (x.den : Int) := RatVal.den_int_pos x
  unfold saddleMap
  split
  · omega
  · rw [saddleB1_iff]
    simp [RatVal.negOne]

theorem saddle_B2_invariant : PositivelyInvariant saddleMap saddleB2 := by
  intro x hx
  rw [saddleB2_iff] at hx
  unfold saddleMap
  split
  · rw [saddleB2_iff]
    simp [RatVal.one]
  · next hnot2 => exact False.elim (hnot2 hx)

theorem saddle_iter_dyadic (k : Nat) :
    ∀ t, t ≤ k →
      iter saddleMap t (RatVal.dyadic (k + 1)) =
        ⟨(2 ^ t : Nat), 2 ^ (k + 1), Nat.pow_pos (by decide)⟩ := by
  intro t
  induction t with
  | zero =>
    intro _
    rfl
  | succ t ih =>
    intro hts
    have htlt : t < k := Nat.lt_of_succ_le hts
    rw [iter_succ, ih (Nat.le_of_lt htlt)]
    unfold saddleMap
    dsimp only
    have hpow_lt : 2 ^ (t + 1) < 2 ^ (k + 1) :=
      Nat.pow_lt_pow_right (by decide : 1 < 2) (Nat.succ_lt_succ htlt)
    have hmul : ((2 ^ t : Nat) : Int) * 2 = ((2 ^ (t + 1) : Nat) : Int) := by
      rw [Nat.pow_succ]
      exact (Int.natCast_mul _ _).symm
    have hp1 : (0 : Int) < ((2 ^ t : Nat) : Int) := Int.natCast_pos.mpr (Nat.pow_pos (by decide))
    have hp2 : (0 : Int) < ((2 ^ (k + 1) : Nat) : Int) := Int.natCast_pos.mpr (Nat.pow_pos (by decide))
    split
    · omega
    · split
      · omega
      · congr 1
        rw [Nat.pow_succ, Nat.mul_comm]
        exact (Int.natCast_mul 2 (2 ^ t)).symm

theorem saddle_dyadic_enters_B2 (k : Nat) :
    Basin saddleMap saddleB2 (RatVal.dyadic (k + 1)) := by
  refine ⟨k, ?_⟩
  rw [saddle_iter_dyadic k k (Nat.le_refl k), saddleB2_iff]
  dsimp only
  have hmul : ((2 ^ k : Nat) : Int) * 2 = ((2 ^ (k + 1) : Nat) : Int) := by
    rw [Nat.pow_succ]
    exact (Int.natCast_mul _ _).symm
  omega

theorem saddle_dyadic_misses_before (k t : Nat) (ht : t < k) :
    ¬ (saddleB1 (iter saddleMap t (RatVal.dyadic (k + 1))) ∨
       saddleB2 (iter saddleMap t (RatVal.dyadic (k + 1)))) := by
  rw [saddle_iter_dyadic k t (Nat.le_of_lt ht), saddleB1_iff, saddleB2_iff]
  dsimp only
  have hpow_lt : 2 ^ (t + 1) < 2 ^ (k + 1) :=
    Nat.pow_lt_pow_right (by decide : 1 < 2) (Nat.succ_lt_succ ht)
  have hmul : ((2 ^ t : Nat) : Int) * 2 = ((2 ^ (t + 1) : Nat) : Int) := by
    rw [Nat.pow_succ]
    exact (Int.natCast_mul _ _).symm
  have hp1 : (0 : Int) < ((2 ^ t : Nat) : Int) := Int.natCast_pos.mpr (Nat.pow_pos (by decide))
  have hp2 : (0 : Int) < ((2 ^ (k + 1) : Nat) : Int) := Int.natCast_pos.mpr (Nat.pow_pos (by decide))
  intro hor
  cases hor with
  | inl h1 => omega
  | inr h2 => omega

/-- Exact Rational Separatrix Entry-Time Divergence Theorem:
    For EVERY entry-time bound B and EVERY proximity exponent m, there exists an exact
    rational x in (0, 1/2^m] belonging to Basin_2 whose entry into B_1 ∪ B_2 exceeds B steps. -/
theorem separatrix_entry_time_diverges (B m : Nat) :
    ∃ x : RatVal,
      RatVal.lt RatVal.zero x ∧
      RatVal.le x (RatVal.dyadic m) ∧
      Basin saddleMap saddleB2 x ∧
      ¬ EntersBy saddleMap (fun y => saddleB1 y ∨ saddleB2 y) B x := by
  let k := Nat.max (B + 1) m
  refine ⟨RatVal.dyadic (k + 1), ?_, ?_, saddle_dyadic_enters_B2 k, ?_⟩
  · simp [RatVal.lt, RatVal.zero, RatVal.dyadic]
  · simp only [RatVal.le, RatVal.dyadic]
    have hmk : m ≤ k + 1 := Nat.le_trans (Nat.le_max_right (B + 1) m) (Nat.le_succ k)
    have hpow : 2 ^ m ≤ 2 ^ (k + 1) := Nat.pow_le_pow_right (by decide : 0 < 2) hmk
    omega
  · intro ⟨t, htB, hB⟩
    have htk : t < k := Nat.lt_of_le_of_lt htB
      (Nat.lt_of_lt_of_le (Nat.lt_succ_self B) (Nat.le_max_left (B + 1) m))
    exact saddle_dyadic_misses_before k t htk hB

/-- No finite uniform entry-time bound B exists on the punctured space X \ {0} without
    excluding a neighborhood (tube) around the separatrix Z = {0}. -/
theorem no_global_uniform_bound_without_tube :
    ¬ ∃ B : Nat, ∀ x : RatVal,
      ¬ RatVal.eqv x RatVal.zero →
      EntersBy saddleMap (fun y => saddleB1 y ∨ saddleB2 y) B x := by
  intro ⟨B, hB⟩
  obtain ⟨x, hxpos, _, _, hnot⟩ := separatrix_entry_time_diverges B 0
  have hneq : ¬ RatVal.eqv x RatVal.zero := by
    intro heq
    unfold RatVal.lt RatVal.eqv RatVal.zero at *
    omega
  exact hnot (hB x hneq)

theorem saddle_right_tube_enters :
    ∀ m x, RatVal.le (RatVal.dyadic m) x → EntersBy saddleMap saddleB2 m x := by
  intro m
  induction m with
  | zero =>
    intro x hx
    refine ⟨0, Nat.le_refl 0, ?_⟩
    rw [iter_zero, saddleB2_iff]
    simp only [RatVal.le, RatVal.dyadic] at hx
    have hp : (0 : Int) < (x.den : Int) := RatVal.den_int_pos x
    omega
  | succ m ih =>
    intro x hx
    by_cases h2 : saddleB2 x
    · exact ⟨0, Nat.zero_le _, h2⟩
    · rw [saddleB2_iff] at h2
      simp only [RatVal.le, RatVal.dyadic] at hx
      have hp : (0 : Int) < (x.den : Int) := RatVal.den_int_pos x
      have hp2 : (0 : Int) < ((2 ^ (m + 1) : Nat) : Int) :=
        Int.natCast_pos.mpr (Nat.pow_pos (by decide))
      have hstep : saddleMap x = ⟨2 * x.num, x.den, x.den_pos⟩ := by
        unfold saddleMap
        split
        · exact False.elim (h2 (by assumption))
        · split
          · next h1 =>
            have hxpos : 0 < x.num * ((2 ^ (m + 1) : Nat) : Int) := by omega
            have hxn : 0 < x.num := by
              by_cases hle : x.num ≤ 0
              · have : x.num * ((2 ^ (m + 1) : Nat) : Int) ≤ 0 :=
                  Int.mul_nonpos_of_nonpos_of_nonneg hle (Int.le_of_lt hp2)
                omega
              · omega
            omega
          · rfl
      have hnext : RatVal.le (RatVal.dyadic m) (saddleMap x) := by
        rw [hstep]
        simp only [RatVal.le, RatVal.dyadic]
        have hpow : ((2 ^ (m + 1) : Nat) : Int) = 2 * ((2 ^ m : Nat) : Int) := by
          rw [Nat.pow_succ, Nat.mul_comm]
          exact Int.natCast_mul 2 (2 ^ m)
        rw [hpow] at hx
        have hassoc : 2 * x.num * ((2 ^ m : Nat) : Int) = x.num * (2 * ((2 ^ m : Nat) : Int)) := by
          ac_rfl
        omega
      obtain ⟨t, htm, htB⟩ := ih (saddleMap x) hnext
      refine ⟨t + 1, Nat.succ_le_succ htm, ?_⟩
      rw [iter_succ_inner]
      exact htB

theorem saddle_left_tube_enters :
    ∀ m x, RatVal.le x (RatVal.negDyadic m) → EntersBy saddleMap saddleB1 m x := by
  intro m
  induction m with
  | zero =>
    intro x hx
    refine ⟨0, Nat.le_refl 0, ?_⟩
    rw [iter_zero, saddleB1_iff]
    simp only [RatVal.le, RatVal.negDyadic] at hx
    have hp : (0 : Int) < (x.den : Int) := RatVal.den_int_pos x
    omega
  | succ m ih =>
    intro x hx
    by_cases h1 : saddleB1 x
    · exact ⟨0, Nat.zero_le _, h1⟩
    · rw [saddleB1_iff] at h1
      simp only [RatVal.le, RatVal.negDyadic] at hx
      have hp : (0 : Int) < (x.den : Int) := RatVal.den_int_pos x
      have hp2 : (0 : Int) < ((2 ^ (m + 1) : Nat) : Int) :=
        Int.natCast_pos.mpr (Nat.pow_pos (by decide))
      have hstep : saddleMap x = ⟨2 * x.num, x.den, x.den_pos⟩ := by
        unfold saddleMap
        split
        · next h2 =>
          have hxneg : x.num * ((2 ^ (m + 1) : Nat) : Int) < 0 := by omega
          have hxn : x.num < 0 := by
            by_cases hge : 0 ≤ x.num
            · have : 0 ≤ x.num * ((2 ^ (m + 1) : Nat) : Int) :=
                Int.mul_nonneg hge (Int.le_of_lt hp2)
              omega
            · omega
          omega
        · rfl
      have hnext : RatVal.le (saddleMap x) (RatVal.negDyadic m) := by
        rw [hstep]
        simp only [RatVal.le, RatVal.negDyadic]
        have hpow : ((2 ^ (m + 1) : Nat) : Int) = 2 * ((2 ^ m : Nat) : Int) := by
          rw [Nat.pow_succ, Nat.mul_comm]
          exact Int.natCast_mul 2 (2 ^ m)
        rw [hpow] at hx
        have hassoc : 2 * x.num * ((2 ^ m : Nat) : Int) = x.num * (2 * ((2 ^ m : Nat) : Int)) := by
          ac_rfl
        omega
      obtain ⟨t, htm, htB⟩ := ih (saddleMap x) hnext
      refine ⟨t + 1, Nat.succ_le_succ htm, ?_⟩
      rw [iter_succ_inner]
      exact htB

def leftTubePatch (m : Nat) : BasinPatch saddleMap where
  region := fun x => RatVal.le x (RatVal.negDyadic m)
  target := saddleB1
  bound := m
  sound := saddle_left_tube_enters m

def rightTubePatch (m : Nat) : BasinPatch saddleMap where
  region := fun x => RatVal.le (RatVal.dyadic m) x
  target := saddleB2
  bound := m
  sound := saddle_right_tube_enters m

/-- Converse Tube-Exclusion Theorem:
    Excluding the open dyadic separatrix tube (-1/2^m, 1/2^m) around Z = {0} restores a
    certified finite-join bound B = m over the complement via BasinPatch.join. -/
theorem tube_exclusion_certifies_uniform_bound (m : Nat) (x : RatVal)
    (houtside : ¬ (RatVal.lt (RatVal.negDyadic m) x ∧ RatVal.lt x (RatVal.dyadic m))) :
    EntersBy saddleMap (fun y => saddleB1 y ∨ saddleB2 y) m x := by
  have hreg : (leftTubePatch m).region x ∨ (rightTubePatch m).region x := by
    by_cases hL : RatVal.le x (RatVal.negDyadic m)
    · exact Or.inl hL
    · right
      by_cases hR : RatVal.le (RatVal.dyadic m) x
      · exact hR
      · exfalso
        apply houtside
        unfold RatVal.le RatVal.lt at *
        exact ⟨by omega, by omega⟩
  have hjoin := ((leftTubePatch m).join (rightTubePatch m)).sound x hreg
  simpa [BasinPatch.join, leftTubePatch, rightTubePatch] using hjoin

/-! ## Section 4: All-Depth Multi-Basin Compactification Error Bound (1-Bit Codec) -/

structure PseudoMetric (X : Type) where
  dist : X → X → RatVal
  dist_nonneg : ∀ x y, RatVal.nonneg (dist x y)
  dist_symm : ∀ x y, dist x y = dist y x
  dist_triangle : ∀ x y z, RatVal.le (dist x z) (RatVal.add (dist x y) (dist y z))

def ClosedBall {X : Type} (M : PseudoMetric X) (center : X) (radius : RatVal) : X → Prop :=
  fun x => RatVal.le (M.dist x center) radius

structure ContractingBall {X : Type} (M : PseudoMetric X) (f : X → X) where
  attractor : X
  radius : RatVal
  lipK : RatVal
  radius_nonneg : RatVal.nonneg radius
  lipK_nonneg : RatVal.nonneg lipK
  lipK_le_one : RatVal.le lipK RatVal.one
  fixed : f attractor = attractor
  contracts : ∀ x, ClosedBall M attractor radius x →
    RatVal.le (M.dist (f x) (f attractor)) (RatVal.mul lipK (M.dist x attractor))

theorem contracting_ball_invariant {X : Type} {M : PseudoMetric X} {f : X → X}
    (B : ContractingBall M f) :
    PositivelyInvariant f (ClosedBall M B.attractor B.radius) := by
  intro x hx
  unfold ClosedBall at *
  have h1 : RatVal.le (M.dist (f x) B.attractor) (RatVal.mul B.lipK (M.dist x B.attractor)) := by
    have hc := B.contracts x hx
    rw [B.fixed] at hc
    exact hc
  have h2 : RatVal.le (RatVal.mul B.lipK (M.dist x B.attractor)) (RatVal.mul B.lipK B.radius) :=
    RatVal.mul_le_mul_left B.lipK_nonneg hx
  have h3 : RatVal.le (RatVal.mul B.lipK B.radius) B.radius :=
    RatVal.mul_le_right_of_le_one B.lipK_le_one B.radius_nonneg
  exact RatVal.le_trans h1 (RatVal.le_trans h2 h3)

theorem contracting_ball_iter_bound {X : Type} {M : PseudoMetric X} {f : X → X}
    (B : ContractingBall M f) {x : X} (hx : ClosedBall M B.attractor B.radius x) :
    ∀ d, RatVal.le (M.dist (iter f d x) B.attractor) (RatVal.mul (RatVal.pow B.lipK d) B.radius) := by
  intro d
  induction d with
  | zero =>
    unfold iter RatVal.pow
    have h1 : RatVal.le B.radius (RatVal.mul RatVal.one B.radius) := by
      simp [RatVal.le, RatVal.mul, RatVal.one]
    exact RatVal.le_trans hx h1
  | succ d ih =>
    rw [iter_succ]
    have hmem : ClosedBall M B.attractor B.radius (iter f d x) :=
      invariant_persists (contracting_ball_invariant B) hx d
    have hc := B.contracts (iter f d x) hmem
    rw [B.fixed] at hc
    have hstep := RatVal.mul_le_mul_left B.lipK_nonneg ih
    exact RatVal.le_trans hc (RatVal.le_trans hstep RatVal.mul_assoc_le)

theorem all_depth_patch_error_bound {X : Type} {M : PseudoMetric X} {f : X → X}
    (B : ContractingBall M f) (U : X → Prop) (T : Nat)
    (hcert : ∀ x, U x → EntersBy f (ClosedBall M B.attractor B.radius) T x)
    {x : X} (hx : U x) (d t : Nat) (ht : T + d ≤ t) :
    RatVal.le (M.dist (iter f t x) B.attractor) (RatVal.mul (RatVal.pow B.lipK d) B.radius) := by
  obtain ⟨t₀, ht₀, hB⟩ := hcert x hx
  have hdle : d ≤ t - t₀ := by omega
  have hsplit : t = (t - t₀) + t₀ := by omega
  rw [hsplit, iter_add]
  have hfull := contracting_ball_iter_bound B hB (t - t₀)
  have hpow := RatVal.pow_antitone_exp B.lipK_nonneg B.lipK_le_one hdle
  exact RatVal.le_trans hfull (RatVal.mul_le_mul_right B.radius_nonneg hpow)

/-- All-Depth Multi-Basin 1-Bit Compactification Error Theorem:
    Outside the exceptional separatrix locus Z = ¬ (U₁ ∨ U₂), a single basin-label bit b : Bool
    decodes to attractor p₁ or p₂ and certifies uniform error ≤ max(K₁, K₂)^d * max(r₁, r₂)
    for every depth t ≥ max(T₁, T₂) + d. -/
theorem one_bit_multi_basin_compactification {X : Type} {M : PseudoMetric X} {f : X → X}
    (B₁ B₂ : ContractingBall M f)
    (U₁ U₂ : X → Prop) (T₁ T₂ : Nat)
    (hcert₁ : ∀ x, U₁ x → EntersBy f (ClosedBall M B₁.attractor B₁.radius) T₁ x)
    (hcert₂ : ∀ x, U₂ x → EntersBy f (ClosedBall M B₂.attractor B₂.radius) T₂ x) :
    let decode : Bool → X := fun b => if b then B₂.attractor else B₁.attractor
    let Tmax := Nat.max T₁ T₂
    let Kmax := RatVal.max B₁.lipK B₂.lipK
    let rmax := RatVal.max B₁.radius B₂.radius
    ∀ x, (U₁ x ∨ U₂ x) →
      ∃ b : Bool, ∀ d t, Tmax + d ≤ t →
        RatVal.le (M.dist (iter f t x) (decode b)) (RatVal.mul (RatVal.pow Kmax d) rmax) := by
  intro decode Tmax Kmax rmax x hx
  cases hx with
  | inl hx1 =>
    refine ⟨false, ?_⟩
    intro d t ht
    have ht1 : T₁ + d ≤ t := Nat.le_trans (Nat.add_le_add_right (Nat.le_max_left T₁ T₂) d) ht
    have hb := all_depth_patch_error_bound B₁ U₁ T₁ hcert₁ hx1 d t ht1
    have hK : RatVal.le (RatVal.pow B₁.lipK d) (RatVal.pow Kmax d) :=
      RatVal.pow_mono_base B₁.lipK_nonneg (RatVal.le_max_left _ _) d
    have hr : RatVal.le B₁.radius rmax := RatVal.le_max_left _ _
    have hK0 : RatVal.nonneg Kmax := RatVal.nonneg_of_le B₁.lipK_nonneg (RatVal.le_max_left _ _)
    have hstep1 := RatVal.mul_le_mul_right B₁.radius_nonneg hK
    have hstep2 := RatVal.mul_le_mul_left (RatVal.nonneg_pow hK0 d) hr
    exact RatVal.le_trans hb (RatVal.le_trans hstep1 hstep2)
  | inr hx2 =>
    refine ⟨true, ?_⟩
    intro d t ht
    have ht2 : T₂ + d ≤ t := Nat.le_trans (Nat.add_le_add_right (Nat.le_max_right T₁ T₂) d) ht
    have hb := all_depth_patch_error_bound B₂ U₂ T₂ hcert₂ hx2 d t ht2
    have hK : RatVal.le (RatVal.pow B₂.lipK d) (RatVal.pow Kmax d) :=
      RatVal.pow_mono_base B₂.lipK_nonneg (RatVal.le_max_right _ _) d
    have hr : RatVal.le B₂.radius rmax := RatVal.le_max_right _ _
    have hK0 : RatVal.nonneg Kmax := RatVal.nonneg_of_le B₂.lipK_nonneg (RatVal.le_max_right _ _)
    have hstep1 := RatVal.mul_le_mul_right B₂.radius_nonneg hK
    have hstep2 := RatVal.mul_le_mul_left (RatVal.nonneg_pow hK0 d) hr
    exact RatVal.le_trans hb (RatVal.le_trans hstep1 hstep2)

/-- Zero-Bit Merging Obstruction:
    If two attractors satisfy d(p₁, p₂) > γ, no single shared code representative q can keep
    the sum of errors d(p₁, q) + d(p₂, q) at or below γ. -/
theorem zero_bit_merging_obstruction {X : Type} (M : PseudoMetric X)
    (p₁ p₂ q : X) (γ : RatVal) (hgap : RatVal.lt γ (M.dist p₁ p₂)) :
    ¬ RatVal.le (RatVal.add (M.dist p₁ q) (M.dist p₂ q)) γ := by
  intro hle
  have htri : RatVal.le (M.dist p₁ p₂) (RatVal.add (M.dist p₁ q) (M.dist p₂ q)) := by
    have h := M.dist_triangle p₁ q p₂
    rw [M.dist_symm q p₂] at h
    exact h
  have hbad : RatVal.le (M.dist p₁ p₂) γ := RatVal.le_trans htri hle
  exact RatVal.not_le_of_lt hgap hbad

/-! ## Axiom Audit Prints -/

#print axioms basin_join_sound
#print axioms basin_join_comm_bound
#print axioms basin_join_assoc_bound
#print axioms basin_join_idem_bound
#print axioms basin_join_comm_region
#print axioms finite_join_sound
#print axioms finite_join_complement_sound
#print axioms exceptional_locus_antitone
#print axioms enters_and_persists
#print axioms block_invariant_persists
#print axioms disjoint_invariant_balls_disjoint_basins
#print axioms disjoint_block_invariant_balls_disjoint_basins
#print axioms discrete_intermediate_transition
#print axioms two_basin_separatrix_straddle
#print axioms two_basin_resolved_straddle
#print axioms bisection_bracket_invariant
#print axioms saddle_balls_disjoint
#print axioms saddle_B1_invariant
#print axioms saddle_B2_invariant
#print axioms separatrix_entry_time_diverges
#print axioms no_global_uniform_bound_without_tube
#print axioms tube_exclusion_certifies_uniform_bound
#print axioms contracting_ball_invariant
#print axioms contracting_ball_iter_bound
#print axioms all_depth_patch_error_bound
#print axioms one_bit_multi_basin_compactification
#print axioms zero_bit_merging_obstruction

end NOR10B
