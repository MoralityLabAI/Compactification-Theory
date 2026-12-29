/-
  GLN-PFAFFIAN-SPECTRUM-01
  Formalization in pure Lean 4.35.0 (Init-only, zero custom axioms, zero sorry).

  Part A: Pfaffian Chain Format Calculus for Neural Activations & Unrolled Loops
          (extrapolated from constantterm/gln: ZilberPink.Khovanskii.{Statement, Rolle.Rolle, Rolle.Iteration})
  Part B: Discrete Rolle Sign-Alternation Root Counting, Contraction-to-Invertible-Jacobian,
          and Basin-Code Bit-Budget Sandwich (bridging NOR-07/08 with Khovanskii bounds)
  Part C: Strassen Asymptotic Preorder, Natural & Exact-Rational Spectral Separation Witnesses,
          Non-Compensatory Multidimensional Pareto (CTA-01 / CB23), Amortized Scaling,
          and Subadditive Resource-Cone / Discrete LogMassLE Closure
          (extrapolated from constantterm/gln: ForMathlib.AsymptoticSpectrum.Tensor.{Classes, Mass})
-/

set_option autoImplicit false

namespace GlnPfaffianSpectrum01

/-! ## Part A: Khovanskii Tower & Pfaffian Chain Format Calculus -/

namespace KhovanskiiFormat

/-- Exponential tower matching `KhovanskiiBound.tw` in `constantterm/gln`. -/
def tw : Nat → Nat → Nat
  | 0, x => x
  | k + 1, x => 2 ^ tw k x

theorem tw_zero (x : Nat) : tw 0 x = x := rfl

theorem tw_succ (k x : Nat) : tw (k + 1) x = 2 ^ tw k x := rfl

theorem tw_add (a b x : Nat) : tw a (tw b x) = tw (a + b) x := by
  induction a with
  | zero => simp [tw]
  | succ a ih =>
    rw [tw_succ, ih, Nat.succ_add, tw_succ]

theorem pow_le_pow_right_two {x y : Nat} (h : x ≤ y) : 2 ^ x ≤ 2 ^ y :=
  Nat.pow_le_pow_right (by omega) h

theorem tw_mono_right {k x y : Nat} (h : x ≤ y) : tw k x ≤ tw k y := by
  induction k with
  | zero => exact h
  | succ k ih => exact pow_le_pow_right_two ih

theorem le_two_pow (x : Nat) : x ≤ 2 ^ x := by
  induction x with
  | zero => decide
  | succ n ih =>
    have hpos : 1 ≤ 2 ^ n := Nat.one_le_two_pow
    rw [Nat.pow_succ]
    omega

theorem tw_mono_left {a b x : Nat} (h : a ≤ b) : tw a x ≤ tw b x := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step m _ ih =>
    exact Nat.le_trans ih (le_two_pow (tw m x))

theorem tw_mono {a b x y : Nat} (hab : a ≤ b) (hxy : x ≤ y) : tw a x ≤ tw b y :=
  Nat.le_trans (tw_mono_left hab) (tw_mono_right hxy)

/-- Named monotonicity theorem for the Khovanskii exponential tower (`kh_tower_monotone`). -/
theorem kh_tower_monotone {a b x y : Nat} (hab : a ≤ b) (hxy : x ≤ y) : tw a x ≤ tw b y :=
  tw_mono hab hxy

/-- Auxiliary step: `(n + 1) ^ 4 ≤ 2 * n ^ 4` for `n ≥ 16`, used to prove `x ^ 4 ≤ 2 ^ x`. -/
private theorem succ_pow_four_le_two_mul {n : Nat} (hn : 16 ≤ n) :
    (n + 1) ^ 4 ≤ 2 * n ^ 4 := by
  have hpow2 : ∀ k : Nat, k ^ 2 = k * k := fun k => by rw [Nat.pow_two]
  have hpow3 : ∀ k : Nat, k ^ 3 = k * k * k := fun k => by rw [Nat.pow_succ, Nat.pow_two]
  have hpow4 : ∀ k : Nat, k ^ 4 = k * k * k * k := fun k => by rw [Nat.pow_succ, hpow3]
  have ha : (n + 1) ^ 2 = n * n + 2 * n + 1 := by
    rw [hpow2]; simp [Nat.add_mul, Nat.mul_add]; omega
  have h1 : (n + 1) ^ 4 = n ^ 4 + 4 * n ^ 3 + 6 * n ^ 2 + 4 * n + 1 := by
    have hb : (n + 1) ^ 4 = (n + 1) ^ 2 * (n + 1) ^ 2 := by
      rw [show (4 : Nat) = 2 + 2 from rfl, Nat.pow_add]
    rw [hb, ha, hpow4, hpow3, hpow2]
    have e1 : (n * n + 2 * n + 1) * (n * n + 2 * n + 1) =
        (n * n) * (n * n) + 4 * (n * n * n) + 6 * (n * n) + 4 * n + 1 := by
      simp only [Nat.add_mul, Nat.mul_add, Nat.mul_one, Nat.one_mul]
      have t1 : n * n * (n * n) = n * n * n * n := by simp [Nat.mul_assoc]
      have t2 : n * n * (2 * n) = 2 * (n * n * n) := by simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      have t3 : 2 * n * (n * n) = 2 * (n * n * n) := by simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      have t4 : 2 * n * (2 * n) = 4 * (n * n) := by simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      rw [t2, t3, t4]
      omega
    have t0 : (n * n) * (n * n) = n * n * n * n := by simp [Nat.mul_assoc]
    rw [e1, t0]
  rw [h1]
  have c2 : 4 * n + 1 ≤ 5 * n := by omega
  have c3 : 5 * n ≤ n ^ 2 := by
    rw [hpow2]; exact Nat.mul_le_mul_right n (by omega)
  have c4 : 6 * n ^ 2 + n ^ 2 ≤ 7 * n ^ 2 := by omega
  have c5 : 7 * n ^ 2 ≤ n ^ 3 := by
    rw [show n ^ 3 = n * n ^ 2 from by rw [Nat.pow_succ, Nat.mul_comm]]
    exact Nat.mul_le_mul_right (n ^ 2) (by omega)
  have c6 : 4 * n ^ 3 + n ^ 3 ≤ 5 * n ^ 3 := by omega
  have c7 : 5 * n ^ 3 ≤ n ^ 4 := by
    rw [show n ^ 4 = n * n ^ 3 from by rw [Nat.pow_succ, Nat.mul_comm]]
    exact Nat.mul_le_mul_right (n ^ 3) (by omega)
  omega

/-- Matches `KhovanskiiBound.PfaffianCalculusFacts` (`16 ≤ x → x ^ 4 ≤ 2 ^ x`). -/
theorem pow_four_le_two_pow {x : Nat} (hx : 16 ≤ x) : x ^ 4 ≤ 2 ^ x := by
  induction x with
  | zero => omega
  | succ n ih =>
    by_cases h16 : n < 16
    · have : n = 15 := by omega
      subst this
      decide
    · have hn : 16 ≤ n := by omega
      have hstep := succ_pow_four_le_two_mul hn
      have ihn := ih hn
      rw [show 2 ^ (n + 1) = 2 * 2 ^ n from by rw [Nat.pow_succ, Nat.mul_comm]]
      exact Nat.le_trans hstep (Nat.mul_le_mul_left 2 ihn)

/-- Matches `Iteration.lean` line 38 (`16 ≤ x → 8 * x ≤ 2 ^ x`). -/
theorem eight_mul_le_two_pow {x : Nat} (hx : 16 ≤ x) : 8 * x ≤ 2 ^ x := by
  have h4 := pow_four_le_two_pow hx
  have h8 : 8 ≤ x ^ 3 := by
    have : 16 ^ 3 ≤ x ^ 3 := Nat.pow_le_pow_left hx 3
    have : 8 ≤ 16 ^ 3 := by decide
    omega
  have hmul : 8 * x ≤ x ^ 4 := by
    rw [show x ^ 4 = x ^ 3 * x from rfl]
    exact Nat.mul_le_mul_right x h8
  exact Nat.le_trans hmul h4

/-- Exact `gln` iterated Rolle–Bézout bound from `ZilberPink/Khovanskii/Rolle/Iteration.lean`. -/
def glnIterBound (S q D : Nat) : Nat :=
  (6 * S) ^ q * (2 * (S + 1) * ((8 * S) ^ q * (D + 1))) ^ ((S + 1) * S)

/-- Pure-Lean verification of the tower collapse theorem in `gln`'s `Iteration.lean`. -/
theorem glnIterBound_le_tw3 {S q D : Nat} (h16 : 16 ≤ S) (hq : q ≤ S) (hD : D ≤ S) :
    glnIterBound S q D ≤ tw 3 S := by
  unfold glnIterBound
  have h8S : 8 * S ≤ 2 ^ S := eight_mul_le_two_pow h16
  have h6S : 6 * S ≤ 2 ^ S := Nat.le_trans (by omega) h8S
  have h2S1 : 2 * (S + 1) ≤ 2 ^ S := Nat.le_trans (by omega) h8S
  have hD1 : D + 1 ≤ 2 ^ S := Nat.le_trans (by omega) h8S
  have a1 : (6 * S) ^ q ≤ (2 ^ S) ^ S :=
    Nat.le_trans (Nat.pow_le_pow_left h6S q)
      (Nat.pow_le_pow_right Nat.one_le_two_pow hq)
  have a2 : (8 * S) ^ q ≤ (2 ^ S) ^ S :=
    Nat.le_trans (Nat.pow_le_pow_left h8S q)
      (Nat.pow_le_pow_right Nat.one_le_two_pow hq)
  have a3 : 2 * (S + 1) * ((8 * S) ^ q * (D + 1)) ≤ 2 ^ S * ((2 ^ S) ^ S * 2 ^ S) :=
    Nat.mul_le_mul h2S1 (Nat.mul_le_mul a2 hD1)
  have step1 : (6 * S) ^ q * (2 * (S + 1) * ((8 * S) ^ q * (D + 1))) ^ ((S + 1) * S) ≤
      (2 ^ S) ^ S * (2 ^ S * ((2 ^ S) ^ S * 2 ^ S)) ^ ((S + 1) * S) :=
    Nat.mul_le_mul a1 (Nat.pow_le_pow_left a3 _)
  have rw_rhs : (2 ^ S) ^ S * (2 ^ S * ((2 ^ S) ^ S * 2 ^ S)) ^ ((S + 1) * S) =
      2 ^ (S * S + (S + (S * S + S)) * ((S + 1) * S)) := by
    rw [← Nat.pow_mul, ← Nat.pow_add, ← Nat.pow_add, ← Nat.pow_mul, ← Nat.pow_add]
  rw [rw_rhs] at step1
  have htw3 : tw 3 S = 2 ^ (2 ^ (2 ^ S)) := rfl
  rw [htw3]
  refine Nat.le_trans step1 (pow_le_pow_right_two ?_)
  have h2S_ge16 : 16 ≤ 2 ^ S := Nat.le_trans (by omega) (le_two_pow S)
  have h8_2S : 8 * 2 ^ S ≤ 2 ^ (2 ^ S) := eight_mul_le_two_pow h2S_ge16
  have hS4 : S ^ 4 ≤ 2 ^ S := pow_four_le_two_pow h16
  refine Nat.le_trans ?_ (Nat.le_trans (Nat.mul_le_mul_left 8 hS4) h8_2S)
  have hS2 : S * S ≤ S ^ 4 := by
    have h1S : 1 ≤ S := by omega
    have h1SS : 1 ≤ S * S := Nat.mul_le_mul h1S h1S
    have h4 : S ^ 4 = (S * S) * (S * S) := by
      rw [show (4 : Nat) = 2 + 2 from rfl, Nat.pow_add, Nat.pow_two]
    rw [h4]
    exact Nat.le_trans (Nat.le_of_eq (Nat.mul_one (S * S)).symm) (Nat.mul_le_mul_left (S * S) h1SS)
  have hA : S + (S * S + S) ≤ 2 * (S * S) := by
    have : 2 * S ≤ S * S := Nat.mul_le_mul_right S (by omega)
    omega
  have hB : (S + 1) * S ≤ 2 * (S * S) := by
    have : S + 1 ≤ 2 * S := by omega
    calc (S + 1) * S ≤ (2 * S) * S := Nat.mul_le_mul_right S this
      _ = 2 * (S * S) := Nat.mul_assoc 2 S S
  have hAB : (S + (S * S + S)) * ((S + 1) * S) ≤ 4 * S ^ 4 := by
    have h4 : S ^ 4 = (S * S) * (S * S) := by
      rw [show (4 : Nat) = 2 + 2 from rfl, Nat.pow_add, Nat.pow_two]
    calc (S + (S * S + S)) * ((S + 1) * S)
        ≤ (2 * (S * S)) * (2 * (S * S)) := Nat.mul_le_mul hA hB
      _ = 4 * ((S * S) * (S * S)) := by
          simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      _ = 4 * S ^ 4 := by rw [← h4]
  omega

/-- Symbolic specification of a Pfaffian system `(nVars, chainLen, chainDeg, eqDeg)`. -/
structure PfaffianSpec where
  nVars : Nat
  chainLen : Nat
  chainDeg : Nat
  eqDeg : Nat
  deriving Repr, DecidableEq

/-- Minimal uniform format `S` satisfying `gln`'s `HasFormatAtMost S L` and `H_i ∈ W(L)^S`. -/
def minGlnFormat (s : PfaffianSpec) : Nat :=
  max 16 (max (s.nVars + s.chainLen) (max s.chainDeg s.eqDeg))

/-- Uniform format predicate matching `KhovanskiiBound.HasFormatAtMost` + equation degree bound. -/
def HasFormatAtMost (S : Nat) (s : PfaffianSpec) : Prop :=
  16 ≤ S ∧ s.nVars + s.chainLen ≤ S ∧ s.chainDeg ≤ S ∧ s.eqDeg ≤ S

theorem hasFormatAtMost_minGlnFormat (s : PfaffianSpec) :
    HasFormatAtMost (minGlnFormat s) s := by
  unfold HasFormatAtMost minGlnFormat
  omega

theorem hasFormatAtMost_mono {S S' : Nat} {s : PfaffianSpec}
    (h : HasFormatAtMost S s) (hSS' : S ≤ S') : HasFormatAtMost S' s := by
  rcases h with ⟨h1, h2, h3, h4⟩
  exact ⟨Nat.le_trans h1 hSS', Nat.le_trans h2 hSS', Nat.le_trans h3 hSS', Nat.le_trans h4 hSS'⟩

theorem minGlnFormat_le_iff {S : Nat} {s : PfaffianSpec} :
    minGlnFormat s ≤ S ↔ HasFormatAtMost S s := by
  unfold minGlnFormat HasFormatAtMost
  omega

/-- Classical Khovanskii (1991) / Gabrielov–Vorobjov (2004, Thm. 3.1) refined bound on
    isolated nondegenerate real zeros of `nVars` Pfaffian equations of degree `≤ eqDeg`
    in a Pfaffian chain of length `chainLen` and chain degree `chainDeg`.
    Note: for `eqDeg ≥ 1`, `nVars * (eqDeg - 1) + 1 = nVars * eqDeg - nVars + 1`. -/
def khovanskiiBound (s : PfaffianSpec) : Nat :=
  2 ^ (s.chainLen * (s.chainLen - 1) / 2)
    * s.eqDeg ^ s.nVars
    * (min s.nVars s.chainLen * s.chainDeg + s.nVars * (s.eqDeg - 1) + 1) ^ s.chainLen

theorem khovanskiiBound_bezout (n α β : Nat) :
    khovanskiiBound ⟨n, 0, α, β⟩ = β ^ n := by
  simp [khovanskiiBound]

theorem khovanskiiBound_1d_exp :
    khovanskiiBound ⟨1, 1, 1, 1⟩ = 2 := by
  decide

theorem khovanskiiBound_1d_tanh :
    khovanskiiBound ⟨1, 1, 2, 1⟩ = 3 := by
  decide

theorem khovanskiiBound_mono_deg {n r α₁ α₂ β₁ β₂ : Nat}
    (hα : α₁ ≤ α₂) (hβ : β₁ ≤ β₂) :
    khovanskiiBound ⟨n, r, α₁, β₁⟩ ≤ khovanskiiBound ⟨n, r, α₂, β₂⟩ := by
  unfold khovanskiiBound
  dsimp only
  apply Nat.mul_le_mul
  · apply Nat.mul_le_mul_left
    exact Nat.pow_le_pow_left hβ n
  · apply Nat.pow_le_pow_left
    have h1 : min n r * α₁ ≤ min n r * α₂ := Nat.mul_le_mul_left _ hα
    have h2 : n * (β₁ - 1) ≤ n * (β₂ - 1) := Nat.mul_le_mul_left _ (Nat.sub_le_sub_right hβ 1)
    omega

/-- Preactivation degree profile `(exprDeg, derivDeg)` inside an existing Pfaffian chain. -/
structure PreActSpec where
  exprDeg : Nat
  derivDeg : Nat
  deriving Repr, DecidableEq

/-- Affine preactivation `u(x) = w · x + b`: expression degree 1, constant partial derivatives (degree 0). -/
def affinePreAct : PreActSpec := ⟨1, 0⟩

/-- `exp(u)`: `(e^u)' = e^u · u'`, chain length +1, derivative degree `1 + u.derivDeg`. -/
def addExp (s : PfaffianSpec) (u : PreActSpec) : PfaffianSpec :=
  { s with
    chainLen := s.chainLen + 1
    chainDeg := max s.chainDeg (1 + u.derivDeg) }

/-- `sigmoid(u)`: `σ(u)' = σ(u)(1 - σ(u)) · u'`, chain length +1, derivative degree `2 + u.derivDeg`. -/
def addSigmoid (s : PfaffianSpec) (u : PreActSpec) : PfaffianSpec :=
  { s with
    chainLen := s.chainLen + 1
    chainDeg := max s.chainDeg (2 + u.derivDeg) }

/-- `tanh(u)`: `tanh(u)' = (1 - tanh(u)^2) · u'`, chain length +1, derivative degree `2 + u.derivDeg`. -/
def addTanh (s : PfaffianSpec) (u : PreActSpec) : PfaffianSpec :=
  { s with
    chainLen := s.chainLen + 1
    chainDeg := max s.chainDeg (2 + u.derivDeg) }

/-- `softplus(u) = ln(1 + e^u)`: requires a 2-function chain `(σ(u), softplus(u))` since
    `softplus(u)' = σ(u) · u'` and `σ(u)' = σ(u)(1 - σ(u)) · u'`. Chain length +2, degree `2 + u.derivDeg`. -/
def addSoftplus (s : PfaffianSpec) (u : PreActSpec) : PfaffianSpec :=
  { s with
    chainLen := s.chainLen + 2
    chainDeg := max s.chainDeg (2 + u.derivDeg) }

/-- `GELU_sigmoid(u) = u · σ(κ u)` (and `SiLU(u) = u · σ(u)`): chain length +1 (`σ(κ u)`),
    derivative degree `2 + u.derivDeg`, output polynomial degree `u.exprDeg + 1`. -/
def addGeluSigmoid (s : PfaffianSpec) (u : PreActSpec) : PfaffianSpec :=
  { s with
    chainLen := s.chainLen + 1
    chainDeg := max s.chainDeg (2 + u.derivDeg)
    eqDeg := max s.eqDeg (u.exprDeg + 1) }

theorem addExp_affine (n : Nat) :
    addExp ⟨n, 0, 0, 1⟩ affinePreAct = ⟨n, 1, 1, 1⟩ := rfl

theorem addSigmoid_affine (n : Nat) :
    addSigmoid ⟨n, 0, 0, 1⟩ affinePreAct = ⟨n, 1, 2, 1⟩ := rfl

theorem addTanh_affine (n : Nat) :
    addTanh ⟨n, 0, 0, 1⟩ affinePreAct = ⟨n, 1, 2, 1⟩ := rfl

theorem addSoftplus_affine (n : Nat) :
    addSoftplus ⟨n, 0, 0, 1⟩ affinePreAct = ⟨n, 2, 2, 1⟩ := rfl

theorem addGeluSigmoid_affine (n : Nat) :
    addGeluSigmoid ⟨n, 0, 0, 1⟩ affinePreAct = ⟨n, 1, 2, 2⟩ := rfl

/-- State tracked while unrolling a recurrent network. -/
structure LoopChainState where
  chainLen : Nat
  chainDeg : Nat
  stateDeg : Nat
  stateDerivDeg : Nat
  deriving Repr, DecidableEq

/-- One `tanh`/`sigmoid` RNN step of width `d`: adds `d` chain functions,
    each of derivative degree `2 + stateDerivDeg`; outputs are chain variables (`stateDeg = 1`). -/
def rnnStep (d : Nat) (st : LoopChainState) : LoopChainState :=
  let newDeg := 2 + st.stateDerivDeg
  { chainLen := st.chainLen + d
    chainDeg := max st.chainDeg newDeg
    stateDeg := 1
    stateDerivDeg := newDeg }

/-- `T`-step unrolled `d`-dimensional `tanh`/`sigmoid` RNN. -/
def unrollRnn (d : Nat) : Nat → LoopChainState
  | 0 => ⟨0, 0, 1, 0⟩
  | T + 1 => rnnStep d (unrollRnn d T)

def rnnFixedPointSpec (d T : Nat) : PfaffianSpec :=
  let st := unrollRnn d T
  ⟨d, st.chainLen, st.chainDeg, st.stateDeg⟩

theorem unrolled_rnn_format (d T : Nat) :
    (unrollRnn d T).chainLen = T * d ∧
    (unrollRnn d T).chainDeg = 2 * T ∧
    (unrollRnn d T).stateDeg = 1 ∧
    (unrollRnn d T).stateDerivDeg = 2 * T := by
  induction T with
  | zero => simp [unrollRnn]
  | succ T ih =>
    rcases ih with ⟨hLen, hDeg, hSD, hSDD⟩
    simp only [unrollRnn, rnnStep, hLen, hDeg, hSDD]
    refine ⟨?_, ?_, trivial, ?_⟩
    · rw [Nat.succ_mul]
    · omega
    · omega

/-- Exact `T`-step unrolled `d`-dimensional autonomous GRU (`model25.py` / `NOR-04..10`):
    - `r_i = σ(a_{r,i} + (W_r h)_i)` : +d chain funcs, deriv deg `2 + δ`
    - `z_i = σ(a_{z,i} + (W_z h)_i)` : +d chain funcs, deriv deg `2 + δ`
    - `h̃_i = tanh(a_{n,i} + r_i · (W_n h + b_n)_i)` : +d chain funcs, deriv deg `4 + δ + stateDeg`
    - `h'_i = (1 - z_i) h̃_i + z_i h_i` : `stateDeg' = stateDeg + 1`, `δ' = 5 + δ + stateDeg`. -/
def gruStep (d : Nat) (st : LoopChainState) : LoopChainState :=
  let candidateDerivDeg := 4 + st.stateDerivDeg + st.stateDeg
  let nextStateDerivDeg := 5 + st.stateDerivDeg + st.stateDeg
  { chainLen := st.chainLen + 3 * d
    chainDeg := max st.chainDeg candidateDerivDeg
    stateDeg := st.stateDeg + 1
    stateDerivDeg := nextStateDerivDeg }

/-- `T`-step unrolled `d`-dimensional autonomous GRU. -/
def unrollGru (d : Nat) : Nat → LoopChainState
  | 0 => ⟨0, 0, 1, 0⟩
  | T + 1 => gruStep d (unrollGru d T)

/-- Pfaffian fixed-point specification for `F^T(h) - h = 0` of a `d`-dim GRU. -/
def gruUnrolledSpec (d T : Nat) : PfaffianSpec :=
  let st := unrollGru d T
  ⟨d, st.chainLen, st.chainDeg, st.stateDeg⟩

/-- Exact 1-step GRU fixed-point specification after update-gate elimination:
    since `z_i = σ(...) ∈ (0, 1)` implies `1 - z_i > 0`, `F(h) = h ↔ h̃(h) = h`
    with identical nondegeneracy (`I - DF = diag(1 - z)(I - Dh̃)`).
    Drops `d` update gates from the chain (`r = 2d`) and lowers equation degree to `β = 1`. -/
def gruOneStepReducedSpec (d : Nat) : PfaffianSpec :=
  ⟨d, 2 * d, 5, 1⟩

theorem gru_one_step_full_format (d : Nat) :
    gruUnrolledSpec d 1 = ⟨d, 3 * d, 5, 2⟩ := by
  simp [gruUnrolledSpec, unrollGru, gruStep]

theorem unrolled_gru_format (d T : Nat) :
    (unrollGru d T).chainLen = 3 * d * T ∧
    (unrollGru d T).stateDeg = T + 1 ∧
    2 * (unrollGru d T).stateDerivDeg = T * (T + 11) ∧
    (1 ≤ T → 2 * (unrollGru d T).chainDeg + 2 = T * (T + 11)) := by
  induction T with
  | zero =>
    simp [unrollGru]
  | succ T ih =>
    rcases ih with ⟨hLen, hSD, hSDD, hCD⟩
    simp only [unrollGru, gruStep, hLen, hSD]
    have hLen' : 3 * d * T + 3 * d = 3 * d * (T + 1) := by
      rw [Nat.mul_succ]
    have hSDD' : 2 * (5 + (unrollGru d T).stateDerivDeg + (T + 1)) = (T + 1) * (T + 1 + 11) := by
      have hsq : (T + 1) * (T + 1 + 11) = T * (T + 11) + 2 * T + 12 := by
        simp [Nat.add_mul, Nat.mul_add]
        omega
      omega
    refine ⟨hLen', trivial, hSDD', ?_⟩
    intro _
    by_cases hT0 : T = 0
    · subst hT0
      simp [unrollGru]
    · have hT1 : 1 ≤ T := by omega
      have hCDT := hCD hT1
      have hcand : 2 * (4 + (unrollGru d T).stateDerivDeg + (T + 1)) + 2 =
          (T + 1) * (T + 1 + 11) := by
        have hsq : (T + 1) * (T + 1 + 11) = T * (T + 11) + 2 * T + 12 := by
          simp [Nat.add_mul, Nat.mul_add]
          omega
        omega
      have hle : (unrollGru d T).chainDeg ≤ 4 + (unrollGru d T).stateDerivDeg + (T + 1) := by
        have hsq : T * (T + 11) ≤ (T + 1) * (T + 1 + 11) :=
          Nat.mul_le_mul (by omega) (by omega)
        omega
      rw [Nat.max_eq_right hle]
      exact hcand

/-- Structural reduction theorem: eliminating the strictly positive `(1 - z_i)` gate factor
    never increases (and for `d ≥ 1` strictly tightens) the 1-step GRU Khovanskii bound. -/
theorem gru_z_gate_elimination_tightens (d : Nat) :
    khovanskiiBound (gruOneStepReducedSpec d) ≤ khovanskiiBound (gruUnrolledSpec d 1) := by
  rw [gru_one_step_full_format]
  unfold gruOneStepReducedSpec khovanskiiBound
  have h1 : 2 * d * (2 * d - 1) / 2 ≤ 3 * d * (3 * d - 1) / 2 :=
    Nat.div_le_div_right (Nat.mul_le_mul (by omega) (by omega))
  have hpow2 : 2 ^ (2 * d * (2 * d - 1) / 2) ≤ 2 ^ (3 * d * (3 * d - 1) / 2) :=
    pow_le_pow_right_two h1
  have hbeta : 1 ^ d ≤ 2 ^ d := Nat.pow_le_pow_left (by omega) d
  have hbase : min d (2 * d) * 5 + d * (1 - 1) + 1 ≤ min d (3 * d) * 5 + d * (2 - 1) + 1 := by
    have hm1 : min d (2 * d) = d := Nat.min_eq_left (by omega)
    have hm2 : min d (3 * d) = d := Nat.min_eq_left (by omega)
    rw [hm1, hm2]
    omega
  have hbase_pos : 1 ≤ min d (3 * d) * 5 + d * (2 - 1) + 1 := by omega
  have hterm3 : (min d (2 * d) * 5 + d * (1 - 1) + 1) ^ (2 * d) ≤
      (min d (3 * d) * 5 + d * (2 - 1) + 1) ^ (3 * d) :=
    Nat.le_trans
      (Nat.pow_le_pow_left hbase (2 * d))
      (Nat.pow_le_pow_right hbase_pos (by omega))
  exact Nat.mul_le_mul (Nat.mul_le_mul hpow2 hbeta) hterm3

/-- Uniform `gln` format sufficiency bound for `T`-step unrolled `d`-dim GRU. -/
theorem unrolled_gru_hasFormatAtMost (d T : Nat) :
    HasFormatAtMost (max 16 (max (d + 3 * d * T) (T * (T + 11) / 2 + 1))) (gruUnrolledSpec d T) := by
  have hf := unrolled_gru_format d T
  rcases hf with ⟨hLen, hSD, _, hCD⟩
  unfold HasFormatAtMost gruUnrolledSpec
  dsimp only
  refine ⟨by omega, ?_, ?_, ?_⟩
  · rw [hLen]; omega
  · by_cases hT0 : T = 0
    · subst hT0; simp [unrollGru]
    · have h1 : 1 ≤ T := by omega
      have hcd := hCD h1
      omega
  · rw [hSD]
    have hT : T ≤ T * (T + 11) / 2 := by
      have : 2 * T ≤ T * (T + 11) := by
        calc 2 * T = T * 2 := Nat.mul_comm 2 T
          _ ≤ T * (T + 11) := Nat.mul_le_mul_left T (by omega)
      omega
    omega

/-- Named 1-step GRU Pfaffian format theorem (`gru_pfaffian_format`):
    a `d`-dimensional autonomous GRU layer has full format `(d, 3d, 5, 2)` and
    update-gate-reduced 1-step fixed-point format `(d, 2d, 5, 1)` with strictly ≤ Khovanskii bound. -/
theorem gru_pfaffian_format (d : Nat) :
    gruUnrolledSpec d 1 = ⟨d, 3 * d, 5, 2⟩ ∧
    gruOneStepReducedSpec d = ⟨d, 2 * d, 5, 1⟩ ∧
    khovanskiiBound (gruOneStepReducedSpec d) ≤ khovanskiiBound (gruUnrolledSpec d 1) :=
  ⟨gru_one_step_full_format d, rfl, gru_z_gate_elimination_tightens d⟩

/-- Named `T`-step unrolled loop format theorem (`unrolled_loop_format`):
    jointly certifies exact Pfaffian formats for both `T`-step `tanh`/`sigmoid` RNNs and `T`-step GRUs. -/
theorem unrolled_loop_format (d T : Nat) :
    rnnFixedPointSpec d T = ⟨d, T * d, 2 * T, 1⟩ ∧
    (gruUnrolledSpec d T).chainLen = 3 * d * T ∧
    (gruUnrolledSpec d T).eqDeg = T + 1 ∧
    HasFormatAtMost (max 16 (max (d + 3 * d * T) (T * (T + 11) / 2 + 1))) (gruUnrolledSpec d T) := by
  have hr := unrolled_rnn_format d T
  have hg := unrolled_gru_format d T
  refine ⟨?_, hg.1, hg.2.1, unrolled_gru_hasFormatAtMost d T⟩
  unfold rnnFixedPointSpec
  dsimp only
  rw [hr.1, hr.2.1, hr.2.2.1]

end KhovanskiiFormat

/-! ## Part B: Discrete Rolle Root Counting, Contraction-to-Jacobian, and Basin-Code Sandwich -/

namespace RolleAndBasinCapacity

/-- Strictly increasing predicate on a list of natural numbers (ordered sample indices). -/
def StrictlySorted : List Nat → Prop
  | [] => True
  | [_] => True
  | a :: b :: rest => a < b ∧ StrictlySorted (b :: rest)

theorem strictlySorted_tail {a : Nat} {xs : List Nat}
    (h : StrictlySorted (a :: xs)) : StrictlySorted xs := by
  cases xs with
  | nil => trivial
  | cons b rest => exact h.2

theorem strictlySorted_lt_of_mem {a : Nat} {xs : List Nat}
    (h : StrictlySorted (a :: xs)) : ∀ x ∈ xs, a < x := by
  induction xs generalizing a with
  | nil => intro x hx; cases hx
  | cons b rest ih =>
    intro x hx
    cases hx with
    | head => exact h.1
    | tail _ hmem =>
      exact Nat.lt_trans h.1 (ih h.2 x hmem)

/-- Adjacent pair predicate in a list. -/
def Adjacent : List Nat → Nat → Nat → Prop
  | [], _, _ => False
  | [_], _, _ => False
  | a :: b :: rest, x, y => (x = a ∧ y = b) ∨ Adjacent (b :: rest) x y

/-- Discrete Rolle interleaving property: between every two consecutive roots `a < b`,
    there is at least one critical point `c ∈ crits` with `a < c < b`. -/
def RolleInterleaved (roots crits : List Nat) : Prop :=
  ∀ a b, Adjacent roots a b → ∃ c ∈ crits, a < c ∧ c < b

private theorem filter_gt_length_lt {cs : List Nat} {b c : Nat}
    (hc : c ∈ cs) (hcb : c ≤ b) :
    (cs.filter (fun x => decide (b < x))).length < cs.length := by
  induction cs with
  | nil => cases hc
  | cons hd tl ih =>
    simp only [List.filter_cons, List.length_cons]
    cases hc with
    | head =>
      have hfalse : decide (b < c) = false := decide_eq_false (Nat.not_lt.mpr hcb)
      rw [hfalse]
      exact Nat.lt_succ_of_le (List.length_filter_le _ _)
    | tail _ hmem =>
      have hlt := ih hmem
      split
      · simp only [List.length_cons]; omega
      · exact Nat.lt_succ_of_lt hlt

private theorem adjacent_first_ge {b : Nat} {tail : List Nat}
    (hsort : StrictlySorted (b :: tail)) {u v : Nat} (hadj : Adjacent (b :: tail) u v) :
    b ≤ u := by
  induction tail generalizing b with
  | nil => cases hadj
  | cons d rest ih =>
    cases hadj with
    | inl hEq => rw [hEq.1]; exact Nat.le_refl _
    | inr hAdj =>
      have hbd : b < d := hsort.1
      have hdu : d ≤ u := ih hsort.2 hAdj
      omega

/-- Discrete Rolle Root-Counting Theorem:
    any strictly sorted list of roots whose consecutive gaps each contain a critical point
    from `crits` has cardinality at most `crits.length + 1`. -/
theorem discrete_rolle_root_bound (roots crits : List Nat)
    (hsort : StrictlySorted roots) (hrolle : RolleInterleaved roots crits) :
    roots.length ≤ crits.length + 1 := by
  induction roots generalizing crits with
  | nil => simp
  | cons a rest ih =>
    cases rest with
    | nil => simp
    | cons b tail =>
      obtain ⟨c, hc_mem, _, hcb⟩ := hrolle a b (Or.inl ⟨rfl, rfl⟩)
      let crits' := crits.filter (fun x => decide (b < x))
      have hlt : crits'.length < crits.length :=
        filter_gt_length_lt hc_mem (Nat.le_of_lt hcb)
      have hrolle' : RolleInterleaved (b :: tail) crits' := by
        intro x y hadj
        obtain ⟨c', hc'_mem, hxc', hc'y⟩ := hrolle x y (Or.inr hadj)
        have hbx : b ≤ x := adjacent_first_ge hsort.2 hadj
        have hbc' : b < c' := Nat.lt_of_le_of_lt hbx hxc'
        refine ⟨c', ?_, hxc', hc'y⟩
        exact List.mem_filter.mpr ⟨hc'_mem, by simp [hbc']⟩
      have ih_res := ih crits' hsort.2 hrolle'
      simp only [List.length_cons] at ih_res ⊢
      omega

/-- Iterated discrete Rolle bound: if `k` successive derivative-interleaving layers end with
    at most `c` zeros at the `k`-th derivative, the base function has at most `c + k` zeros. -/
theorem iterated_rolle_bound (k : Nat) (layers : Fin (k + 1) → List Nat)
    (hsort : ∀ i : Fin k, StrictlySorted (layers i.castSucc))
    (hrolle : ∀ i : Fin k, RolleInterleaved (layers i.castSucc) (layers i.succ)) :
    (layers ⟨0, Nat.zero_lt_succ k⟩).length ≤ (layers ⟨k, Nat.lt_succ_self k⟩).length + k := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hstep := discrete_rolle_root_bound
      (layers ⟨0, Nat.zero_lt_succ (k + 1)⟩)
      (layers ⟨1, by omega⟩)
      (hsort ⟨0, Nat.zero_lt_succ k⟩)
      (hrolle ⟨0, Nat.zero_lt_succ k⟩)
    let shifted : Fin (k + 1) → List Nat := fun i => layers i.succ
    have hih := ih shifted
      (fun i => hsort i.succ)
      (fun i => hrolle i.succ)
    change (layers ⟨1, by omega⟩).length ≤ (layers ⟨k + 1, Nat.lt_succ_self (k + 1)⟩).length + k at hih
    omega

/-- Sign-change count along a list of nonzero signs (`true` = positive, `false` = negative). -/
def signChanges : List Bool → Nat
  | [] => 0
  | [_] => 0
  | a :: b :: rest => (if a != b then 1 else 0) + signChanges (b :: rest)

theorem signChanges_le_pred_length (xs : List Bool) :
    signChanges xs ≤ xs.length - 1 := by
  induction xs with
  | nil => simp [signChanges]
  | cons a rest ih =>
    cases rest with
    | nil => simp [signChanges]
    | cons b tail =>
      simp only [signChanges, List.length_cons] at ih ⊢
      cases a <;> cases b <;> simp <;> omega

/-- Sign-alternating partition theorem: if every consecutive sign-flip root in a strictly sorted
    list `roots` separates a derivative zero from `crits` (with `crits.length ≤ k`),
    then `roots.length ≤ k + 1`. -/
theorem sign_alternating_root_bound {k : Nat} (roots crits : List Nat)
    (hsort : StrictlySorted roots)
    (hrolle : RolleInterleaved roots crits)
    (hcrit : crits.length ≤ k) :
    roots.length ≤ k + 1 :=
  Nat.le_trans (discrete_rolle_root_bound roots crits hsort hrolle) (Nat.add_le_add_right hcrit 1)

/-- Abstract contraction-to-invertible-Jacobian lemma bridging `NOR-04/05/07/08` (`K < 1`)
    directly to `constantterm/gln`'s `HasInvertibleJacobian (id - F)` hypothesis. -/
theorem contraction_implies_id_sub_injective {V : Type} (norm : V → Nat) (zeroV : V)
    (J : V → V)
    (hcontract : ∀ ξ, ξ ≠ zeroV → norm (J ξ) < norm ξ) :
    ∀ ξ, J ξ = ξ → ξ = zeroV := by
  intro ξ hfix
  by_cases h0 : ξ = zeroV
  · exact h0
  · have hlt := hcontract ξ h0
    rw [hfix] at hlt
    exact absurd hlt (Nat.lt_irrefl _)

/-- Finite pigeonhole principle (`Fin m ↪ Fin n → m ≤ n`), pure Lean 4 proof. -/
private theorem fin_injective_le {m n : Nat} (f : Fin m → Fin n)
    (hf : ∀ i j, f i = f j → i = j) : m ≤ n := by
  induction n generalizing m with
  | zero =>
    cases m with
    | zero => exact Nat.le_refl 0
    | succ m' => exact Fin.elim0 (f ⟨0, Nat.zero_lt_succ m'⟩)
  | succ n ih =>
    cases m with
    | zero => exact Nat.zero_le _
    | succ m' =>
      let last : Fin (m' + 1) := ⟨m', Nat.lt_succ_self m'⟩
      let y := f last
      let g : Fin m' → Fin n := fun i =>
        let v := f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
        if hlt : v.val < y.val then
          ⟨v.val, Nat.lt_of_lt_of_le hlt (Nat.le_of_lt_succ y.isLt)⟩
        else
          ⟨v.val - 1, by
            have hne : v ≠ y := fun heq => by
              have hidx := hf ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ last heq
              have hval : i.val = m' := congrArg Fin.val hidx
              omega
            have hgt : y.val < v.val := by
              have : v.val ≠ y.val := fun hv => hne (Fin.ext hv)
              omega
            omega⟩
      have hg : ∀ i j : Fin m', g i = g j → i = j := by
        intro i j hij
        have hval := congrArg Fin.val hij
        dsimp only [g] at hval
        have hnei : (f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val ≠ y.val := fun hv => by
          have hidx := hf ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ last (Fin.ext hv)
          have : i.val = m' := congrArg Fin.val hidx
          omega
        have hnej : (f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩).val ≠ y.val := fun hv => by
          have hidx := hf ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ last (Fin.ext hv)
          have : j.val = m' := congrArg Fin.val hidx
          omega
        split at hval <;> split at hval <;> dsimp only at hval
        · have heq : f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ :=
            Fin.ext hval
          have hidx := hf _ _ heq
          exact Fin.ext (Fin.mk.inj hidx)
        · omega
        · omega
        · have heq : f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ :=
            Fin.ext (by omega)
          have hidx := hf _ _ heq
          exact Fin.ext (Fin.mk.inj hidx)
      exact Nat.succ_le_succ (ih g hg)

/-- `NOR-08` / `CTA-01` §2 terminal-code lower bound: an injective `b`-bit code for `m`
    separated attractors forces `m ≤ 2 ^ b`. -/
theorem basin_code_lower_bound {m b : Nat} (enc : Fin m → Fin (2 ^ b))
    (hinj : ∀ i j, enc i = enc j → i = j) : m ≤ 2 ^ b :=
  fin_injective_le enc hinj

/-- Exact ceiling base-2 logarithm: smallest `b` with `n ≤ 2 ^ b`. -/
def ceilLog2 (n : Nat) : Nat :=
  if n ≤ 1 then 0 else Nat.log2 (n - 1) + 1

private theorem lt_two_pow_log2_succ (x : Nat) : x < 2 ^ (Nat.log2 x + 1) := by
  by_cases hx : x = 0
  · subst hx; decide
  · exact (Nat.log2_lt hx).mp (Nat.lt_succ_self (Nat.log2 x))

theorem le_two_pow_ceilLog2 (n : Nat) : n ≤ 2 ^ ceilLog2 n := by
  unfold ceilLog2
  split
  · omega
  · have h := lt_two_pow_log2_succ (n - 1)
    omega

/-- Basin-Code Bit-Budget Sandwich Theorem:
    combining `NOR-08`'s separation lower bound with `gln`'s Khovanskii finite upper bound `m ≤ K`.
    (1) Every faithful `b`-bit terminal code requires `m ≤ 2 ^ b`.
    (2) There exists a faithful fixed-width code of width `ceilLog2 K` bits covering all `m` attractors. -/
theorem basin_bit_budget_sandwich {m K b : Nat}
    (hKh : m ≤ K)
    (enc : Fin m → Fin (2 ^ b))
    (hinj : ∀ i j, enc i = enc j → i = j) :
    m ≤ 2 ^ b ∧
    ∃ encUpper : Fin m → Fin (2 ^ ceilLog2 K),
      ∀ i j, encUpper i = encUpper j → i = j := by
  refine ⟨basin_code_lower_bound enc hinj, ?_⟩
  have hle : m ≤ 2 ^ ceilLog2 K := Nat.le_trans hKh (le_two_pow_ceilLog2 K)
  refine ⟨fun i => ⟨i.val, Nat.lt_of_lt_of_le i.isLt hle⟩, ?_⟩
  intro i j hij
  exact Fin.ext (Fin.mk.inj hij)

/-- Concrete `NOR-07/08` specialization: 2 separated attractors cannot be encoded in 0 bits,
    and 1 bit suffices. -/
theorem nor08_two_attractors_bit_obstruction :
    (¬ ∃ enc : Fin 2 → Fin (2 ^ 0), ∀ i j, enc i = enc j → i = j) ∧
    (∃ enc : Fin 2 → Fin (2 ^ 1), ∀ i j, enc i = enc j → i = j) := by
  constructor
  · rintro ⟨enc, hinj⟩
    have h := basin_code_lower_bound enc hinj
    omega
  · exact ⟨fun i => ⟨i.val, by omega⟩, fun i j hij => Fin.ext (congrArg Fin.val hij)⟩

end RolleAndBasinCapacity

/-! ## Part C: Strassen Asymptotic Preorder, Spectral Separation & Subadditive Cost-Cone Calculus -/

namespace StrassenSpectrum

/-- Preordered commutative monoid modeling compactified system families under
    batched/parallel composition `+` and resource/simulation dominance `≤`. -/
class PreorderedAddCommMonoid (M : Type) where
  zero : M
  add : M → M → M
  le : M → M → Prop
  add_assoc : ∀ a b c : M, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : M, add a b = add b a
  zero_add : ∀ a : M, add zero a = a
  le_refl : ∀ a : M, le a a
  le_trans : ∀ {a b c : M}, le a b → le b c → le a c
  add_le_add : ∀ {a b c d : M}, le a b → le c d → le (add a c) (add b d)

export PreorderedAddCommMonoid (zero add le add_assoc add_comm zero_add le_refl le_trans add_le_add)

theorem add_zero {M : Type} [PreorderedAddCommMonoid M] (a : M) : add a zero = a := by
  rw [add_comm, zero_add]

/-- Repeated composition `n • a` (batched/product scaling). -/
def nsmul {M : Type} [PreorderedAddCommMonoid M] : Nat → M → M
  | 0, _ => zero
  | n + 1, a => add (nsmul n a) a

theorem nsmul_zero {M : Type} [PreorderedAddCommMonoid M] (n : Nat) :
    nsmul n (zero : M) = zero := by
  induction n with
  | zero => rfl
  | succ n ih => simp [nsmul, ih, add_zero]

theorem nsmul_add {M : Type} [PreorderedAddCommMonoid M] (n : Nat) (a b : M) :
    nsmul n (add a b) = add (nsmul n a) (nsmul n b) := by
  induction n with
  | zero => simp [nsmul, zero_add]
  | succ n ih =>
    simp only [nsmul, ih]
    rw [add_assoc, add_assoc]
    congr 1
    rw [← add_assoc, add_comm (nsmul n b) a, add_assoc]

theorem add_nsmul {M : Type} [PreorderedAddCommMonoid M] (m n : Nat) (a : M) :
    nsmul (m + n) a = add (nsmul m a) (nsmul n a) := by
  induction n with
  | zero => simp [nsmul, add_zero]
  | succ n ih =>
    rw [Nat.add_succ, nsmul, ih, nsmul, add_assoc]

theorem mul_nsmul {M : Type} [PreorderedAddCommMonoid M] (m n : Nat) (a : M) :
    nsmul (m * n) a = nsmul m (nsmul n a) := by
  induction m with
  | zero => simp [nsmul]
  | succ m ih =>
    rw [Nat.succ_mul, add_nsmul, ih, nsmul]

theorem nsmul_mono {M : Type} [PreorderedAddCommMonoid M] (n : Nat) {a b : M}
    (h : le a b) : le (nsmul n a) (nsmul n b) := by
  induction n with
  | zero => exact le_refl zero
  | succ n ih => exact add_le_add ih h

/-- Bounded-overhead asymptotic preorder `a ≤_∞ b`:
    `∃ c, ∀ n, n • a ≤ n • b + c`. -/
def AsympLe {M : Type} [PreorderedAddCommMonoid M] (a b : M) : Prop :=
  ∃ c : M, ∀ n : Nat, le (nsmul n a) (add (nsmul n b) c)

/-- Strassen `o(n)` asymptotic preorder relative to a unit `u`:
    `∀ k > 0, ∃ n > 0, (k * n) • a ≤ (k * n) • b + n • u`. -/
def StrassenLe {M : Type} [PreorderedAddCommMonoid M] (u a b : M) : Prop :=
  ∀ k : Nat, 0 < k → ∃ n : Nat, 0 < n ∧ le (nsmul (k * n) a) (add (nsmul (k * n) b) (nsmul n u))

theorem asympLe_of_le {M : Type} [PreorderedAddCommMonoid M] {a b : M} (h : le a b) :
    AsympLe a b := by
  refine ⟨zero, fun n => ?_⟩
  rw [add_zero]
  exact nsmul_mono n h

theorem asympLe_refl {M : Type} [PreorderedAddCommMonoid M] (a : M) : AsympLe a a :=
  asympLe_of_le (le_refl a)

theorem asympLe_trans {M : Type} [PreorderedAddCommMonoid M] {a b c : M}
    (hab : AsympLe a b) (hbc : AsympLe b c) : AsympLe a c := by
  rcases hab with ⟨o₁, h₁⟩
  rcases hbc with ⟨o₂, h₂⟩
  refine ⟨add o₂ o₁, fun n => ?_⟩
  have s1 := h₁ n
  have s2 := add_le_add (h₂ n) (le_refl o₁)
  rw [add_assoc] at s2
  exact le_trans s1 s2

theorem asympLe_add {M : Type} [PreorderedAddCommMonoid M] {a b c d : M}
    (hab : AsympLe a b) (hcd : AsympLe c d) : AsympLe (add a c) (add b d) := by
  rcases hab with ⟨o₁, h₁⟩
  rcases hcd with ⟨o₂, h₂⟩
  refine ⟨add o₁ o₂, fun n => ?_⟩
  rw [nsmul_add, nsmul_add]
  have s := add_le_add (h₁ n) (h₂ n)
  have hrw : add (add (nsmul n b) o₁) (add (nsmul n d) o₂) =
      add (add (nsmul n b) (nsmul n d)) (add o₁ o₂) := by
    rw [add_assoc, ← add_assoc o₁ (nsmul n d) o₂, add_comm o₁ (nsmul n d),
        add_assoc (nsmul n d) o₁ o₂, ← add_assoc]
  rw [hrw] at s
  exact s

theorem strassenLe_refl {M : Type} [PreorderedAddCommMonoid M] (u a : M)
    (hzero : le zero u) : StrassenLe u a a := by
  intro k _
  refine ⟨1, by omega, ?_⟩
  have h1 : le (add (nsmul (k * 1) a) zero) (add (nsmul (k * 1) a) (nsmul 1 u)) :=
    add_le_add (le_refl _) (by simpa [nsmul, zero_add] using hzero)
  rw [add_zero] at h1
  exact h1

theorem strassenLe_trans {M : Type} [PreorderedAddCommMonoid M] {u a b c : M}
    (hab : StrassenLe u a b) (hbc : StrassenLe u b c) : StrassenLe u a c := by
  intro k hk
  obtain ⟨n₁, hn₁, h₁⟩ := hab (2 * k) (by omega)
  obtain ⟨n₂, hn₂, h₂⟩ := hbc (2 * k) (by omega)
  have hpos : 0 < 2 * (n₁ * n₂) := Nat.mul_pos (by omega) (Nat.mul_pos hn₁ hn₂)
  refine ⟨2 * (n₁ * n₂), hpos, ?_⟩
  have s1 : le (nsmul n₂ (nsmul (2 * k * n₁) a))
      (nsmul n₂ (add (nsmul (2 * k * n₁) b) (nsmul n₁ u))) := nsmul_mono n₂ h₁
  rw [nsmul_add, ← mul_nsmul, ← mul_nsmul, ← mul_nsmul] at s1
  have s2 : le (nsmul n₁ (nsmul (2 * k * n₂) b))
      (nsmul n₁ (add (nsmul (2 * k * n₂) c) (nsmul n₂ u))) := nsmul_mono n₁ h₂
  rw [nsmul_add, ← mul_nsmul, ← mul_nsmul, ← mul_nsmul] at s2
  have eqK1 : n₂ * (2 * k * n₁) = k * (2 * (n₁ * n₂)) := by
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have eqK2 : n₁ * (2 * k * n₂) = k * (2 * (n₁ * n₂)) := by
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have eqU : n₂ * n₁ = n₁ * n₂ := Nat.mul_comm n₂ n₁
  rw [eqK1, eqU] at s1
  rw [eqK2] at s2
  have s3 := add_le_add s2 (le_refl (nsmul (n₁ * n₂) u))
  rw [add_assoc, ← add_nsmul] at s3
  have eq2U : n₁ * n₂ + n₁ * n₂ = 2 * (n₁ * n₂) := by omega
  rw [eq2U] at s3
  exact le_trans s1 s3

private theorem add_add_add_comm {M : Type} [PreorderedAddCommMonoid M] (x y z w : M) :
    add (add x y) (add z w) = add (add x z) (add y w) := by
  rw [add_assoc, ← add_assoc y z w, add_comm y z, add_assoc z y w, ← add_assoc]

theorem strassenLe_add {M : Type} [PreorderedAddCommMonoid M] {u a b c d : M}
    (hab : StrassenLe u a b) (hcd : StrassenLe u c d) : StrassenLe u (add a c) (add b d) := by
  intro k hk
  obtain ⟨n₁, hn₁, h₁⟩ := hab (2 * k) (by omega)
  obtain ⟨n₂, hn₂, h₂⟩ := hcd (2 * k) (by omega)
  have hpos : 0 < 2 * (n₁ * n₂) := Nat.mul_pos (by omega) (Nat.mul_pos hn₁ hn₂)
  refine ⟨2 * (n₁ * n₂), hpos, ?_⟩
  have s1 : le (nsmul n₂ (nsmul (2 * k * n₁) a))
      (nsmul n₂ (add (nsmul (2 * k * n₁) b) (nsmul n₁ u))) := nsmul_mono n₂ h₁
  rw [nsmul_add, ← mul_nsmul, ← mul_nsmul, ← mul_nsmul] at s1
  have s2 : le (nsmul n₁ (nsmul (2 * k * n₂) c))
      (nsmul n₁ (add (nsmul (2 * k * n₂) d) (nsmul n₂ u))) := nsmul_mono n₁ h₂
  rw [nsmul_add, ← mul_nsmul, ← mul_nsmul, ← mul_nsmul] at s2
  have eqK1 : n₂ * (2 * k * n₁) = k * (2 * (n₁ * n₂)) := by
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have eqK2 : n₁ * (2 * k * n₂) = k * (2 * (n₁ * n₂)) := by
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have eqU : n₂ * n₁ = n₁ * n₂ := Nat.mul_comm n₂ n₁
  rw [eqK1, eqU] at s1
  rw [eqK2] at s2
  have comb := add_le_add s1 s2
  rw [← nsmul_add, add_add_add_comm, ← nsmul_add, ← add_nsmul] at comb
  have eq2U : n₁ * n₂ + n₁ * n₂ = 2 * (n₁ * n₂) := by omega
  rw [eq2U] at comb
  exact comb

theorem strassenLe_of_asympLe {M : Type} [PreorderedAddCommMonoid M] {u a b : M}
    (hab : AsympLe a b) (hdom : ∀ c : M, ∃ n : Nat, 0 < n ∧ le c (nsmul n u)) :
    StrassenLe u a b := by
  rcases hab with ⟨c, hc⟩
  obtain ⟨n, hn, hcu⟩ := hdom c
  intro k _
  refine ⟨n, hn, ?_⟩
  exact le_trans (hc (k * n)) (add_le_add (le_refl _) hcu)

/-- Monotone additive natural-valued spectral functional `φ : M → ℕ`. -/
structure SpectralFunctional (M : Type) [PreorderedAddCommMonoid M] where
  toFun : M → Nat
  map_zero : toFun zero = 0
  map_add : ∀ a b, toFun (add a b) = toFun a + toFun b
  map_mono : ∀ {a b}, le a b → toFun a ≤ toFun b

theorem SpectralFunctional.map_nsmul {M : Type} [PreorderedAddCommMonoid M]
    (φ : SpectralFunctional M) (n : Nat) (a : M) :
    φ.toFun (nsmul n a) = n * φ.toFun a := by
  induction n with
  | zero => simp [nsmul, φ.map_zero]
  | succ n ih =>
    rw [nsmul, φ.map_add, ih, Nat.succ_mul]

/-- Archimedean cancellation in `ℕ`: if `∀ n, n * x ≤ n * y + z`, then `x ≤ y`. -/
theorem nat_archimedean_le {x y z : Nat} (h : ∀ n : Nat, n * x ≤ n * y + z) : x ≤ y := by
  by_cases hxy : x ≤ y
  · exact hxy
  · have hlt : y + 1 ≤ x := by omega
    have hstep := h (z + 1)
    have hmul : (z + 1) * (y + 1) ≤ (z + 1) * x := Nat.mul_le_mul_left (z + 1) hlt
    have hexp : (z + 1) * (y + 1) = (z + 1) * y + z + 1 := by
      rw [Nat.mul_succ]; omega
    omega

/-- Soundness of natural spectral functionals for bounded-overhead asymptotic dominance `≤_∞`. -/
theorem spectral_soundness_asymp {M : Type} [PreorderedAddCommMonoid M]
    (φ : SpectralFunctional M) {a b : M} (h : AsympLe a b) :
    φ.toFun a ≤ φ.toFun b := by
  rcases h with ⟨c, hc⟩
  refine nat_archimedean_le (z := φ.toFun c) fun n => ?_
  have hle := φ.map_mono (hc n)
  rw [φ.map_nsmul, φ.map_add, φ.map_nsmul] at hle
  exact hle

/-- Soundness of natural spectral functionals for Strassen `o(n)` asymptotic dominance. -/
theorem spectral_soundness_strassen {M : Type} [PreorderedAddCommMonoid M]
    (φ : SpectralFunctional M) {u a b : M} (h : StrassenLe u a b) :
    φ.toFun a ≤ φ.toFun b := by
  refine nat_archimedean_le (z := φ.toFun u) fun k => ?_
  by_cases hk0 : k = 0
  · subst hk0; simp
  · obtain ⟨n, hn, hle⟩ := h k (by omega)
    have hφ := φ.map_mono hle
    rw [φ.map_nsmul, φ.map_add, φ.map_nsmul, φ.map_nsmul] at hφ
    have hrew1 : k * n * φ.toFun a = n * (k * φ.toFun a) := by
      simp [Nat.mul_assoc, Nat.mul_left_comm]
    have hrew2 : k * n * φ.toFun b + n * φ.toFun u = n * (k * φ.toFun b + φ.toFun u) := by
      rw [Nat.mul_add]
      have : k * n * φ.toFun b = n * (k * φ.toFun b) := by
        simp [Nat.mul_assoc, Nat.mul_left_comm]
      rw [this]
    rw [hrew1, hrew2] at hφ
    exact Nat.le_of_mul_le_mul_left hφ hn

/-- Strict separation witness theorem for `≤_∞`: a single monotone additive witness refutes dominance. -/
theorem spectral_strict_separation_asymp {M : Type} [PreorderedAddCommMonoid M]
    (φ : SpectralFunctional M) {a b : M} (hsep : φ.toFun b < φ.toFun a) :
    ¬ AsympLe a b := fun h =>
  Nat.not_le_of_gt hsep (spectral_soundness_asymp φ h)

/-- Strict separation witness theorem for Strassen `o(n)` dominance. -/
theorem spectral_strict_separation_strassen {M : Type} [PreorderedAddCommMonoid M]
    (φ : SpectralFunctional M) {u a b : M} (hsep : φ.toFun b < φ.toFun a) :
    ¬ StrassenLe u a b := fun h =>
  Nat.not_le_of_gt hsep (spectral_soundness_strassen φ h)

/-- Exact nonnegative rational number `num / den` (`den > 0`) for fractional trade-off weights. -/
structure QNonneg where
  num : Nat
  den : Nat
  den_pos : 0 < den
  deriving Repr

def QNonneg.zero : QNonneg := ⟨0, 1, by omega⟩

def QNonneg.add (p q : QNonneg) : QNonneg :=
  ⟨p.num * q.den + q.num * p.den, p.den * q.den, Nat.mul_pos p.den_pos q.den_pos⟩

def QNonneg.nsmul (n : Nat) (p : QNonneg) : QNonneg :=
  ⟨n * p.num, p.den, p.den_pos⟩

def QNonneg.le (p q : QNonneg) : Prop :=
  p.num * q.den ≤ q.num * p.den

def QNonneg.lt (p q : QNonneg) : Prop :=
  p.num * q.den < q.num * p.den

def QNonneg.eqv (p q : QNonneg) : Prop :=
  p.num * q.den = q.num * p.den

theorem QNonneg.le_refl (p : QNonneg) : p.le p := Nat.le_refl _

theorem QNonneg.le_trans {p q r : QNonneg} (h1 : p.le q) (h2 : q.le r) : p.le r := by
  unfold QNonneg.le at h1 h2 ⊢
  have m1 : p.num * q.den * r.den ≤ q.num * p.den * r.den := Nat.mul_le_mul_right r.den h1
  have m2 : q.num * r.den * p.den ≤ r.num * q.den * p.den := Nat.mul_le_mul_right p.den h2
  have eq1 : q.num * p.den * r.den = q.num * r.den * p.den := by
    simp [Nat.mul_left_comm, Nat.mul_comm]
  have eqL : p.num * q.den * r.den = q.den * (p.num * r.den) := by
    simp [Nat.mul_left_comm, Nat.mul_comm]
  have eqR : r.num * q.den * p.den = q.den * (r.num * p.den) := by
    simp [Nat.mul_left_comm, Nat.mul_comm]
  have comb : q.den * (p.num * r.den) ≤ q.den * (r.num * p.den) := by
    rw [← eqL, ← eqR]; exact Nat.le_trans m1 (eq1 ▸ m2)
  exact Nat.le_of_mul_le_mul_left comb q.den_pos

theorem QNonneg.add_le_of_eqv_left {p p' q : QNonneg} (heq : p.eqv p') (hle : p'.le q) :
    p.le q := by
  unfold QNonneg.eqv at heq
  exact QNonneg.le_trans (show p.le p' by unfold QNonneg.le; omega) hle

theorem QNonneg.le_of_eqv_right {p q q' : QNonneg} (hle : p.le q') (heq : q'.eqv q) :
    p.le q := by
  unfold QNonneg.eqv at heq
  exact QNonneg.le_trans hle (show q'.le q by unfold QNonneg.le; omega)

/-- Exact-rational monotone additive spectral functional `φ : M → ℚ≥0`. -/
structure RatSpectralFunctional (M : Type) [PreorderedAddCommMonoid M] where
  toFun : M → QNonneg
  map_zero : (toFun zero).eqv QNonneg.zero
  map_add : ∀ a b, (toFun (add a b)).eqv (QNonneg.add (toFun a) (toFun b))
  map_mono : ∀ {a b}, le a b → (toFun a).le (toFun b)

theorem RatSpectralFunctional.map_nsmul {M : Type} [PreorderedAddCommMonoid M]
    (φ : RatSpectralFunctional M) (n : Nat) (a : M) :
    (φ.toFun (nsmul n a)).eqv (QNonneg.nsmul n (φ.toFun a)) := by
  induction n with
  | zero =>
    unfold QNonneg.eqv QNonneg.nsmul
    have hz := φ.map_zero
    simp only [QNonneg.eqv, QNonneg.zero, Nat.mul_one, Nat.zero_mul] at hz
    simp only [nsmul, Nat.zero_mul, hz]
  | succ n ih =>
    have hadd := φ.map_add (nsmul n a) a
    unfold QNonneg.eqv QNonneg.add at hadd
    unfold QNonneg.eqv QNonneg.nsmul at ih ⊢
    have hden_pos : 0 < (φ.toFun (nsmul n a)).den := (φ.toFun (nsmul n a)).den_pos
    have hmul : (φ.toFun (nsmul n a)).den * ((φ.toFun (nsmul (n + 1) a)).num * (φ.toFun a).den) =
                (φ.toFun (nsmul n a)).den * ((n + 1) * (φ.toFun a).num * (φ.toFun (nsmul (n + 1) a)).den) := by
      have step : (φ.toFun (add (nsmul n a) a)).num * ((φ.toFun (nsmul n a)).den * (φ.toFun a).den) =
          ((φ.toFun (nsmul n a)).num * (φ.toFun a).den + (φ.toFun a).num * (φ.toFun (nsmul n a)).den) *
          (φ.toFun (add (nsmul n a) a)).den := hadd
      calc (φ.toFun (nsmul n a)).den * ((φ.toFun (nsmul (n + 1) a)).num * (φ.toFun a).den)
          = (φ.toFun (add (nsmul n a) a)).num * ((φ.toFun (nsmul n a)).den * (φ.toFun a).den) := by
              simp [nsmul, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
        _ = ((φ.toFun (nsmul n a)).num * (φ.toFun a).den + (φ.toFun a).num * (φ.toFun (nsmul n a)).den) *
            (φ.toFun (add (nsmul n a) a)).den := step
        _ = (n * (φ.toFun a).num * (φ.toFun (nsmul n a)).den + (φ.toFun a).num * (φ.toFun (nsmul n a)).den) *
            (φ.toFun (add (nsmul n a) a)).den := by rw [ih]
        _ = (φ.toFun (nsmul n a)).den * ((n + 1) * (φ.toFun a).num * (φ.toFun (nsmul (n + 1) a)).den) := by
              simp only [nsmul, Nat.add_mul, Nat.one_mul, Nat.mul_add]
              simp [Nat.mul_assoc, Nat.mul_left_comm]
    exact Nat.eq_of_mul_eq_mul_left hden_pos hmul

/-- Soundness of exact-rational spectral functionals for `≤_∞`. -/
theorem rat_spectral_soundness_asymp {M : Type} [PreorderedAddCommMonoid M]
    (φ : RatSpectralFunctional M) {a b : M} (h : AsympLe a b) :
    (φ.toFun a).le (φ.toFun b) := by
  rcases h with ⟨c, hc⟩
  let pa := φ.toFun a
  let pb := φ.toFun b
  let pc := φ.toFun c
  have harch : ∀ n : Nat,
      n * (pa.num * pb.den * pc.den) ≤
      n * (pb.num * pa.den * pc.den) + pc.num * pa.den * pb.den := by
    intro n
    have h1 : (φ.toFun (nsmul n a)).le (φ.toFun (add (nsmul n b) c)) := φ.map_mono (hc n)
    have h2 : (QNonneg.nsmul n pa).le (QNonneg.add (QNonneg.nsmul n pb) pc) := by
      have hna := φ.map_nsmul n a
      have hnb := φ.map_nsmul n b
      have hadd := φ.map_add (nsmul n b) c
      have hL : (QNonneg.nsmul n pa).le (φ.toFun (nsmul n a)) := by
        unfold QNonneg.le; unfold QNonneg.eqv at hna; dsimp only [pa]; omega
      have hR : (φ.toFun (add (nsmul n b) c)).le (QNonneg.add (QNonneg.nsmul n pb) pc) := by
        have hstep1 : (φ.toFun (add (nsmul n b) c)).le (QNonneg.add (φ.toFun (nsmul n b)) pc) := by
          unfold QNonneg.le; unfold QNonneg.eqv at hadd; dsimp only [pc]; omega
        have hstep2 : (QNonneg.add (φ.toFun (nsmul n b)) pc).le (QNonneg.add (QNonneg.nsmul n pb) pc) := by
          unfold QNonneg.le QNonneg.add QNonneg.nsmul
          unfold QNonneg.eqv QNonneg.nsmul at hnb
          dsimp only [pb, pc] at hnb ⊢
          have hexp :
              ((φ.toFun (nsmul n b)).num * (φ.toFun c).den + (φ.toFun c).num * (φ.toFun (nsmul n b)).den) * ((φ.toFun b).den * (φ.toFun c).den) =
              ((n * (φ.toFun b).num) * (φ.toFun c).den + (φ.toFun c).num * (φ.toFun b).den) * ((φ.toFun (nsmul n b)).den * (φ.toFun c).den) := by
            have t1 : (φ.toFun (nsmul n b)).num * (φ.toFun c).den * ((φ.toFun b).den * (φ.toFun c).den) =
                ((φ.toFun (nsmul n b)).num * (φ.toFun b).den) * ((φ.toFun c).den * (φ.toFun c).den) := by
              simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
            have t2 : (n * (φ.toFun b).num) * (φ.toFun c).den * ((φ.toFun (nsmul n b)).den * (φ.toFun c).den) =
                (n * (φ.toFun b).num * (φ.toFun (nsmul n b)).den) * ((φ.toFun c).den * (φ.toFun c).den) := by
              simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
            have t3 : (φ.toFun c).num * (φ.toFun (nsmul n b)).den * ((φ.toFun b).den * (φ.toFun c).den) =
                (φ.toFun c).num * (φ.toFun b).den * ((φ.toFun (nsmul n b)).den * (φ.toFun c).den) := by
              simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
            rw [Nat.add_mul, Nat.add_mul, t1, t2, t3, hnb]
          omega
        exact QNonneg.le_trans hstep1 hstep2
      exact QNonneg.le_trans hL (QNonneg.le_trans h1 hR)
    unfold QNonneg.le QNonneg.add QNonneg.nsmul at h2
    dsimp only at h2
    have hL : (n * pa.num) * (pb.den * pc.den) = n * (pa.num * pb.den * pc.den) := by
      simp [Nat.mul_assoc]
    have hR : (n * pb.num * pc.den + pc.num * pb.den) * pa.den =
        n * (pb.num * pa.den * pc.den) + pc.num * pa.den * pb.den := by
      rw [Nat.add_mul]
      have r1 : n * pb.num * pc.den * pa.den = n * (pb.num * pa.den * pc.den) := by
        simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
      have r2 : pc.num * pb.den * pa.den = pc.num * pa.den * pb.den := by
        simp [Nat.mul_left_comm, Nat.mul_comm]
      rw [r1, r2]
    rw [hL, hR] at h2
    exact h2
  have hres := nat_archimedean_le harch
  unfold QNonneg.le
  have eq1 : pa.num * pb.den * pc.den = pc.den * (pa.num * pb.den) := Nat.mul_comm _ _
  have eq2 : pb.num * pa.den * pc.den = pc.den * (pb.num * pa.den) := Nat.mul_comm _ _
  rw [eq1, eq2] at hres
  exact Nat.le_of_mul_le_mul_left hres pc.den_pos

/-- Strict separation via an exact-rational spectral witness. -/
theorem rat_spectral_strict_separation_asymp {M : Type} [PreorderedAddCommMonoid M]
    (φ : RatSpectralFunctional M) {a b : M} (hsep : (φ.toFun b).lt (φ.toFun a)) :
    ¬ AsympLe a b := by
  intro h
  have hle := rat_spectral_soundness_asymp φ h
  unfold QNonneg.lt at hsep
  unfold QNonneg.le at hle
  omega

/-! ### Multidimensional Non-Compensatory Resource Profiles (`CTA-01` §6 / `CB23`) -/

/-- `k`-dimensional resource/cost profile (`Fin k → ℕ`), e.g. 5D `(MDL, HBM, KV, latency, deficit)`. -/
abbrev CostVec (k : Nat) := Fin k → Nat

instance instPreorderedAddCommMonoidCostVec (k : Nat) : PreorderedAddCommMonoid (CostVec k) where
  zero := fun _ => 0
  add a b := fun i => a i + b i
  le a b := ∀ i, a i ≤ b i
  add_assoc a b c := funext fun i => Nat.add_assoc (a i) (b i) (c i)
  add_comm a b := funext fun i => Nat.add_comm (a i) (b i)
  zero_add a := funext fun i => Nat.zero_add (a i)
  le_refl a := fun i => Nat.le_refl (a i)
  le_trans hab hbc := fun i => Nat.le_trans (hab i) (hbc i)
  add_le_add hab hcd := fun i => Nat.add_le_add (hab i) (hcd i)

/-- Coordinate projection spectral functional `π_i : CostVec k → ℕ`. -/
def coordFunctional {k : Nat} (i : Fin k) : SpectralFunctional (CostVec k) where
  toFun a := a i
  map_zero := rfl
  map_add _ _ := rfl
  map_mono h := h i

/-- Nonnegative linear scalarization `φ_w(a) = ∑_{i < k} w_i a_i`. -/
def dotSum : ∀ {k : Nat}, (Fin k → Nat) → (Fin k → Nat) → Nat
  | 0, _, _ => 0
  | _ + 1, w, a => dotSum (fun i => w i.castSucc) (fun i => a i.castSucc) + w (Fin.last _) * a (Fin.last _)

theorem dotSum_zero_right {k : Nat} (w : Fin k → Nat) : dotSum w (fun _ => 0) = 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp [dotSum, ih]

theorem dotSum_add_right {k : Nat} (w a b : Fin k → Nat) :
    dotSum w (fun i => a i + b i) = dotSum w a + dotSum w b := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [dotSum, ih, Nat.mul_add]
    omega

theorem dotSum_mono_right {k : Nat} (w a b : Fin k → Nat) (h : ∀ i, a i ≤ b i) :
    dotSum w a ≤ dotSum w b := by
  induction k with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [dotSum]
    exact Nat.add_le_add (ih _ _ _ (fun i => h i.castSucc))
      (Nat.mul_le_mul_left _ (h (Fin.last k)))

def weightedFunctional {k : Nat} (w : Fin k → Nat) : SpectralFunctional (CostVec k) where
  toFun a := dotSum w a
  map_zero := dotSum_zero_right w
  map_add a b := dotSum_add_right w a b
  map_mono h := dotSum_mono_right w _ _ h

/-- Strassen Completeness / Non-Compensatory Multidimensional Pareto Theorem (`CTA-01` §6 / `CB23`):
    on `CostVec k`, asymptotic dominance `a ≤_∞ b` holds iff componentwise dominance `a ≤ b` holds.
    No gain on axis `j` can asymptotically compensate for a strict regression on axis `i`. -/
theorem costVec_asympLe_iff_le {k : Nat} (a b : CostVec k) :
    AsympLe a b ↔ le a b := by
  constructor
  · intro h i
    exact spectral_soundness_asymp (coordFunctional i) h
  · exact asympLe_of_le

/-! ### Amortized Shared-Weight Deployment vs Independent Replicas -/

/-- Shared-weight batched deployment monoid: static weight storage combines via `max`
    (paid once for shared weights), while per-query dynamic cost combines via `+`. -/
structure AmortizedCost where
  staticBytes : Nat
  dynamicCost : Nat
  deriving Repr, DecidableEq

instance instPreorderedAddCommMonoidAmortizedCost : PreorderedAddCommMonoid AmortizedCost where
  zero := ⟨0, 0⟩
  add a b := ⟨max a.staticBytes b.staticBytes, a.dynamicCost + b.dynamicCost⟩
  le a b := a.staticBytes ≤ b.staticBytes ∧ a.dynamicCost ≤ b.dynamicCost
  add_assoc a b c := by
    cases a; cases b; cases c
    simp only [AmortizedCost.mk.injEq, Nat.add_assoc, and_true]
    omega
  add_comm a b := by
    cases a; cases b
    simp only [AmortizedCost.mk.injEq, Nat.add_comm, and_true]
    omega
  zero_add a := by
    cases a
    simp only [AmortizedCost.mk.injEq, Nat.zero_add, and_true]
    omega
  le_refl a := ⟨Nat.le_refl _, Nat.le_refl _⟩
  le_trans h1 h2 := ⟨Nat.le_trans h1.1 h2.1, Nat.le_trans h1.2 h2.2⟩
  add_le_add h1 h2 := ⟨by dsimp only; omega, Nat.add_le_add h1.2 h2.2⟩

theorem nsmul_amortizedCost (n : Nat) (a : AmortizedCost) :
    (nsmul n a).staticBytes ≤ a.staticBytes ∧ (nsmul n a).dynamicCost = n * a.dynamicCost := by
  induction n with
  | zero => simp [nsmul, zero]
  | succ n ih =>
    rcases ih with ⟨hs, hd⟩
    simp only [nsmul, add, hd, Nat.succ_mul]
    exact ⟨by omega, trivial⟩

/-- Dynamic per-query cost is a spectral functional on `AmortizedCost`. -/
def dynamicFunctional : SpectralFunctional AmortizedCost where
  toFun a := a.dynamicCost
  map_zero := rfl
  map_add _ _ := rfl
  map_mono h := h.2

/-- Amortization Theorem: in the shared-weight monoid, static storage vanishes from `≤_∞`:
    `a ≤_∞ b ↔ a.dynamicCost ≤ b.dynamicCost`!
    Contrasts formally with `costVec_asympLe_iff_le`, explaining why `CTA-01` §6 separates
    persistent storage from per-token compute in its accounting contract. -/
theorem amortized_asympLe_iff (a b : AmortizedCost) :
    AsympLe a b ↔ a.dynamicCost ≤ b.dynamicCost := by
  constructor
  · intro h
    exact spectral_soundness_asymp dynamicFunctional h
  · intro hd
    refine ⟨⟨a.staticBytes, 0⟩, fun n => ?_⟩
    have ha := nsmul_amortizedCost n a
    have hb := nsmul_amortizedCost n b
    show (nsmul n a).staticBytes ≤ max (nsmul n b).staticBytes a.staticBytes ∧
         (nsmul n a).dynamicCost ≤ (nsmul n b).dynamicCost + 0
    refine ⟨by omega, ?_⟩
    rw [ha.2, hb.2, Nat.add_zero]
    exact Nat.mul_le_mul_left n hd

/-! ### Subadditive Resource-Cone Closure & Discrete `LogMassLE` (`gln`'s `Mass.lean`) -/

/-- Monotone additive homomorphism between preordered commutative monoids
    (models interface coarsening / `Classes.push` in `constantterm/gln`). -/
structure MonoidPush (M M' : Type) [PreorderedAddCommMonoid M] [PreorderedAddCommMonoid M'] where
  toFun : M → M'
  map_zero : toFun zero = zero
  map_add : ∀ a b, toFun (add a b) = add (toFun a) (toFun b)
  map_mono : ∀ {a b}, le a b → le (toFun a) (toFun b)

/-- Subadditive resource cone on `M` (extrapolated from `Classes.logMassBounds` in `gln`'s `Mass.lean`):
    a budget relation `mem a c` closed under `(0, 0)`, `+`, budget slack `c₁ ≤ c₂`,
    and simulation dominance `a' ≤ a`. -/
structure CostCone (M : Type) [PreorderedAddCommMonoid M] where
  mem : M → Nat → Prop
  zero_mem : mem zero 0
  add_mem : ∀ {a b c₁ c₂}, mem a c₁ → mem b c₂ → mem (add a b) (c₁ + c₂)
  mono_cost : ∀ {a c₁ c₂}, mem a c₁ → c₁ ≤ c₂ → mem a c₂
  down_mem : ∀ {a' a c}, le a' a → mem a c → mem a' c

theorem CostCone.nsmul_mem {M : Type} [PreorderedAddCommMonoid M]
    (R : CostCone M) {a : M} {c : Nat} (h : R.mem a c) (n : Nat) :
    R.mem (nsmul n a) (n * c) := by
  induction n with
  | zero => simpa [nsmul] using R.zero_mem
  | succ n ih =>
    rw [nsmul, Nat.succ_mul]
    exact R.add_mem ih h

/-- Coarsening / pushforward closure of a `CostCone` along any monotone monoid homomorphism `f`
    (exact abstract counterpart of `push_mem_logMassBounds` in `gln`'s `Mass.lean`). -/
def CostCone.push {M M' : Type} [PreorderedAddCommMonoid M] [PreorderedAddCommMonoid M']
    (f : MonoidPush M M') (R : CostCone M) : CostCone M' where
  mem a' c := ∃ a : M, le a' (f.toFun a) ∧ R.mem a c
  zero_mem := ⟨zero, by rw [f.map_zero]; exact le_refl zero, R.zero_mem⟩
  add_mem := by
    rintro a' b' c₁ c₂ ⟨a, ha, hRa⟩ ⟨b, hb, hRb⟩
    refine ⟨add a b, ?_, R.add_mem hRa hRb⟩
    rw [f.map_add]
    exact add_le_add ha hb
  mono_cost := by
    rintro a' c₁ c₂ ⟨a, ha, hR⟩ hle
    exact ⟨a, ha, R.mono_cost hR hle⟩
  down_mem := by
    rintro a'' a' c hle ⟨a, ha, hR⟩
    exact ⟨a, le_trans hle ha, hR⟩

/-- Intersection of two resource cones is a resource cone (multi-constraint budget closure). -/
def CostCone.inter {M : Type} [PreorderedAddCommMonoid M]
    (R₁ R₂ : CostCone M) : CostCone M where
  mem a c := R₁.mem a c ∧ R₂.mem a c
  zero_mem := ⟨R₁.zero_mem, R₂.zero_mem⟩
  add_mem h1 h2 := ⟨R₁.add_mem h1.1 h2.1, R₂.add_mem h1.2 h2.2⟩
  mono_cost h hle := ⟨R₁.mono_cost h.1 hle, R₂.mono_cost h.2 hle⟩
  down_mem hle h := ⟨R₁.down_mem hle h.1, R₂.down_mem hle h.2⟩

/-- Spectral lower bound on asymptotic amortized cone cost:
    if `φ` is dominated by `R` (`∀ a c, R.mem a c → φ a ≤ c`), then any asymptotic budget
    `∃ c₀, ∀ n, R.mem (n • a) (n * c + c₀)` forces `φ a ≤ c`. -/
theorem CostCone.spectral_le_amortized {M : Type} [PreorderedAddCommMonoid M]
    (R : CostCone M) (φ : SpectralFunctional M)
    (hdom : ∀ a c, R.mem a c → φ.toFun a ≤ c)
    {a : M} {c c₀ : Nat} (hamort : ∀ n : Nat, R.mem (nsmul n a) (n * c + c₀)) :
    φ.toFun a ≤ c := by
  refine nat_archimedean_le (z := c₀) fun n => ?_
  have hle := hdom (nsmul n a) (n * c + c₀) (hamort n)
  rw [φ.map_nsmul] at hle
  exact hle

/-- Sum of nonnegative integer sample weights. -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

theorem listSum_append (u v : List Nat) : listSum (u ++ v) = listSum u + listSum v := by
  induction u with
  | nil => simp [listSum]
  | cons x xs ih => simp [listSum, ih, Nat.add_assoc]

theorem listSum_map_mul (x : Nat) (v : List Nat) :
    listSum (v.map (fun y => x * y)) = x * listSum v := by
  induction v with
  | nil => simp [listSum]
  | cons y ys ih => simp [listSum, ih, Nat.mul_add]

/-- Kronecker product of sample weight tables (`μ ⊠ ν` in `gln`'s `Tensor.Classes` / `Mass`). -/
def kronWeights : List Nat → List Nat → List Nat
  | [], _ => []
  | x :: xs, v => v.map (fun y => x * y) ++ kronWeights xs v

theorem listSum_kronWeights (u v : List Nat) :
    listSum (kronWeights u v) = listSum u * listSum v := by
  induction u with
  | nil => simp [kronWeights, listSum]
  | cons x xs ih =>
    simp only [kronWeights, listSum_append, listSum_map_mul, ih, listSum, Nat.add_mul]

/-- Discrete base-2 `LogMassLE` predicate mirroring `Tensor.LogMassLE` (`Mass.lean` line 12). -/
def LogMassLE2 (u : List Nat) (h : Nat) : Prop :=
  listSum u ≤ 2 ^ h

theorem LogMassLE2.unit : LogMassLE2 [1] 0 := by
  simp [LogMassLE2, listSum]

/-- Subadditivity of discrete log-mass under Kronecker product (exact discrete mirror of
    `Tensor.LogMassLE.kron` in `constantterm/gln/ForMathlib/AsymptoticSpectrum/Tensor/Mass.lean`). -/
theorem LogMassLE2.kron {u v : List Nat} {h₁ h₂ : Nat}
    (hu : LogMassLE2 u h₁) (hv : LogMassLE2 v h₂) :
    LogMassLE2 (kronWeights u v) (h₁ + h₂) := by
  unfold LogMassLE2 at hu hv ⊢
  rw [listSum_kronWeights, Nat.pow_add]
  exact Nat.mul_le_mul hu hv

end StrassenSpectrum

end GlnPfaffianSpectrum01

