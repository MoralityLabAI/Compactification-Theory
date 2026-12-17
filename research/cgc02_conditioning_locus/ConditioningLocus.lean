/-
CGC-02: Precision-Conditioning Separation near Algebraic Exceptional Loci (Formal Core)

Mechanizes in pure Lean 4.34.1 (no Mathlib, zero placeholders, standard axioms only):
1. 2x2 Bilinear / LoRA Rank-Drop Conditioning Obstruction:
   - Exact adjugate/Cramer inversion identities, rational height-vs-determinant equality,
     and singular-locus unsolvability on V(det).
   - Border-rank-1 family A_M = [[1, 1], [1, 1 + 1/M]] approaching V(det):
     exact unit-margin weight height lower bound >= M, and a representation-independent
     sharp quantization-bit lower bound (2^b >= 2M + 4) for ANY symmetric 2^b-level
     uniform quantizer (and exact achievability at 2^b >= 2M + 4), plus rank-1 LoRA
     factor inheritance — while stored label capacity stays constant (2 bits).
2. CGC-01 Protected-Kernel Jacobian Obstruction:
   - Exact unreachability on V(det(J|_K)) when adj(J|_K) e != 0.
   - Exact inverse-determinant L_inf and L2^2 repair-norm identities, quadratic Newton
     remainder blowup Omega(1 / det(J|_K)^2) along J_M -> V(det), and quantization-bit
     blowup for residual-cancelling repairs.
3. Trilinear / SwiGLU-Style 2x2x2 Border-Rank Conditioning Blowup:
   - Cayley degree-4 hyperdeterminant, slice-pencil discriminant identity, GL2^3
     relative invariance, exact rank-2 factorization Det(T) = (du dv dw)^2,
     W-state rank-2 impossibility over Q.
   - Universal gauge-independent lower bound: for EVERY exact fixed-point rank-2
     decomposition of S_M = T_M / M^2 with arbitrary per-factor denominators,
     the cancelling summand amplitude equals M (|R1_000| / Q = M = 1 / sqrt(Det(S_M)))
     and the integer grid factor height obeys H >= M (requiring >= log2(2M + 1) bits
     per weight), while ambient dimension stays fixed at 8 entries and rank stays 2.
4. Explicit (Z, B) Tube Bounds & Well-Conditioned Orthogonal Control:
   - Outside the singular tube {|det| >= delta}, explicit uniform height, repair-norm,
     Newton-remainder, and quantization-bit ceilings B(delta) hold; outside the
     mode-3 tensor tube {|dw| >= delta_w}, summand entries are uniformly bounded.
   - Orthogonal control (I_n, det = 1): n arbitrary binary labels (n bits of stored
     information) are realized with unit margin at b = 1 bit per weight for every n,
     separating genuine information growth from conditioning blowup near Z.
-/

namespace CGC02

/-! ## 0. Elementary Integer / Nat Helpers -/

theorem int_sq_nonneg (x : Int) : x * x ≥ 0 := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

theorem nat_max_self (a : Nat) : Nat.max a a = a := by
  simp only [Nat.max_def]
  split <;> omega

theorem max_mul_left (c a b : Nat) : c * Nat.max a b = Nat.max (c * a) (c * b) := by
  simp only [Nat.max_def]
  by_cases h : a ≤ b
  · have hm : c * a ≤ c * b := Nat.mul_le_mul_left c h
    simp [h, hm]
  · have h' : b ≤ a := Nat.le_of_not_ge h
    have hm : c * b ≤ c * a := Nat.mul_le_mul_left c h'
    by_cases hEq : c * a ≤ c * b
    · have hEq' : c * a = c * b := Nat.le_antisymm hEq hm
      simp [h, hEq']
    · simp [h, hEq]

theorem nat_cube_le_of_le (a b c H : Nat) (ha : a ≤ H) (hb : b ≤ H) (hc : c ≤ H) :
    a * b * c ≤ H * H * H := by
  have hab : a * b ≤ H * H := Nat.mul_le_mul ha hb
  exact Nat.mul_le_mul hab hc

theorem nat_le_of_cube_le (M H : Nat) (h : M * M * M ≤ H * H * H) : M ≤ H := by
  by_cases hle : M ≤ H
  · exact hle
  · have hgt : H < M := Nat.lt_of_not_ge hle
    have h1 : H * H < M * M := by
      have hpos : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le H) hgt
      have a1 : H * H ≤ H * M := Nat.mul_le_mul_left H (Nat.le_of_lt hgt)
      have a2 : H * M < M * M := Nat.mul_lt_mul_of_pos_right hgt hpos
      exact Nat.lt_of_le_of_lt a1 a2
    have h2 : H * H * H < M * M * M := by
      have a1 : H * H * H ≤ H * H * M := Nat.mul_le_mul_left (H * H) (Nat.le_of_lt hgt)
      have a2 : H * H * M < M * M * M :=
        Nat.mul_lt_mul_of_pos_right h1 (Nat.lt_of_le_of_lt (Nat.zero_le H) hgt)
      exact Nat.lt_of_le_of_lt a1 a2
    exact absurd h (Nat.not_le_of_gt h2)

theorem nat_le_of_sq_eq (a b : Nat) (h : a * a = b * b) : a = b := by
  by_cases hlt : a < b
  · have a1 : a * a ≤ a * b := Nat.mul_le_mul_left a (Nat.le_of_lt hlt)
    have a2 : a * b < b * b := Nat.mul_lt_mul_of_pos_right hlt (Nat.lt_of_le_of_lt (Nat.zero_le a) hlt)
    omega
  · by_cases hgt : b < a
    · have a1 : b * b ≤ b * a := Nat.mul_le_mul_left b (Nat.le_of_lt hgt)
      have a2 : b * a < a * a := Nat.mul_lt_mul_of_pos_right hgt (Nat.lt_of_le_of_lt (Nat.zero_le b) hgt)
      omega
    · omega

/-! ## 1. 2x2 Bilinear / LoRA Rank-Drop Conditioning Obstruction -/

/-- A 2x2 integer matrix `[[a, b], [c, d]]`. -/
structure Mat22 where
  a : Int
  b : Int
  c : Int
  d : Int

/-- Determinant `det(A) = a*d - b*c`. -/
def det22 (A : Mat22) : Int :=
  A.a * A.d - A.b * A.c

/-- Classical adjugate `adj(A) = [[d, -b], [-c, a]]`. -/
def adj22 (A : Mat22) : Mat22 :=
  ⟨A.d, -A.b, -A.c, A.a⟩

/-- Matrix-vector product `A * v`. -/
def mulVec22 (A : Mat22) (v : Int × Int) : Int × Int :=
  (A.a * v.1 + A.b * v.2, A.c * v.1 + A.d * v.2)

/-- Scalar multiplication on `Int × Int`. -/
def scaleVec2 (s : Int) (v : Int × Int) : Int × Int :=
  (s * v.1, s * v.2)

/-- L-infinity height (max absolute entry) of a 2-vector. -/
def vecInf (v : Int × Int) : Nat :=
  Nat.max v.1.natAbs v.2.natAbs

/-- Squared Euclidean norm of a 2-vector. -/
def vecL2Sq (v : Int × Int) : Int :=
  v.1 * v.1 + v.2 * v.2

/-- Exact left adjugate identity: `adj(A) (A x) = det(A) * x`. -/
theorem mat22_adj_mul_left (A : Mat22) (x : Int × Int) :
    mulVec22 (adj22 A) (mulVec22 A x) = scaleVec2 (det22 A) x := by
  dsimp [mulVec22, adj22, scaleVec2, det22]
  ext <;> grind

/-- Exact right adjugate identity: `A (adj(A) b) = det(A) * b`. -/
theorem mat22_adj_mul_right (A : Mat22) (b : Int × Int) :
    mulVec22 A (mulVec22 (adj22 A) b) = scaleVec2 (det22 A) b := by
  dsimp [mulVec22, adj22, scaleVec2, det22]
  ext <;> grind

/-- Cramer's equation for any integer-cleared rational linear system `A x = q * b`:
    `det(A) * x = q * adj(A) b`. -/
theorem mat22_cramer_cleared (A : Mat22) (x b : Int × Int) (q : Int)
    (hSol : mulVec22 A x = scaleVec2 q b) :
    scaleVec2 (det22 A) x = scaleVec2 q (mulVec22 (adj22 A) b) := by
  have hL := mat22_adj_mul_left A x
  rw [hSol] at hL
  have hComm : mulVec22 (adj22 A) (scaleVec2 q b) = scaleVec2 q (mulVec22 (adj22 A) b) := by
    dsimp [mulVec22, scaleVec2]
    ext <;> grind
  rw [hComm] at hL
  exact hL.symm

/-- Exact height-vs-determinant scaling law: for any cleared solution `A x = q * b`,
    `|det(A)| * ||x||_inf = |q| * ||adj(A) b||_inf`.
    Hence solving `A (x/q) = b` forces solution height `||x||_inf / q = ||adj(A) b||_inf / |det(A)|`. -/
theorem mat22_solution_height_exact (A : Mat22) (x b : Int × Int) (q : Int)
    (hSol : mulVec22 A x = scaleVec2 q b) :
    (det22 A).natAbs * vecInf x = q.natAbs * vecInf (mulVec22 (adj22 A) b) := by
  have hC := mat22_cramer_cleared A x b q hSol
  have h1 : det22 A * x.1 = q * (mulVec22 (adj22 A) b).1 := congrArg Prod.fst hC
  have h2 : det22 A * x.2 = q * (mulVec22 (adj22 A) b).2 := congrArg Prod.snd hC
  have ha1 : (det22 A).natAbs * x.1.natAbs = q.natAbs * (mulVec22 (adj22 A) b).1.natAbs := by
    rw [← Int.natAbs_mul, ← Int.natAbs_mul, h1]
  have ha2 : (det22 A).natAbs * x.2.natAbs = q.natAbs * (mulVec22 (adj22 A) b).2.natAbs := by
    rw [← Int.natAbs_mul, ← Int.natAbs_mul, h2]
  dsimp [vecInf]
  rw [max_mul_left, max_mul_left, ha1, ha2]

/-- Exact singular-locus obstruction on `V(det)`: if `det(A) = 0` and `adj(A) b ≠ (0, 0)`,
    no rational solution `A (x/q) = b` (`q ≠ 0`) exists. -/
theorem mat22_singular_unsolvable (A : Mat22) (b : Int × Int) (q : Int)
    (hDet : det22 A = 0) (hq : q ≠ 0) (hAdjNe : mulVec22 (adj22 A) b ≠ (0, 0)) :
    ¬ ∃ x : Int × Int, mulVec22 A x = scaleVec2 q b := by
  rintro ⟨x, hSol⟩
  have hC := mat22_cramer_cleared A x b q hSol
  rw [hDet] at hC
  have h1 : 0 = q * (mulVec22 (adj22 A) b).1 := by
    have := congrArg Prod.fst hC
    simpa [scaleVec2] using this
  have h2 : 0 = q * (mulVec22 (adj22 A) b).2 := by
    have := congrArg Prod.snd hC
    simpa [scaleVec2] using this
  have hr1 : (mulVec22 (adj22 A) b).1 = 0 := by
    rcases Int.mul_eq_zero.mp h1.symm with hq0 | hr0
    · exact absurd hq0 hq
    · exact hr0
  have hr2 : (mulVec22 (adj22 A) b).2 = 0 := by
    rcases Int.mul_eq_zero.mp h2.symm with hq0 | hr0
    · exact absurd hq0 hq
    · exact hr0
  apply hAdjNe
  exact Prod.ext hr1 hr2

/-- Integer-cleared border-rank-1 family `M * A_M = [[M, M], [M, M + 1]]`,
    representing `A_M = [[1, 1], [1, 1 + 1/M]]` approaching rank-1 `A_∞ = [[1, 1], [1, 1]] ∈ V(det)`. -/
def borderMat (M : Int) : Mat22 :=
  ⟨M, M, M, M + 1⟩

/-- Exact determinant of the cleared border matrix: `det(M * A_M) = M`, so `det(A_M) = 1 / M`. -/
theorem borderMat_det (M : Int) : det22 (borderMat M) = M := by
  dsimp [det22, borderMat]
  grind

/-- Exact solution for unit-margin target `(0, 1)` on `A_M`:
    `A_M * (-M, M) = (0, 1)` (cleared: `(M * A_M) * (-M, M) = (0, M)`),
    with exact weight height `M`. -/
theorem borderMat_unit_target_exact (M : Int) :
    mulVec22 (borderMat M) (-M, M) = (0, M) ∧
    vecInf (-M, M) = M.natAbs := by
  constructor
  · dsimp [mulVec22, borderMat]
    ext <;> grind
  · dsimp [vecInf]
    rw [Int.natAbs_neg, nat_max_self]

/-- Any rational weight vector `w/q` (`q > 0`) achieving unit margin separation
    `(A_M (w/q))_1 ≤ 0` and `(A_M (w/q))_2 ≥ 1` (cleared: `(M*A_M w)_1 ≤ 0` and `(M*A_M w)_2 ≥ M*q`)
    must satisfy `w_2 ≥ M * q`, hence weight height `||w||_inf / q ≥ M`! -/
theorem borderMat_margin_height_lower_bound (M q : Int) (w : Int × Int)
    (hM : M ≥ 1) (hq : q ≥ 1)
    (hRow1 : (mulVec22 (borderMat M) w).1 ≤ 0)
    (hRow2 : (mulVec22 (borderMat M) w).2 ≥ M * q) :
    w.2 ≥ M * q ∧ vecInf w ≥ M.natAbs * q.natAbs := by
  dsimp [mulVec22, borderMat] at hRow1 hRow2
  have hDiff : (M * w.1 + (M + 1) * w.2) - (M * w.1 + M * w.2) = w.2 := by grind
  have hw2 : w.2 ≥ M * q := by omega
  refine ⟨hw2, ?_⟩
  have hMqNonneg : M * q ≥ 0 := Int.mul_nonneg (by omega) (by omega)
  have habs : w.2.natAbs ≥ (M * q).natAbs := by omega
  rw [Int.natAbs_mul] at habs
  exact Nat.le_trans habs (Nat.le_max_right w.1.natAbs w.2.natAbs)

/-- Signed integer grid coordinate for symmetric `2^b`-level uniform quantization:
    `gridCoord b k = 2 * k - (2^b - 1)` for `k ∈ {0, ..., 2^b - 1}`. -/
def gridCoord (b k : Nat) : Int :=
  2 * (k : Int) - ((2 ^ b - 1 : Nat) : Int)

/-- Representation-independent quantization-bit lower bound near `V(det)`:
    Consider ANY symmetric `2^b`-level uniform quantization grid over `[-S, S]` (`S > 0`):
      `w_hat_i = (S / (2^b - 1)) * gridCoord b k_i`, with `k_1, k_2 ∈ {0, ..., 2^b - 1}`.
    To strictly classify the two binary labels `y_1 = -1` on row `(1, 1)` and `y_2 = +1` on
    row `(1, 1 + 1/M)` of `A_M` — i.e. `z_1 + z_2 < 0` and `M * (z_1 + z_2) + z_2 > 0` —
    ANY choice of grid points `(k_1, k_2)` (even under optimal QAT and arbitrary scale `S > 0`)
    requires `2^b ≥ 2 * M + 4` (i.e. `b ≥ floor(log2(M)) + 2` bits per weight),
    even though only 2 binary labels (2 bits of information) are stored! -/
theorem borderMat_quant_bits_lower_bound (M b k1 k2 : Nat)
    (hM : M ≥ 1) (hb : b ≥ 1)
    (_hk1 : k1 ≤ 2 ^ b - 1) (_hk2 : k2 ≤ 2 ^ b - 1)
    (hSep1 : gridCoord b k1 + gridCoord b k2 < 0)
    (hSep2 : (M : Int) * (gridCoord b k1 + gridCoord b k2) + gridCoord b k2 > 0) :
    2 ^ b ≥ 2 * M + 4 := by
  have hPowGe2 : 2 ^ b ≥ 2 := by
    have : 2 ^ 1 ≤ 2 ^ b := Nat.pow_le_pow_right (by omega) hb
    simpa using this
  let N : Int := ((2 ^ b - 1 : Nat) : Int)
  let z1 : Int := gridCoord b k1
  let z2 : Int := gridCoord b k2
  have hN : N = ((2 ^ b : Nat) : Int) - 1 := by omega
  have hSumEven : z1 + z2 = 2 * ((k1 : Int) + (k2 : Int) - N) := by
    dsimp [z1, z2, gridCoord, N]
    omega
  have hSumLe : z1 + z2 ≤ -2 := by omega
  have hZ1Ge : z1 ≥ -N := by
    dsimp [z1, gridCoord, N]
    omega
  have hZ2Le : z2 ≤ N - 2 := by omega
  have hMul : (M : Int) * (z1 + z2) ≤ (M : Int) * (-2) :=
    Int.mul_le_mul_of_nonneg_left hSumLe (by omega)
  have hZ2Gt : z2 > 2 * (M : Int) := by
    have hSep2' : (M : Int) * (z1 + z2) + z2 > 0 := hSep2
    omega
  omega

/-- Exact sharpness (achievability) of the quantization-bit lower bound:
    whenever `2^b ≥ 2 * M + 4`, the explicit grid indices `k_1 = 0, k_2 = 2^b - 2`
    strictly separate both binary labels on `A_M`. -/
theorem borderMat_quant_bits_achievable (M b : Nat) (hM : M ≥ 1) (hBits : 2 ^ b ≥ 2 * M + 4) :
    let N := 2 ^ b - 1
    let k1 := 0
    let k2 := N - 1
    k1 ≤ N ∧ k2 ≤ N ∧
    (gridCoord b k1 + gridCoord b k2 < 0) ∧
    ((M : Int) * (gridCoord b k1 + gridCoord b k2) + gridCoord b k2 > 0) := by
  dsimp only [gridCoord]
  have hSum : (2 * ((0 : Nat) : Int) - ((2 ^ b - 1 : Nat) : Int)) +
      (2 * (((2 ^ b - 1) - 1 : Nat) : Int) - ((2 ^ b - 1 : Nat) : Int)) = -2 := by omega
  have hZ2 : 2 * (((2 ^ b - 1) - 1 : Nat) : Int) - ((2 ^ b - 1 : Nat) : Int) =
      ((2 ^ b : Nat) : Int) - 3 := by omega
  refine ⟨by omega, by omega, by omega, ?_⟩
  rw [hSum, hZ2]
  omega

/-- Rank-1 bilinear LoRA inheritance: for a rank-1 weight matrix `ΔW = u v^T` with scalar
    readout `r^T u = α > 0`, the effective linear weight is `w = α v`, so the input factor `v`
    itself inherits the exact quantization-bit lower bound `2^b ≥ 2 * M + 4`. -/
theorem lora_rank1_factor_quant_obstruction (M b k1 k2 : Nat) (alpha : Int)
    (hM : M ≥ 1) (hb : b ≥ 1) (hAlpha : alpha > 0)
    (hk1 : k1 ≤ 2 ^ b - 1) (hk2 : k2 ≤ 2 ^ b - 1)
    (hSep1 : alpha * (gridCoord b k1 + gridCoord b k2) < 0)
    (hSep2 : alpha * ((M : Int) * (gridCoord b k1 + gridCoord b k2) + gridCoord b k2) > 0) :
    2 ^ b ≥ 2 * M + 4 := by
  have h1 : gridCoord b k1 + gridCoord b k2 < 0 := by
    by_cases hge : gridCoord b k1 + gridCoord b k2 ≥ 0
    · have := Int.mul_nonneg (Int.le_of_lt hAlpha) hge
      omega
    · omega
  have h2 : (M : Int) * (gridCoord b k1 + gridCoord b k2) + gridCoord b k2 > 0 := by
    by_cases hle : (M : Int) * (gridCoord b k1 + gridCoord b k2) + gridCoord b k2 ≤ 0
    · have := Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hAlpha) hle
      omega
    · omega
  exact borderMat_quant_bits_lower_bound M b k1 k2 hM hb hk1 hk2 h1 h2

/-! ## 2. CGC-01 Protected-Kernel Jacobian Obstruction -/

/-- Exact CGC-01 kernel obstruction ON the rank-drop locus `V(det(J|_K))`:
    if `det(J|_K) = 0` and `adj(J|_K) e ≠ 0`, NO exact linearized public repair `J|_K z = -e`
    exists inside the protected kernel `K` (over `ℤ` or `ℚ`). -/
theorem cgc_jacobian_rank_drop_obstruction (J : Mat22) (e : Int × Int) (q : Int)
    (hDet : det22 J = 0) (hq : q ≠ 0) (hAdjNe : mulVec22 (adj22 J) e ≠ (0, 0)) :
    ¬ ∃ z : Int × Int, mulVec22 J z = scaleVec2 (-q) e := by
  have hneg : -q ≠ 0 := by omega
  exact mat22_singular_unsolvable J e (-q) hDet hneg hAdjNe

/-- Concrete rank-1 singular limit `J_∞ = [[1, 1], [1, 1]] ∈ V(det)`:
    any public residual `(e_1, e_2)` with `e_1 ≠ e_2` is unreachable inside `K`. -/
def singularLimitJ : Mat22 := ⟨1, 1, 1, 1⟩

theorem cgc_singular_limit_unreachable (e : Int × Int) (q : Int)
    (hq : q ≠ 0) (hDiff : e.1 ≠ e.2) :
    ¬ ∃ z : Int × Int, mulVec22 singularLimitJ z = scaleVec2 (-q) e := by
  apply cgc_jacobian_rank_drop_obstruction singularLimitJ e q (by decide) hq
  intro hEq
  have h1 : (mulVec22 (adj22 singularLimitJ) e).1 = 0 := congrArg Prod.fst hEq
  dsimp [mulVec22, adj22, singularLimitJ] at h1
  omega

/-- Exact inverse-determinant Euclidean norm squared identity for CGC-01 public repair:
    if `J z = -q e`, then `det(J)^2 * ||z||_2^2 = q^2 * ||adj(J) e||_2^2`. -/
theorem cgc_repair_l2_sq_exact (J : Mat22) (z e : Int × Int) (q : Int)
    (hSol : mulVec22 J z = scaleVec2 (-q) e) :
    (det22 J * det22 J) * vecL2Sq z = (q * q) * vecL2Sq (mulVec22 (adj22 J) e) := by
  have hC := mat22_cramer_cleared J z e (-q) hSol
  have h1 : det22 J * z.1 = -q * (mulVec22 (adj22 J) e).1 := congrArg Prod.fst hC
  have h2 : det22 J * z.2 = -q * (mulVec22 (adj22 J) e).2 := congrArg Prod.snd hC
  dsimp [vecL2Sq]
  have s1 : (det22 J * z.1) * (det22 J * z.1) =
      (-q * (mulVec22 (adj22 J) e).1) * (-q * (mulVec22 (adj22 J) e).1) :=
    congrArg (fun t => t * t) h1
  have s2 : (det22 J * z.2) * (det22 J * z.2) =
      (-q * (mulVec22 (adj22 J) e).2) * (-q * (mulVec22 (adj22 J) e).2) :=
    congrArg (fun t => t * t) h2
  grind

/-- Near-singular CGC-01 repair norm and Newton quadratic remainder blowup along `J_M → V(det)`:
    for `J_M = (1/M) * borderMat M` (so `det(J_M) = 1/M`) and unit public residual `e = (0, 1)`,
    the unique cleared repair `z` satisfying `(M * J_M) z = -q * M * e` satisfies
    `z = (q * M, -q * M)`, so:
    1. `||z||_inf = q * M = q / det(J_M)` (linear blowup in `1 / |det(J|_K)|`),
    2. `||z||_2^2 = 2 * q^2 * M^2 = 2 * q^2 / det(J_M)^2`. -/
theorem cgc_near_singular_repair_blowup (M q : Int) (z : Int × Int)
    (hM : M ≥ 1) (_hq : q ≥ 1)
    (hSol : mulVec22 (borderMat M) z = (0, -(q * M))) :
    z = (q * M, -(q * M)) ∧
    vecInf z = q.natAbs * M.natAbs ∧
    vecL2Sq z = 2 * (q * q) * (M * M) := by
  have hC := mat22_cramer_cleared (borderMat M) z (0, -M) q (by
    simpa [scaleVec2, Int.mul_neg] using hSol)
  rw [borderMat_det] at hC
  have h1 : M * z.1 = q * (M * M) := by
    have := congrArg Prod.fst hC
    dsimp [scaleVec2, mulVec22, adj22, borderMat] at this
    grind
  have h2 : M * z.2 = -(q * (M * M)) := by
    have := congrArg Prod.snd hC
    dsimp [scaleVec2, mulVec22, adj22, borderMat] at this
    grind
  have hMne : M ≠ 0 := by omega
  have hz1 : z.1 = q * M := by
    have : M * (z.1 - q * M) = 0 := by grind
    rcases Int.mul_eq_zero.mp this with h0 | h0
    · exact absurd h0 hMne
    · omega
  have hz2 : z.2 = -(q * M) := by
    have : M * (z.2 + q * M) = 0 := by grind
    rcases Int.mul_eq_zero.mp this with h0 | h0
    · exact absurd h0 hMne
    · omega
  have hz : z = (q * M, -(q * M)) := Prod.ext hz1 hz2
  refine ⟨hz, ?_, ?_⟩
  · rw [hz]
    dsimp [vecInf]
    rw [Int.natAbs_neg, nat_max_self, Int.natAbs_mul]
  · rw [hz]
    dsimp [vecL2Sq]
    grind

/-- CGC-01 Newton quadratic remainder blowup for any Hessian bound `M_U ≥ 1`:
    for the exact repair `z = (M, -M)` of `J_M` on unit residual `e = (0, 1)`,
    twice the CGC-01 remainder bound `M_U * ||z||_2^2 = 2 * M_U * M^2` grows quadratically in `M`. -/
theorem cgc_newton_remainder_quadratic_blowup (M M_U : Int) (_hM : M ≥ 1) (hMU : M_U ≥ 1) :
    M_U * vecL2Sq (M, -M) = 2 * M_U * (M * M) ∧
    M_U * vecL2Sq (M, -M) ≥ 2 * M * M := by
  dsimp [vecL2Sq]
  have hEq : M_U * (M * M + -M * -M) = 2 * M_U * (M * M) := by grind
  refine ⟨hEq, ?_⟩
  have hM2 : M * M ≥ 0 := int_sq_nonneg M
  have h2M2 : 2 * (M * M) ≥ 0 := by omega
  have hGe : M_U * (2 * (M * M)) ≥ 1 * (2 * (M * M)) :=
    Int.mul_le_mul_of_nonneg_right hMU h2M2
  have hRearr1 : M_U * (2 * (M * M)) = 2 * M_U * (M * M) := by grind
  have hRearr2 : 1 * (2 * (M * M)) = 2 * M * M := by grind
  omega

/-- CGC-01 quantized repair bit obstruction: if a quantized repair vector `z_hat` on any
    symmetric `2^b`-level grid cancels the symmetric residual `e = (1, -1)` closely enough to
    keep both residual signs strictly corrected (`(J_M z_hat)_1 < 0` and `(J_M z_hat)_2 > 0`),
    then `2^b ≥ 2 * M + 4` is required! -/
theorem cgc_repair_quant_bits_lower_bound (M b k1 k2 : Nat)
    (hM : M ≥ 1) (hb : b ≥ 1)
    (hk1 : k1 ≤ 2 ^ b - 1) (hk2 : k2 ≤ 2 ^ b - 1)
    (hFix1 : gridCoord b k1 + gridCoord b k2 < 0)
    (hFix2 : (M : Int) * (gridCoord b k1 + gridCoord b k2) + gridCoord b k2 > 0) :
    2 ^ b ≥ 2 * M + 4 :=
  borderMat_quant_bits_lower_bound M b k1 k2 hM hb hk1 hk2 hFix1 hFix2

/-! ## 3. Trilinear / SwiGLU-Style 2x2x2 Border-Rank Conditioning Blowup -/

/-- A 2x2x2 tensor over `Int` with entries `a_{ijk}` (`i, j, k ∈ {0, 1}`). -/
structure Tensor222 where
  a000 : Int
  a001 : Int
  a010 : Int
  a011 : Int
  a100 : Int
  a101 : Int
  a110 : Int
  a111 : Int

/-- Cayley's degree-4 hyperdeterminant `Det(T)` for a 2x2x2 tensor. -/
def hyperdet (T : Tensor222) : Int :=
  let p0 := T.a000 * T.a111
  let p1 := T.a001 * T.a110
  let p2 := T.a010 * T.a101
  let p3 := T.a011 * T.a100
  p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3
  - 2 * (p0 * p1 + p0 * p2 + p0 * p3 + p1 * p2 + p1 * p3 + p2 * p3)
  + 4 * (T.a000 * T.a011 * T.a101 * T.a110 + T.a001 * T.a010 * T.a100 * T.a111)

/-- Slice-pencil quadratic coefficients of `det(λ M_0 + μ M_1) = c0 λ^2 + c1 λ μ + c2 μ^2`. -/
def sliceC0 (T : Tensor222) : Int := T.a000 * T.a110 - T.a010 * T.a100
def sliceC1 (T : Tensor222) : Int := T.a000 * T.a111 - T.a010 * T.a101 + T.a001 * T.a110 - T.a011 * T.a100
def sliceC2 (T : Tensor222) : Int := T.a001 * T.a111 - T.a011 * T.a101

/-- Exact slice-pencil discriminant identity: `Det(T) = c1^2 - 4 * c0 * c2`. -/
theorem hyperdet_eq_slice_discriminant (T : Tensor222) :
    hyperdet T = sliceC1 T * sliceC1 T - 4 * sliceC0 T * sliceC2 T := by
  dsimp [hyperdet, sliceC0, sliceC1, sliceC2]
  grind

/-- Uniform scalar multiplication of a 2x2x2 tensor. -/
def scaleT (s : Int) (T : Tensor222) : Tensor222 where
  a000 := s * T.a000
  a001 := s * T.a001
  a010 := s * T.a010
  a011 := s * T.a011
  a100 := s * T.a100
  a101 := s * T.a101
  a110 := s * T.a110
  a111 := s * T.a111

/-- Degree-4 homogeneity of Cayley's hyperdeterminant: `Det(s * T) = s^4 * Det(T)`. -/
theorem hyperdet_scale (s : Int) (T : Tensor222) :
    hyperdet (scaleT s T) = (s * s) * (s * s) * hyperdet T := by
  dsimp [hyperdet, scaleT]
  grind

/-- Mode-1, mode-2, and mode-3 linear actions on `Tensor222`. -/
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

/-- Rank-1 tensor `u ⊗ v ⊗ w`. -/
def rank1 (u0 u1 v0 v1 w0 w1 : Int) : Tensor222 where
  a000 := u0 * v0 * w0
  a001 := u0 * v0 * w1
  a010 := u0 * v1 * w0
  a011 := u0 * v1 * w1
  a100 := u1 * v0 * w0
  a101 := u1 * v0 * w1
  a110 := u1 * v1 * w0
  a111 := u1 * v1 * w1

/-- Entrywise addition of 2x2x2 tensors. -/
def addT (A B : Tensor222) : Tensor222 where
  a000 := A.a000 + B.a000
  a001 := A.a001 + B.a001
  a010 := A.a010 + B.a010
  a011 := A.a011 + B.a011
  a100 := A.a100 + B.a100
  a101 := A.a101 + B.a101
  a110 := A.a110 + B.a110
  a111 := A.a111 + B.a111

/-- Rank-2 tensor `u₁ ⊗ v₁ ⊗ w₁ + u₂ ⊗ v₂ ⊗ w₂`. -/
def rank2 (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) : Tensor222 :=
  addT (rank1 u10 u11 v10 v11 w10 w11) (rank1 u20 u21 v20 v21 w20 w21)

def ghzTensor : Tensor222 := ⟨1, 0, 0, 0, 0, 0, 0, 1⟩
def wTensor : Tensor222 := ⟨0, 1, 1, 0, 1, 0, 0, 0⟩

theorem ghz_hyperdet : hyperdet ghzTensor = 1 := by decide
theorem w_hyperdet : hyperdet wTensor = 0 := by decide

/-- Every rank-2 tensor lies in the `GL₂³` orbit closure of `ghzTensor`. -/
theorem rank2_eq_orbit_ghz
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 =
      applyU u10 u20 u11 u21 (applyV v10 v20 v11 v21 (applyW w10 w20 w11 w21 ghzTensor)) := by
  dsimp [rank2, addT, rank1, applyU, applyV, applyW, ghzTensor]
  congr 1 <;> grind

/-- Exact Cayley hyperdeterminant factorization for ANY rank-2 tensor:
    `Det(u₁⊗v₁⊗w₁ + u₂⊗v₂⊗w₂) = (du * dv * dw)^2`. -/
theorem rank2_hyperdet_formula
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) =
      let du := u10 * u21 - u11 * u20
      let dv := v10 * v21 - v11 * v20
      let dw := w10 * w21 - w11 * w20
      (du * dv * dw) * (du * dv * dw) := by
  rw [rank2_eq_orbit_ghz, hyperdet_gl2_u, hyperdet_gl2_v, hyperdet_gl2_w, ghz_hyperdet]
  grind

/-- Exact three-slice flattening minor identities for ANY rank-2 tensor:
    each 2x2 slice minor factors into the complementary mode determinants times the
    active-mode `0`-coordinate product. -/
theorem rank2_slice_minor_identities
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    let R := rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
    let du := u10 * u21 - u11 * u20
    let dv := v10 * v21 - v11 * v20
    let dw := w10 * w21 - w11 * w20
    (R.a000 * R.a101 - R.a001 * R.a100 = du * dw * (v10 * v20)) ∧
    (R.a000 * R.a110 - R.a010 * R.a100 = du * dv * (w10 * w20)) ∧
    (R.a000 * R.a011 - R.a001 * R.a010 = dv * dw * (u10 * u20)) := by
  dsimp [rank2, addT, rank1]
  refine ⟨by grind, by grind, by grind⟩

/-- W-state `wTensor ∈ V(Det)` admits NO rank-2 decomposition over `ℚ` (for any nonzero clearing `c`). -/
theorem w_tensor_not_rank2_scaled (c : Int) (hc : c ≠ 0)
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int) :
    rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 ≠ scaleT c wTensor := by
  intro hEq
  have hDet : hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) = 0 := by
    rw [hEq, hyperdet_scale, w_hyperdet]
    grind
  rw [rank2_hyperdet_formula] at hDet
  have hProd : (u10 * u21 - u11 * u20) * (v10 * v21 - v11 * v20) * (w10 * w21 - w11 * w20) = 0 := by
    rcases Int.mul_eq_zero.mp hDet with h | h <;> exact h
  have hMinors := rank2_slice_minor_identities u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
  rw [hEq] at hMinors
  dsimp [scaleT, wTensor] at hMinors
  have hc2 : -(c * c) ≠ 0 := by
    have hne := Int.mul_ne_zero hc hc
    omega
  rcases Int.mul_eq_zero.mp hProd with h12 | hw
  · rcases Int.mul_eq_zero.mp h12 with hu | hv
    · have h0 := hMinors.1
      rw [hu] at h0
      grind
    · have h0 := hMinors.2.1
      rw [hv] at h0
      grind
  · have h0 := hMinors.2.2
    rw [hw] at h0
    grind

/-- Cleared border-rank-2 tensor family `T_M = (M*e_0 + e_1)^⊗3 - (M*e_0)^⊗3`.
    Normalized `S_M = T_M / M^2` approaches `wTensor ∈ V(Det)` with `Det(S_M) = 1 / M^2`. -/
def borderTensor (M : Int) : Tensor222 :=
  ⟨0, M * M, M * M, M, M * M, M, M, 1⟩

theorem border_rank2_family_exact (M : Int) :
    rank2 M 1 M 1 M 1 (-M) 0 M 0 M 0 = borderTensor M ∧
    hyperdet (borderTensor M) = (M * M * M) * (M * M * M) := by
  dsimp [rank2, addT, rank1, borderTensor, hyperdet]
  constructor
  · congr 1 <;> grind
  · grind

/-- Universal gauge-independent conditioning blowup for EVERY rank-2 representation of
    `S_M = T_M / M^2`:
    Suppose ANY integer-grid rank-2 decomposition `R = u₁⊗v₁⊗w₁ + u₂⊗v₂⊗w₂` with arbitrary
    positive per-factor denominator product `Q = q_u * q_v * q_w ≥ 1` represents `S_M`,
    i.e., `M^2 * R = Q * T_M`. Then:
    1. `Q ≥ M^2` (grid resolution floor forced by entry `(1,1,1) = 1/M^2`),
    2. `(u10 * v10 * w10)^2 = M^2 * Q^2`, so the gauge-invariant cancelling rank-1 amplitude
       is EXACTLY `|(R_1)_{000}| / Q = M = 1 / sqrt(Det(S_M))` (and `|(R_2)_{000}| / Q = M`),
    3. Every uniform bound `H ≥ max(|u10|, |v10|, |w10|)` on integer factor coordinates satisfies
       `H ≥ M`, forcing at least `log2(2M + 1)` bits per factor weight! -/
theorem border_tensor_universal_height_blowup
    (M Q : Int) (hM : M ≥ 1) (hQ : Q ≥ 1)
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (hRep : scaleT (M * M) (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21) =
            scaleT Q (borderTensor M)) :
    Q ≥ M * M ∧
    (u10 * v10 * w10) * (u10 * v10 * w10) = (M * Q) * (M * Q) ∧
    (u10 * v10 * w10).natAbs = M.natAbs * Q.natAbs ∧
    (∀ H : Nat, u10.natAbs ≤ H → v10.natAbs ≤ H → w10.natAbs ≤ H → H ≥ M.natAbs) := by
  let R := rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
  have hM2pos : M * M > 0 := Int.mul_pos (by omega) (by omega)
  have hM2ne : M * M ≠ 0 := by omega
  have ha000 : R.a000 = 0 := by
    have h0 : M * M * R.a000 = Q * 0 := congrArg Tensor222.a000 hRep
    have h0' : M * M * R.a000 = 0 := by grind
    rcases Int.mul_eq_zero.mp h0' with hm | hr
    · exact absurd hm hM2ne
    · exact hr
  have ha001 : R.a001 = Q := by
    have h0 : M * M * R.a001 = Q * (M * M) := congrArg Tensor222.a001 hRep
    have h1 : (M * M) * (R.a001 - Q) = 0 := by grind
    rcases Int.mul_eq_zero.mp h1 with hm | hr
    · exact absurd hm hM2ne
    · omega
  have ha010 : R.a010 = Q := by
    have h0 : M * M * R.a010 = Q * (M * M) := congrArg Tensor222.a010 hRep
    have h1 : (M * M) * (R.a010 - Q) = 0 := by grind
    rcases Int.mul_eq_zero.mp h1 with hm | hr
    · exact absurd hm hM2ne
    · omega
  have ha100 : R.a100 = Q := by
    have h0 : M * M * R.a100 = Q * (M * M) := congrArg Tensor222.a100 hRep
    have h1 : (M * M) * (R.a100 - Q) = 0 := by grind
    rcases Int.mul_eq_zero.mp h1 with hm | hr
    · exact absurd hm hM2ne
    · omega
  have ha111 : M * M * R.a111 = Q := by
    have h0 : M * M * R.a111 = Q * 1 := congrArg Tensor222.a111 hRep
    grind
  -- Step 1: Q >= M^2 from entry (1,1,1)
  have hQgeM2 : Q ≥ M * M := by
    have hR111pos : R.a111 ≥ 1 := by
      by_cases hle : R.a111 ≤ 0
      · have := Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hM2pos) hle
        omega
      · omega
    have hMul := Int.mul_le_mul_of_nonneg_left hR111pos (Int.le_of_lt hM2pos)
    omega
  -- Step 2: M^2 * (du*dv*dw)^2 = Q^4 from hyperdet
  let du := u10 * u21 - u11 * u20
  let dv := v10 * v21 - v11 * v20
  let dw := w10 * w21 - w11 * w20
  have hDetEq : M * M * ((du * dv * dw) * (du * dv * dw)) = (Q * Q) * (Q * Q) := by
    have h1 := congrArg hyperdet hRep
    rw [hyperdet_scale, hyperdet_scale, (border_rank2_family_exact M).2] at h1
    have hRdet : hyperdet R = (du * dv * dw) * (du * dv * dw) :=
      rank2_hyperdet_formula u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
    change (M * M * (M * M)) * ((M * M) * (M * M)) * hyperdet R =
        (Q * Q) * (Q * Q) * ((M * M * M) * (M * M * M)) at h1
    rw [hRdet] at h1
    have hM6ne : (M * M * M) * (M * M * M) ≠ 0 := by
      have hMne : M ≠ 0 := by omega
      have hM3ne : M * M * M ≠ 0 := Int.mul_ne_zero (Int.mul_ne_zero hMne hMne) hMne
      exact Int.mul_ne_zero hM3ne hM3ne
    have hDiff : ((M * M * M) * (M * M * M)) *
        (M * M * ((du * dv * dw) * (du * dv * dw)) - (Q * Q) * (Q * Q)) = 0 := by
      grind
    rcases Int.mul_eq_zero.mp hDiff with hm | hr
    · exact absurd hm hM6ne
    · omega
  -- Step 3: Three flattening minors give (du*dv*dw)^2 * (u10*u20*v10*v20*w10*w20) = -Q^6
  have hMinors := rank2_slice_minor_identities u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
  have hm1 : du * dw * (v10 * v20) = -(Q * Q) := by
    have := hMinors.1
    change R.a000 * R.a101 - R.a001 * R.a100 = du * dw * (v10 * v20) at this
    rw [ha000, ha001, ha100] at this
    grind
  have hm2 : du * dv * (w10 * w20) = -(Q * Q) := by
    have := hMinors.2.1
    change R.a000 * R.a110 - R.a010 * R.a100 = du * dv * (w10 * w20) at this
    rw [ha000, ha010, ha100] at this
    grind
  have hm3 : dv * dw * (u10 * u20) = -(Q * Q) := by
    have := hMinors.2.2
    change R.a000 * R.a011 - R.a001 * R.a010 = dv * dw * (u10 * u20) at this
    rw [ha000, ha001, ha010] at this
    grind
  -- Step 4: Multiply the three minors and substitute M^2*(du*dv*dw)^2 = Q^4
  have hProdMinors :
      ((du * dv * dw) * (du * dv * dw)) * (u10 * u20 * v10 * v20 * w10 * w20) =
      -((Q * Q) * (Q * Q) * (Q * Q)) := by
    have hL : ((du * dv * dw) * (du * dv * dw)) * (u10 * u20 * v10 * v20 * w10 * w20) =
        (du * dw * (v10 * v20)) * (du * dv * (w10 * w20)) * (dv * dw * (u10 * u20)) := by
      grind
    rw [hL, hm1, hm2, hm3]
    grind
  have hCancelQ4 : u10 * u20 * v10 * v20 * w10 * w20 = -(M * M * (Q * Q)) := by
    have hQne : Q ≠ 0 := by omega
    have hQ4ne : (Q * Q) * (Q * Q) ≠ 0 :=
      Int.mul_ne_zero (Int.mul_ne_zero hQne hQne) (Int.mul_ne_zero hQne hQne)
    have hScaled : ((Q * Q) * (Q * Q)) * (u10 * u20 * v10 * v20 * w10 * w20 + M * M * (Q * Q)) = 0 := by
      have hMulM2 : (M * M * ((du * dv * dw) * (du * dv * dw))) * (u10 * u20 * v10 * v20 * w10 * w20) =
          -(M * M * ((Q * Q) * (Q * Q) * (Q * Q))) := by
        have h1 := congrArg (fun x => M * M * x) hProdMinors
        rw [Int.mul_assoc]
        simpa [Int.mul_neg] using h1
      rw [hDetEq] at hMulM2
      have hRhs : -(M * M * ((Q * Q) * (Q * Q) * (Q * Q))) =
          -(((Q * Q) * (Q * Q)) * (M * M * (Q * Q))) := by
        clear hRep hMinors hm1 hm2 hm3 hDetEq hProdMinors hMulM2 ha000 ha001 ha010 ha100 ha111
        grind
      rw [hRhs] at hMulM2
      rw [Int.mul_add, hMulM2]
      omega
    rcases Int.mul_eq_zero.mp hScaled with hq4 | hr
    · exact absurd hq4 hQ4ne
    · omega
  -- Step 5: Exact cancellation at a000 = 0 gives (u10*v10*w10)^2 = (M*Q)^2
  have hSumZero : u10 * v10 * w10 + u20 * v20 * w20 = 0 := by
    simpa [R, rank2, addT, rank1] using ha000
  have hSqEq : (u10 * v10 * w10) * (u10 * v10 * w10) = (M * Q) * (M * Q) := by
    have hNeg : u20 * v20 * w20 = -(u10 * v10 * w10) := by omega
    have hProd : u10 * u20 * v10 * v20 * w10 * w20 = (u10 * v10 * w10) * (u20 * v20 * w20) := by
      clear hRep hMinors hm1 hm2 hm3 hDetEq hProdMinors hCancelQ4 hSumZero hNeg ha000 ha001 ha010 ha100 ha111
      grind
    rw [hProd, hNeg, Int.mul_neg] at hCancelQ4
    have hEq2 : (M * Q) * (M * Q) = M * M * (Q * Q) := by
      clear hRep hMinors hm1 hm2 hm3 hDetEq hProdMinors hCancelQ4 hSumZero hNeg hProd ha000 ha001 ha010 ha100 ha111
      grind
    omega
  have hAbsEq : (u10 * v10 * w10).natAbs = M.natAbs * Q.natAbs := by
    have hNatSq : (u10 * v10 * w10).natAbs * (u10 * v10 * w10).natAbs =
        (M * Q).natAbs * (M * Q).natAbs := by
      have h1 := congrArg Int.natAbs hSqEq
      simpa [Int.natAbs_mul] using h1
    have hEqNat := nat_le_of_sq_eq (u10 * v10 * w10).natAbs (M * Q).natAbs hNatSq
    rw [hEqNat, Int.natAbs_mul]
  refine ⟨hQgeM2, hSqEq, hAbsEq, ?_⟩
  intro H hu hv hw
  have hQNat : Q.natAbs ≥ M.natAbs * M.natAbs := by
    have : (M * M).natAbs = M.natAbs * M.natAbs := Int.natAbs_mul M M
    omega
  have hProdGe : M.natAbs * M.natAbs * M.natAbs ≤ u10.natAbs * v10.natAbs * w10.natAbs := by
    have h1 : M.natAbs * (M.natAbs * M.natAbs) ≤ M.natAbs * Q.natAbs :=
      Nat.mul_le_mul_left M.natAbs hQNat
    have h2 : (u10 * v10 * w10).natAbs = u10.natAbs * v10.natAbs * w10.natAbs := by
      rw [Int.natAbs_mul, Int.natAbs_mul]
    rw [← h2, hAbsEq]
    simpa [Nat.mul_assoc] using h1
  have hProdLe : u10.natAbs * v10.natAbs * w10.natAbs ≤ H * H * H :=
    nat_cube_le_of_le u10.natAbs v10.natAbs w10.natAbs H hu hv hw
  exact nat_le_of_cube_le M.natAbs H (Nat.le_trans hProdGe hProdLe)

/-! ## 4. Explicit (Z, B) Tube Bounds & Well-Conditioned Orthogonal Control -/

/-- Matrix entry-norm bound predicate `||A||_max ≤ R`. -/
def matBounded (A : Mat22) (R : Nat) : Prop :=
  A.a.natAbs ≤ R ∧ A.b.natAbs ≤ R ∧ A.c.natAbs ≤ R ∧ A.d.natAbs ≤ R

/-- Helper bound on `||adj(A) b||_inf` when `||A||_max ≤ R` and `||b||_inf ≤ Rb`. -/
theorem adj_mulVec_inf_bound (A : Mat22) (b : Int × Int) (R Rb : Nat)
    (hA : matBounded A R) (hb : vecInf b ≤ Rb) :
    vecInf (mulVec22 (adj22 A) b) ≤ 2 * R * Rb := by
  rcases hA with ⟨ha, hbA, hc, hd⟩
  have hb1 : b.1.natAbs ≤ Rb := Nat.le_trans (Nat.le_max_left _ _) hb
  have hb2 : b.2.natAbs ≤ Rb := Nat.le_trans (Nat.le_max_right _ _) hb
  have hTwo : 2 * R * Rb = R * Rb + R * Rb := by grind
  have hRow1 : (A.d * b.1 + (-A.b) * b.2).natAbs ≤ 2 * R * Rb := by
    have t1 : (A.d * b.1).natAbs ≤ R * Rb := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul hd hb1
    have t2 : ((-A.b) * b.2).natAbs ≤ R * Rb := by
      rw [Int.natAbs_mul, Int.natAbs_neg]; exact Nat.mul_le_mul hbA hb2
    have htri := Int.natAbs_add_le (A.d * b.1) ((-A.b) * b.2)
    omega
  have hRow2 : ((-A.c) * b.1 + A.a * b.2).natAbs ≤ 2 * R * Rb := by
    have t1 : ((-A.c) * b.1).natAbs ≤ R * Rb := by
      rw [Int.natAbs_mul, Int.natAbs_neg]; exact Nat.mul_le_mul hc hb1
    have t2 : (A.a * b.2).natAbs ≤ R * Rb := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul ha hb2
    have htri := Int.natAbs_add_le ((-A.c) * b.1) (A.a * b.2)
    omega
  dsimp [vecInf, mulVec22, adj22]
  exact Nat.max_le.mpr ⟨hRow1, hRow2⟩

/-- Explicit `(Z, B)` tube bound for 2x2 matrices / restricted Jacobians:
    Outside the singular tube `{|det(A)| < delta}` (with `||A||_max ≤ R`, `||b||_inf ≤ Rb`),
    every cleared solution `A x = q * b` (`q ≥ 1`) obeys the uniform height cap
      `delta * ||x||_inf ≤ 2 * q * R * Rb`. -/
theorem mat22_outside_tube_height_bound (A : Mat22) (x b : Int × Int) (q : Int)
    (R Rb delta : Nat)
    (hA : matBounded A R) (hb : vecInf b ≤ Rb)
    (hOutside : (det22 A).natAbs ≥ delta)
    (hSol : mulVec22 A x = scaleVec2 q b) :
    delta * vecInf x ≤ 2 * q.natAbs * R * Rb := by
  have hExact := mat22_solution_height_exact A x b q hSol
  have hAdj := adj_mulVec_inf_bound A b R Rb hA hb
  have h1 : delta * vecInf x ≤ (det22 A).natAbs * vecInf x :=
    Nat.mul_le_mul_right (vecInf x) hOutside
  have h2 : q.natAbs * vecInf (mulVec22 (adj22 A) b) ≤ q.natAbs * (2 * R * Rb) :=
    Nat.mul_le_mul_left q.natAbs hAdj
  rw [hExact] at h1
  have h3 := Nat.le_trans h1 h2
  have hRearr : q.natAbs * (2 * R * Rb) = 2 * q.natAbs * R * Rb := by grind
  omega

/-- Explicit uniform quantization-bit ceiling outside the singular tube `{|det(A)| < delta}`:
    For any `A` outside `{|det| < delta}` (`||A||_max ≤ R`), target `b` (`||b||_inf ≤ Rb`),
    cleared solution `A w = q * b`, and quantized weights `w_hat` on a `b_bits`-bit grid
    whose per-coordinate rounding error satisfies `(2^b_bits - 1) * |w_hat_i - w_i| ≤ ||w||_inf`,
    the output perturbation `(A (w_hat - w))_i` satisfies:
      `delta * (2^b_bits - 1) * |(A w_hat - q b)_i| ≤ 4 * q * R^2 * Rb`.
    Hence any precision `b_bits` with `delta * mu * (2^b_bits - 1) > 4 * R^2 * Rb` preserves
    every strict margin `>= mu` uniformly outside the tube! -/
theorem mat22_outside_tube_precision_ceiling
    (A : Mat22) (w what b : Int × Int) (q : Int) (R Rb delta b_bits : Nat)
    (hA : matBounded A R) (hb : vecInf b ≤ Rb)
    (hOutside : (det22 A).natAbs ≥ delta)
    (hSol : mulVec22 A w = scaleVec2 q b)
    (hQuant1 : (2 ^ b_bits - 1) * (what.1 - w.1).natAbs ≤ vecInf w)
    (hQuant2 : (2 ^ b_bits - 1) * (what.2 - w.2).natAbs ≤ vecInf w) :
    delta * (2 ^ b_bits - 1) *
      vecInf ((mulVec22 A what).1 - (scaleVec2 q b).1, (mulVec22 A what).2 - (scaleVec2 q b).2) ≤
      4 * q.natAbs * R * R * Rb := by
  have hHeight := mat22_outside_tube_height_bound A w b q R Rb delta hA hb hOutside hSol
  rcases hA with ⟨ha, hbA, hc, hd⟩
  have hTwoRW : 2 * R * vecInf w = R * vecInf w + R * vecInf w := by grind
  have hRow1Eq : (mulVec22 A what).1 - (scaleVec2 q b).1 =
      A.a * (what.1 - w.1) + A.b * (what.2 - w.2) := by
    have h1 : (mulVec22 A w).1 = (scaleVec2 q b).1 := congrArg Prod.fst hSol
    dsimp [mulVec22, scaleVec2] at h1 ⊢
    grind
  have hRow2Eq : (mulVec22 A what).2 - (scaleVec2 q b).2 =
      A.c * (what.1 - w.1) + A.d * (what.2 - w.2) := by
    have h2 : (mulVec22 A w).2 = (scaleVec2 q b).2 := congrArg Prod.snd hSol
    dsimp [mulVec22, scaleVec2] at h2 ⊢
    grind
  have hErr1 : (2 ^ b_bits - 1) * ((mulVec22 A what).1 - (scaleVec2 q b).1).natAbs ≤
      2 * R * vecInf w := by
    rw [hRow1Eq]
    have htri := Int.natAbs_add_le (A.a * (what.1 - w.1)) (A.b * (what.2 - w.2))
    have t1 : (2 ^ b_bits - 1) * (A.a * (what.1 - w.1)).natAbs ≤ R * vecInf w := by
      rw [Int.natAbs_mul]
      have : (2 ^ b_bits - 1) * (A.a.natAbs * (what.1 - w.1).natAbs) =
          A.a.natAbs * ((2 ^ b_bits - 1) * (what.1 - w.1).natAbs) := by grind
      rw [this]
      exact Nat.mul_le_mul ha hQuant1
    have t2 : (2 ^ b_bits - 1) * (A.b * (what.2 - w.2)).natAbs ≤ R * vecInf w := by
      rw [Int.natAbs_mul]
      have : (2 ^ b_bits - 1) * (A.b.natAbs * (what.2 - w.2).natAbs) =
          A.b.natAbs * ((2 ^ b_bits - 1) * (what.2 - w.2).natAbs) := by grind
      rw [this]
      exact Nat.mul_le_mul hbA hQuant2
    have hMulTri := Nat.mul_le_mul_left (2 ^ b_bits - 1) htri
    rw [Nat.mul_add] at hMulTri
    omega
  have hErr2 : (2 ^ b_bits - 1) * ((mulVec22 A what).2 - (scaleVec2 q b).2).natAbs ≤
      2 * R * vecInf w := by
    rw [hRow2Eq]
    have htri := Int.natAbs_add_le (A.c * (what.1 - w.1)) (A.d * (what.2 - w.2))
    have t1 : (2 ^ b_bits - 1) * (A.c * (what.1 - w.1)).natAbs ≤ R * vecInf w := by
      rw [Int.natAbs_mul]
      have : (2 ^ b_bits - 1) * (A.c.natAbs * (what.1 - w.1).natAbs) =
          A.c.natAbs * ((2 ^ b_bits - 1) * (what.1 - w.1).natAbs) := by grind
      rw [this]
      exact Nat.mul_le_mul hc hQuant1
    have t2 : (2 ^ b_bits - 1) * (A.d * (what.2 - w.2)).natAbs ≤ R * vecInf w := by
      rw [Int.natAbs_mul]
      have : (2 ^ b_bits - 1) * (A.d.natAbs * (what.2 - w.2).natAbs) =
          A.d.natAbs * ((2 ^ b_bits - 1) * (what.2 - w.2).natAbs) := by grind
      rw [this]
      exact Nat.mul_le_mul hd hQuant2
    have hMulTri := Nat.mul_le_mul_left (2 ^ b_bits - 1) htri
    rw [Nat.mul_add] at hMulTri
    omega
  have hMaxErr : (2 ^ b_bits - 1) *
      vecInf ((mulVec22 A what).1 - (scaleVec2 q b).1, (mulVec22 A what).2 - (scaleVec2 q b).2) ≤
      2 * R * vecInf w := by
    dsimp [vecInf]
    rw [max_mul_left]
    exact Nat.max_le.mpr ⟨hErr1, hErr2⟩
  have hStep1 : delta * ((2 ^ b_bits - 1) *
      vecInf ((mulVec22 A what).1 - (scaleVec2 q b).1, (mulVec22 A what).2 - (scaleVec2 q b).2)) ≤
      delta * (2 * R * vecInf w) := Nat.mul_le_mul_left delta hMaxErr
  have hStep2 : delta * (2 * R * vecInf w) = 2 * R * (delta * vecInf w) := by grind
  have hStep3 : 2 * R * (delta * vecInf w) ≤ 2 * R * (2 * q.natAbs * R * Rb) :=
    Nat.mul_le_mul_left (2 * R) hHeight
  have hStep4 : 2 * R * (2 * q.natAbs * R * Rb) = 4 * q.natAbs * R * R * Rb := by grind
  rw [Nat.mul_assoc]
  omega

/-- Explicit CGC-01 protected-repair L2^2 tube bound outside `{|det(J|_K)| < delta}`:
    `delta^2 * ||z||_2^2 ≤ 8 * q^2 * R^2 * Re^2`, uniformly capping the Newton quadratic remainder. -/
theorem cgc_outside_tube_repair_l2_bound
    (J : Mat22) (z e : Int × Int) (q : Int) (R Re delta : Nat)
    (hJ : matBounded J R) (he : vecInf e ≤ Re)
    (hOutside : (det22 J).natAbs ≥ delta)
    (hSol : mulVec22 J z = scaleVec2 (-q) e) :
    (delta * delta) * (z.1.natAbs * z.1.natAbs + z.2.natAbs * z.2.natAbs) ≤
      8 * (q.natAbs * q.natAbs) * (R * R) * (Re * Re) := by
  have hL2 := cgc_repair_l2_sq_exact J z e q hSol
  have hAdj := adj_mulVec_inf_bound J e R Re hJ he
  let r := mulVec22 (adj22 J) e
  have hr1 : r.1.natAbs ≤ 2 * R * Re := Nat.le_trans (Nat.le_max_left _ _) hAdj
  have hr2 : r.2.natAbs ≤ 2 * R * Re := Nat.le_trans (Nat.le_max_right _ _) hAdj
  have hSqNat : ((det22 J).natAbs * (det22 J).natAbs) * (z.1.natAbs * z.1.natAbs + z.2.natAbs * z.2.natAbs) =
      (q.natAbs * q.natAbs) * (r.1.natAbs * r.1.natAbs + r.2.natAbs * r.2.natAbs) := by
    have h1 := congrArg Int.natAbs hL2
    have hzNat : (vecL2Sq z).natAbs = z.1.natAbs * z.1.natAbs + z.2.natAbs * z.2.natAbs := by
      dsimp [vecL2Sq]
      have a : z.1 * z.1 = ((z.1.natAbs * z.1.natAbs : Nat) : Int) := by
        have hnn := int_sq_nonneg z.1
        have ha : (z.1 * z.1).natAbs = z.1.natAbs * z.1.natAbs := Int.natAbs_mul z.1 z.1
        omega
      have b : z.2 * z.2 = ((z.2.natAbs * z.2.natAbs : Nat) : Int) := by
        have hnn := int_sq_nonneg z.2
        have hb : (z.2 * z.2).natAbs = z.2.natAbs * z.2.natAbs := Int.natAbs_mul z.2 z.2
        omega
      rw [a, b]
      omega
    have hrNat : (vecL2Sq r).natAbs = r.1.natAbs * r.1.natAbs + r.2.natAbs * r.2.natAbs := by
      dsimp [vecL2Sq]
      have a : r.1 * r.1 = ((r.1.natAbs * r.1.natAbs : Nat) : Int) := by
        have hnn := int_sq_nonneg r.1
        have ha : (r.1 * r.1).natAbs = r.1.natAbs * r.1.natAbs := Int.natAbs_mul r.1 r.1
        omega
      have b : r.2 * r.2 = ((r.2.natAbs * r.2.natAbs : Nat) : Int) := by
        have hnn := int_sq_nonneg r.2
        have hb : (r.2 * r.2).natAbs = r.2.natAbs * r.2.natAbs := Int.natAbs_mul r.2 r.2
        omega
      rw [a, b]
      omega
    rw [Int.natAbs_mul, Int.natAbs_mul, Int.natAbs_mul, Int.natAbs_mul, hzNat] at h1
    change ((det22 J).natAbs * (det22 J).natAbs) * (z.1.natAbs * z.1.natAbs + z.2.natAbs * z.2.natAbs) =
        (q.natAbs * q.natAbs) * (vecL2Sq r).natAbs at h1
    rw [hrNat] at h1
    exact h1
  have hDet2 : delta * delta ≤ (det22 J).natAbs * (det22 J).natAbs :=
    Nat.mul_le_mul hOutside hOutside
  have hRsum : r.1.natAbs * r.1.natAbs + r.2.natAbs * r.2.natAbs ≤
      8 * (R * R) * (Re * Re) := by
    have s1 : r.1.natAbs * r.1.natAbs ≤ (2 * R * Re) * (2 * R * Re) := Nat.mul_le_mul hr1 hr1
    have s2 : r.2.natAbs * r.2.natAbs ≤ (2 * R * Re) * (2 * R * Re) := Nat.mul_le_mul hr2 hr2
    have hEq : (2 * R * Re) * (2 * R * Re) + (2 * R * Re) * (2 * R * Re) =
        8 * (R * R) * (Re * Re) := by grind
    omega
  have h1 := Nat.mul_le_mul_right (z.1.natAbs * z.1.natAbs + z.2.natAbs * z.2.natAbs) hDet2
  rw [hSqNat] at h1
  have h2 := Nat.mul_le_mul_left (q.natAbs * q.natAbs) hRsum
  have hRearr : (q.natAbs * q.natAbs) * (8 * (R * R) * (Re * Re)) =
      8 * (q.natAbs * q.natAbs) * (R * R) * (Re * Re) := by grind
  omega

/-- Explicit mode-3 Vandermonde tensor tube bound:
    For any rank-2 tensor `T = u₁⊗v₁⊗w₁ + u₂⊗v₂⊗w₂` with `|T_{ijk}| ≤ R` and mode-3
    directions bounded by `|w_{rj}| ≤ Bw`, outside `{|dw| < delta_w}` every summand slice
    entry obeys `delta_w * |u1_0 * v1_0| ≤ 2 * Bw * R`. -/
theorem tensor_outside_tube_summand_bound
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (R Bw delta_w : Nat)
    (hT0 : (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21).a000.natAbs ≤ R)
    (hT1 : (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21).a001.natAbs ≤ R)
    (hw20 : w20.natAbs ≤ Bw) (hw21 : w21.natAbs ≤ Bw)
    (hOutside : (w10 * w21 - w11 * w20).natAbs ≥ delta_w) :
    delta_w * (u10 * v10).natAbs ≤ 2 * Bw * R := by
  let T := rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21
  let dw := w10 * w21 - w11 * w20
  have hId : dw * (u10 * v10) = w21 * T.a000 + (-w20) * T.a001 := by
    dsimp [dw, T, rank2, addT, rank1]
    grind
  have hTwo : 2 * Bw * R = Bw * R + Bw * R := by grind
  have hAbs : dw.natAbs * (u10 * v10).natAbs ≤ 2 * Bw * R := by
    rw [← Int.natAbs_mul, hId]
    have htri := Int.natAbs_add_le (w21 * T.a000) ((-w20) * T.a001)
    have t1 : (w21 * T.a000).natAbs ≤ Bw * R := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul hw21 hT0
    have t2 : ((-w20) * T.a001).natAbs ≤ Bw * R := by
      rw [Int.natAbs_mul, Int.natAbs_neg]; exact Nat.mul_le_mul hw20 hT1
    omega
  exact Nat.le_trans (Nat.mul_le_mul_right _ hOutside) hAbs

/-- Hyperdeterminant tube lower bound on each mode determinant:
    If `|u_{rj}|, |v_{rj}| ≤ Bf` and `|Det(T)| ≥ delta` for a rank-2 tensor `T`, then
      `16 * Bf^8 * dw^2 ≥ delta`,
    confirming that staying outside `{|Det(T)| < delta}` keeps every mode determinant
    uniformly bounded away from zero! -/
theorem tensor_hyperdet_tube_separates_mode_det
    (u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21 : Int)
    (Bf delta : Nat)
    (hu10 : u10.natAbs ≤ Bf) (hu11 : u11.natAbs ≤ Bf)
    (hu20 : u20.natAbs ≤ Bf) (hu21 : u21.natAbs ≤ Bf)
    (hv10 : v10.natAbs ≤ Bf) (hv11 : v11.natAbs ≤ Bf)
    (hv20 : v20.natAbs ≤ Bf) (hv21 : v21.natAbs ≤ Bf)
    (hOutside : (hyperdet (rank2 u10 u11 v10 v11 w10 w11 u20 u21 v20 v21 w20 w21)).natAbs ≥ delta) :
    let dw := (w10 * w21 - w11 * w20).natAbs
    16 * (Bf * Bf * Bf * Bf) * (Bf * Bf * Bf * Bf) * (dw * dw) ≥ delta := by
  dsimp only
  rw [rank2_hyperdet_formula] at hOutside
  let du := u10 * u21 - u11 * u20
  let dv := v10 * v21 - v11 * v20
  let dw := w10 * w21 - w11 * w20
  have hTwoBf : 2 * Bf * Bf = Bf * Bf + Bf * Bf := by grind
  have hdu : du.natAbs ≤ 2 * Bf * Bf := by
    have htri := Int.natAbs_add_le (u10 * u21) (-(u11 * u20))
    have hsub : du = u10 * u21 + -(u11 * u20) := by dsimp [du]; omega
    rw [hsub]
    have t1 : (u10 * u21).natAbs ≤ Bf * Bf := by rw [Int.natAbs_mul]; exact Nat.mul_le_mul hu10 hu21
    have t2 : (-(u11 * u20)).natAbs ≤ Bf * Bf := by
      rw [Int.natAbs_neg, Int.natAbs_mul]; exact Nat.mul_le_mul hu11 hu20
    omega
  have hdv : dv.natAbs ≤ 2 * Bf * Bf := by
    have htri := Int.natAbs_add_le (v10 * v21) (-(v11 * v20))
    have hsub : dv = v10 * v21 + -(v11 * v20) := by dsimp [dv]; omega
    rw [hsub]
    have t1 : (v10 * v21).natAbs ≤ Bf * Bf := by rw [Int.natAbs_mul]; exact Nat.mul_le_mul hv10 hv21
    have t2 : (-(v11 * v20)).natAbs ≤ Bf * Bf := by
      rw [Int.natAbs_neg, Int.natAbs_mul]; exact Nat.mul_le_mul hv11 hv20
    omega
  have hProd : (du * dv * dw).natAbs ≤ (4 * (Bf * Bf * Bf * Bf)) * dw.natAbs := by
    rw [Int.natAbs_mul, Int.natAbs_mul]
    have h1 : du.natAbs * dv.natAbs ≤ (2 * Bf * Bf) * (2 * Bf * Bf) := Nat.mul_le_mul hdu hdv
    have h2 : (2 * Bf * Bf) * (2 * Bf * Bf) = 4 * (Bf * Bf * Bf * Bf) := by grind
    rw [h2] at h1
    exact Nat.mul_le_mul_right dw.natAbs h1
  have hSq : ((du * dv * dw) * (du * dv * dw)).natAbs ≤
      16 * (Bf * Bf * Bf * Bf) * (Bf * Bf * Bf * Bf) * (dw.natAbs * dw.natAbs) := by
    rw [Int.natAbs_mul]
    have h1 := Nat.mul_le_mul hProd hProd
    have h2 : ((4 * (Bf * Bf * Bf * Bf)) * dw.natAbs) * ((4 * (Bf * Bf * Bf * Bf)) * dw.natAbs) =
        16 * (Bf * Bf * Bf * Bf) * (Bf * Bf * Bf * Bf) * (dw.natAbs * dw.natAbs) := by grind
    omega
  exact Nat.le_trans hOutside hSq

/-- Directed `(Z_delta, B(delta))` tube-candidate monotonicity:
    shrinking the excluded exceptional tube (`delta2 ≤ delta1`) enlarges the covered domain
    and monotonically raises the uniform cap (`B(delta1) ≤ B(delta2)`). -/
theorem tube_candidate_monotone {X : Type} (dist : X → Nat) (H : X → Nat)
    (delta1 delta2 B1 B2 : Nat)
    (hDelta : delta2 ≤ delta1) (hB : B1 ≤ B2)
    (hBound : ∀ x, dist x ≥ delta2 → H x ≤ B1) :
    ∀ x, dist x ≥ delta1 → H x ≤ B2 := by
  intro x hx
  exact Nat.le_trans (hBound x (Nat.le_trans hDelta hx)) hB

/-- Well-conditioned orthogonal negative control (`I_n`, `det = 1`, maximally far from `V(det)`):
    For EVERY dimension `n ≥ 1` and EVERY binary labeling `labels : Fin n → Bool`
    (`2^n` distinct assignments = `n` full bits of stored information!), the 1-bit weight vector
    `w(i) ∈ {-1, +1}` (represented on the `b = 1` symmetric grid `gridCoord 1 k`)
    achieves exact unit margin `(+1)` on EVERY item `i : Fin n`, with zero bit-precision growth! -/
theorem orthogonal_control_1bit_all_labels (n : Nat) (labels : Fin n → Bool) :
    ∃ k : Fin n → Nat,
      (∀ i : Fin n, k i ≤ 2 ^ 1 - 1) ∧
      (∀ i : Fin n,
        let w_i : Int := gridCoord 1 (k i)
        let y_i : Int := if labels i then 1 else -1
        y_i * w_i = 1) := by
  refine ⟨fun i => if labels i then 1 else 0, ?_, ?_⟩
  · intro i
    dsimp only
    cases labels i <;> decide
  · intro i
    dsimp only [gridCoord]
    cases labels i <;> decide

/-- Direct Precision-Conditioning Separation Summary Theorem:
    1. Approaching `V(det)` at fixed capacity `d = 2` (2 bits of labels) defeats EVERY
       constant precision bit cap `B : Nat` (there exists `M` where no `b ≤ B` symmetric
       quantizer separates the 2 items on `A_M`).
    2. Scaling well-conditioned orthogonal capacity `n` away from `V(det)` achieves
       arbitrarily large stored information `n` bits at constant precision `b = 1` bit/weight. -/
theorem precision_conditioning_separation :
    (∀ B : Nat, ∃ M : Nat, M ≥ 1 ∧
      ∀ b k1 k2 : Nat, b ≥ 1 → b ≤ B → k1 ≤ 2 ^ b - 1 → k2 ≤ 2 ^ b - 1 →
        ¬ ((gridCoord b k1 + gridCoord b k2 < 0) ∧
           ((M : Int) * (gridCoord b k1 + gridCoord b k2) + gridCoord b k2 > 0))) ∧
    (∀ n : Nat, ∀ labels : Fin n → Bool,
      ∃ k : Fin n → Nat, (∀ i, k i ≤ 1) ∧
        ∀ i, (if labels i then (1 : Int) else -1) * gridCoord 1 (k i) = 1) := by
  constructor
  · intro B
    refine ⟨2 ^ B, Nat.one_le_two_pow, ?_⟩
    intro b k1 k2 hb hle hk1 hk2 ⟨h1, h2⟩
    have hBound := borderMat_quant_bits_lower_bound (2 ^ B) b k1 k2 Nat.one_le_two_pow hb hk1 hk2 h1 h2
    have hPow : 2 ^ b ≤ 2 ^ B := Nat.pow_le_pow_right (by omega) hle
    omega
  · intro n labels
    simpa using orthogonal_control_1bit_all_labels n labels

end CGC02
