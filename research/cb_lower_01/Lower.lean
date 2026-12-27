import Std

/-! CB-LOWER-01. No external dependencies. Distances and weights use
common integer units. In each theorem the auxiliary context is fixed. -/
namespace CBLower

structure Family (X Y : Type) (m : Nat) where
  behavior : Fin m → X → Y
  verify : Fin m → X → Y → Bool
  exact : ∀ i x y, verify i x y = true ↔ y = behavior i x

variable {m n : Nat} {X Y T Z : Type}

/-- Remove the image of the last index and close the resulting gap. -/
theorem count (f : Fin m → Fin n) (inj : Function.Injective f) : m ≤ n := by
  induction m generalizing n with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    cases n with
    | zero => exact Fin.elim0 (f 0)
    | succ n =>
      let p := f (Fin.last m)
      have avoid (i : Fin m) : f i.castSucc ≠ p := by
        intro h
        have := inj h
        have hval : i.val = m := congrArg (fun t : Fin (m + 1) => t.val) this
        omega
      let g : Fin m → Fin n := fun i =>
        ⟨if (f i.castSucc).val < p.val then (f i.castSucc).val
         else (f i.castSucc).val - 1, by
           have := avoid i
           split <;> omega⟩
      apply Nat.succ_le_succ
      apply ih g
      intro i j eq
      have hi := avoid i
      have hj := avoid j
      have he := congrArg Fin.val eq
      dsimp only [g] at he
      have h : f i.castSucc = f j.castSucc := by
        split at he <;> split at he <;> omega
      have := inj h
      exact Fin.ext (congrArg (fun t : Fin (m + 1) => t.val) this)

/-- The integer ceiling of log₂ m, with the empty family assigned zero. -/
def bits (m : Nat) : Nat := if m ≤ 1 then 0 else (m - 1).log2 + 1

theorem bits_le {b : Nat} (h : m ≤ 2 ^ b) : bits m ≤ b := by
  unfold bits
  split
  · omega
  · exact (Nat.log2_lt (n := m - 1) (by omega)).mpr (by omega)

/-- Centers need not be members of the target class. -/
def Covers (fits : T → Z → Prop) (target : Fin m → T) (centers : Fin n → Z) :=
  ∀ i, ∃ j, fits (target i) (centers j)

theorem packing_le_cover (fits : T → Z → Prop) (target : Fin m → T)
    (centers : Fin n → Z) (cover : Covers fits target centers)
    (unique : ∀ i j z, fits (target i) z → fits (target j) z → i = j) :
    m ≤ n := by
  let pick := fun i => Classical.choose (cover i)
  have ok : ∀ i, fits (target i) (centers (pick i)) :=
    fun i => Classical.choose_spec (cover i)
  apply count pick
  intro i j h
  exact unique i j _ (ok i) (h.symm ▸ ok j : fits (target j) (centers (pick i)))

/-- This two-leg inequality is all the metric proof uses. -/
theorem metric_cover (d : T → T → Nat) (e : Nat) (target : Fin m → T)
    (centers : Fin n → T) (tri : ∀ f g h, d f g ≤ d f h + d g h)
    (sep : ∀ i j, i ≠ j → 2 * e < d (target i) (target j))
    (cover : Covers (fun f h => d f h ≤ e) target centers) : m ≤ n := by
  apply packing_le_cover _ _ _ cover
  intro i j h hi hj
  by_cases eq : i = j
  · exact eq
  · have := sep i j eq
    have := tri (target i) (target j) h
    omega

theorem representation {b : Nat} (family : Family X Y m)
    (d : (X → Y) → (X → Y) → Nat) (e : Nat) (decode : Fin (2 ^ b) → X → Y)
    (tri : ∀ f g h, d f g ≤ d f h + d g h)
    (sep : ∀ i j, i ≠ j → 2 * e < d (family.behavior i) (family.behavior j))
    (cover : Covers (fun f h => d f h ≤ e) family.behavior decode) :
    bits m ≤ b :=
  bits_le (metric_cover d e _ _ tri sep cover)

/-- Pack two bounded alphabets without assuming independence. -/
def join (i : Fin m) (j : Fin n) : Fin (m * n) :=
  ⟨i.val * n + j.val, by
    have h := Nat.mul_le_mul_right n i.isLt
    rw [Nat.succ_mul] at h
    omega⟩

theorem join_inj {i k : Fin m} {j l : Fin n} (eq : join i j = join k l) :
    i = k ∧ j = l := by
  have h : i.val * n + j.val = k.val * n + l.val := congrArg Fin.val eq
  have v := congrArg (· % n) h
  dsimp only at v
  rw [Nat.mul_add_mod_of_lt j.isLt, Nat.mul_add_mod_of_lt l.isLt] at v
  have w : i.val * n = k.val * n := by omega
  exact ⟨Fin.ext (Nat.eq_of_mul_eq_mul_right (by omega) w), Fin.ext v⟩

/-- Physical charges are distinct from the information alphabet.
Only the first three fields encode the persistent configuration here. -/
structure Budget where
  modelBits : Nat
  codeBits : Nat
  externalBits : Nat
  residentBits : Nat
  activeBits : Nat
  switchBits : Nat
  peakBitsPerSlot : Nat
  teacherCalls : Nat
  toolCalls : Nat
  evidenceBits : Nat
  buildWork : Nat
  trainingWork : Nat
  inferenceWork : Nat
  verificationWork : Nat

/-- A closed system has no additional informative input. This proof
does not charge a copy, extra inference, or a switch as new information. -/
theorem closed_storage (b : Budget)
    (model : Fin m → Fin (2 ^ b.modelBits))
    (code : Fin m → Fin (2 ^ b.codeBits))
    (bank : Fin m → Fin (2 ^ b.externalBits))
    (distinguish : ∀ i j, model i = model j → code i = code j → bank i = bank j → i = j) :
    bits m ≤ b.modelBits + b.codeBits + b.externalBits := by
  apply bits_le
  rw [Nat.pow_add, Nat.pow_add]
  apply count (fun i => join (join (model i) (code i)) (bank i))
  intro i j h
  obtain ⟨hm, hc⟩ := join_inj (join_inj h).1
  exact distinguish i j hm hc (join_inj h).2

/-- The transcript must suffice for the WHOLE packed test. At a cut,
a counts the live state, q bounds all new target-dependent information. -/
theorem cut {a q : Nat} (state : Fin m → Fin (2 ^ a)) (incoming : Fin m → Fin (2 ^ q))
    (distinguish : ∀ i j, state i = state j → incoming i = incoming j → i = j) :
    bits m ≤ a + q := by
  apply bits_le
  rw [Nat.pow_add]
  apply count (fun i => join (state i) (incoming i))
  intro i j h
  exact distinguish i j (join_inj h).1 (join_inj h).2

theorem active_floor {a rate ticks evidence : Nat} (state : Fin m → Fin (2 ^ a))
    (traffic : Fin m → Fin (2 ^ (rate * ticks + evidence)))
    (distinguish : ∀ i j, state i = state j → traffic i = traffic j → i = j) :
    bits m - (rate * ticks + evidence) ≤ a := by
  have := cut state traffic distinguish
  omega

/-- A concrete bandwidth constraint on eight independent ward decisions. -/
theorem eight_wards {a : Nat} (state : Fin 256 → Fin (2 ^ a))
    (traffic : Fin 256 → Fin (2 ^ (1 * 3 + 0)))
    (same : ∀ i j, state i = state j → traffic i = traffic j → i = j) :
    5 ≤ a := by
  exact active_floor (rate := 1) (ticks := 3) (evidence := 0) state traffic same

/-- Apply the cut to a directed communication graph. Fix a receiver,
its auxiliary data, and an ordering of all incoming edge records.
The decoder is the receiver's deterministic simulation from that view. -/
theorem wire_bound {a : Nat} (widths : List Nat)
    (localState : Fin m → Fin (2 ^ a))
    (traffic : Fin m → Fin (2 ^ widths.sum))
    (readout : Fin (2 ^ a) → Fin (2 ^ widths.sum) → T)
    (target : Fin m → T) (d : T → T → Nat) (e : Nat)
    (tri : ∀ f g h, d f g ≤ d f h + d g h)
    (sep : ∀ i j, i ≠ j → 2 * e < d (target i) (target j))
    (ok : ∀ i, d (target i) (readout (localState i) (traffic i)) ≤ e) :
    bits m ≤ a + widths.sum := by
  apply cut localState traffic
  intro i j he ht
  have hi := ok i
  rw [he, ht] at hi
  have hj := ok j
  have h := tri (target i) (target j) (readout (localState j) (traffic j))
  by_cases eq : i = j
  · exact eq
  · have := sep i j eq
    omega

/-- Actual compatible local values glue on a cover. Compatibility
of marginal sets alone is weaker, as odd_cycle shows. -/
theorem glue {V : Type} (owns : V → X → Prop) (value : V → X → Y)
    (complete : ∀ x, ∃ v, owns v x)
    (overlap : ∀ u v x, owns u x → owns v x → value u x = value v x) :
    ∃ g : X → Y, ∀ v x, owns v x → g x = value v x := by
  refine ⟨fun x => value (Classical.choose (complete x)) x, ?_⟩
  exact fun v x h => overlap _ v x (Classical.choose_spec (complete x)) h

theorem odd_cycle : ¬ ∃ a b c : Bool, a = b ∧ b = c ∧ c ≠ a := by
  intro h
  obtain ⟨a, b, c, hab, hbc, hca⟩ := h
  exact hca (hab.trans hbc).symm

section Risk
variable [DecidableEq Y]

/-- Weighted, unnormalised Hamming error, with a separate rejection mass. -/
def mass (xs : List (X × Nat)) (bad : X → Bool) : Nat :=
  (xs.map fun p => if bad p.1 then p.2 else 0).sum

def dist (xs : List (X × Nat)) (f g : X → Y) :=
  mass xs fun x => f x != g x

def wrong (xs : List (X × Nat)) (f : X → Y) (h : X → Option Y) :=
  mass xs fun x => (h x).isSome && h x != some (f x)

def reject (xs : List (X × Nat)) (h : X → Option Y) :=
  mass xs fun x => (h x).isNone

theorem selective_triangle (xs : List (X × Nat)) (f g : X → Y) (h : X → Option Y) :
    dist xs f g ≤ wrong xs f h + wrong xs g h + reject xs h := by
  induction xs with
  | nil => simp [dist, wrong, reject, mass]
  | cons p xs ih =>
    obtain ⟨x, w⟩ := p
    unfold dist wrong reject mass at *
    simp only [List.map_cons, List.sum_cons]
    simp at ih ⊢
    cases hx : h x with
    | none => simp <;> split <;> omega
    | some y =>
      simp
      split <;> split <;> split <;> first | omega | grind

theorem weighted_triangle (xs : List (X × Nat)) (f g h : X → Y) :
    dist xs f g ≤ dist xs f h + dist xs g h := by
  have zero : (xs.map fun _ => (0 : Nat)).sum = 0 := by
    induction xs <;> simp_all
  simpa [wrong, dist, reject, mass, bne_comm, zero] using
    selective_triangle xs f g (fun x => some (h x))

theorem selective_cover (xs : List (X × Nat)) (e a : Nat) (target : Fin m → X → Y)
    (centers : Fin n → X → Option Y)
    (sep : ∀ i j, i ≠ j → 2 * e + a < dist xs (target i) (target j))
    (cover : Covers (fun f h => wrong xs f h ≤ e ∧ reject xs h ≤ a) target centers) :
    m ≤ n := by
  apply packing_le_cover _ _ _ cover
  intro i j h hi hj
  by_cases eq : i = j
  · exact eq
  · have := sep i j eq
    have := selective_triangle xs (target i) (target j) h
    omega
end Risk

/-! Local cells and repeated visits. -/

/-- Finite union, allowing overlapping cells and duplicate labels. -/
theorem cell_sum (d : T → T → Nat) (r : Nat) (target : Fin m → T)
    (cells : List (List T)) (tri : ∀ f g h, d f g ≤ d f h + d g h)
    (sep : ∀ i j, i ≠ j → 2 * r < d (target i) (target j))
    (net : ∀ i, ∃ cell ∈ cells, ∃ z ∈ cell, d (target i) z ≤ r) :
    m ≤ (cells.map List.length).sum := by
  rw [← List.length_flatten]
  apply metric_cover d r target cells.flatten.get tri sep
  intro i
  obtain ⟨cell, hc, z, hz, near⟩ := net i
  have mem : z ∈ cells.flatten := List.mem_flatten.mpr ⟨cell, hc, hz⟩
  obtain ⟨j, hj⟩ := List.mem_iff_get.mp mem
  exact ⟨j, hj.symm ▸ near⟩

structure Cell (Z T : Type) where
  latent : Z → Z → Nat
  readout : Z → T
  net : List Z
  num : Nat
  den : Nat
  radius : Nat

/-- Per-route finite nets. No continuity between different routes.
Geometric estimates on the net sizes are a separate input. -/
theorem local_lipschitz (d : T → T → Nat) (e slack : Nat) (target : Fin m → T)
    (cells : List (Cell Z T)) (tri : ∀ f g h, d f g ≤ d f h + d g h)
    (sep : ∀ i j, i ≠ j → 2 * (e + slack) < d (target i) (target j))
    (lip : ∀ c ∈ cells, ∀ x y, c.den * d (c.readout y) (c.readout x) ≤
      c.num * c.latent x y)
    (size : ∀ c ∈ cells, 0 < c.den ∧ c.num * c.radius ≤ c.den * slack)
    (models : ∀ i, ∃ c ∈ cells, ∃ x, d (target i) (c.readout x) ≤ e ∧
      ∃ y ∈ c.net, c.latent x y ≤ c.radius) :
    m ≤ (cells.map fun c => c.net.length).sum := by
  let decoded := fun c : Cell Z T => c.net.map c.readout
  suffices h : m ≤ ((cells.map decoded).map List.length).sum by
    simpa [List.map_map, Function.comp_def, decoded] using h
  apply cell_sum d (e + slack) target _ tri sep
  intro i
  obtain ⟨c, hc, x, ok, y, hy, close⟩ := models i
  refine ⟨decoded c, List.mem_map.mpr ⟨c, hc, rfl⟩, c.readout y,
    List.mem_map.mpr ⟨y, hy, rfl⟩, ?_⟩
  have h := Nat.le_trans (lip c hc x y)
    (Nat.le_trans (Nat.mul_le_mul_left c.num close) (size c hc).2)
  have near := Nat.le_of_mul_le_mul_left h (size c hc).1
  exact Nat.le_trans (tri _ _ (c.readout x)) (Nat.add_le_add ok near)

/-- Each visit has a rational Lipschitz upper bound num/den.
The trace is for two states following the same route and external inputs. -/
inductive Trace : Nat → Nat → Nat → Nat → Prop
  | start (x) : Trace x x 1 1
  | step {x y z p q num den} (t : Trace x y p q)
      (positive : 0 < den) (bound : den * z ≤ num * y) :
      Trace x z (num * p) (den * q)

theorem trace_product {x z p q : Nat} (t : Trace x z p q) :
    q * z ≤ p * x := by
  induction t with
  | start => exact Nat.le_refl _
  | @step y z p q num den _ _ h ih =>
    calc
      den * q * z = q * (den * z) := by ac_rfl
      _ ≤ q * (num * y) := Nat.mul_le_mul_left _ h
      _ = num * (q * y) := by ac_rfl
      _ ≤ num * (p * x) := Nat.mul_le_mul_left _ ih
      _ = _ := by ac_rfl

/-- If the two output errors cost at most e each, a packed pair
forces a lower bound on the initial separation along a common path. -/
theorem trace_separation {x z p q delta e : Nat} (t : Trace x z p q)
    (close : delta ≤ e + z + e) : q * (delta - 2 * e) ≤ p * x :=
  Nat.le_trans (Nat.mul_le_mul_left q (by omega : delta - 2 * e ≤ z)) (trace_product t)

/-- Fixed-point version of error propagation. Each transition
supplies a validated one-step inequality in common integer units. -/
inductive ErrorChain : Nat → Nat → Prop
  | start {e r} (bound : e ≤ r) : ErrorChain e r
  | step {e r next num den delta} (t : ErrorChain e r) (positive : 0 < den)
      (h : next ≤ (num * e) / den + delta) :
      ErrorChain next ((num * r) / den + delta)

theorem propagate {e r : Nat} (chain : ErrorChain e r) : e ≤ r := by
  induction chain with
  | start h => exact h
  | step _ _ h ih =>
    exact Nat.le_trans h (Nat.add_le_add_right
      (Nat.div_le_div_right (Nat.mul_le_mul_left _ ih)) _)

/-- A strict signed margin certifies agreement with the exact decision. -/
theorem margin {fixed exactScore radius : Int}
    (lo : fixed - radius ≤ exactScore) (hi : exactScore ≤ fixed + radius)
    (clear : fixed > radius ∨ fixed < -radius) :
    (fixed > 0 ↔ exactScore > 0) := by omega

namespace Stagecraft

/-- A signed, uncontested decision. False represents a void charter.
An unresolved signature or tie is a required refusal. -/
def decideCharter (base signed tie quorum repeal authorized : Bool) : Option Bool :=
  if !signed || tie then none else some (base && quorum && !(repeal && authorized))

theorem lookup (bank : Fin n → Bool) (i : Fin n) :
    decideCharter (bank i) true false true false false = some (bank i) := by
  simp [decideCharter]

/-- Arbitrarily many dormant parameter slots change no behavior. -/
def padded (base : Bool) (_ : Fin n → Bool) (q : Bool) : Option Bool :=
  decideCharter base true false q false false

theorem padding (base : Bool) (a b : Fin n → Bool) :
    padded base a = padded base b := rfl

/-- The all-ward interface recovers the complete bank, although a
single addressed lookup only uses one charter bit. -/
theorem recover (a b : Fin n → Bool)
    (same : ∀ i, decideCharter (a i) true false true false false =
                 decideCharter (b i) true false true false false) : a = b := by
  funext i
  simpa [decideCharter] using same i

theorem unseen (seen : X → Bool) (x : X) (hx : seen x = false) :
    ∃ f g : X → Bool, (∀ u, seen u = true → f u = g u) ∧ f x ≠ g x := by
  exact ⟨seen, fun _ => true, fun _ h => h, by simp [hx]⟩

/-- Three ward bits read on signed, uncontested, quorum-satisfying probes. -/
def probes : List (Fin 3 × Nat) := [(0,1), (1,1), (2,1)]
def constCenter (i : Fin 2) (_ : Fin 3) : Bool := i == 1

theorem cube_upper : ∀ f : Fin 3 → Bool, ∃ i : Fin 2,
    dist probes f (constCenter i) ≤ 1 := by
  intro f
  by_cases h : dist probes f (constCenter 0) ≤ 1
  · exact ⟨0, h⟩
  · refine ⟨1, ?_⟩
    cases h0 : f 0 <;> cases h1 : f 1 <;> cases h2 : f 2 <;>
      simp [dist, mass, probes, constCenter, h0, h1, h2] at *

theorem cube_lower (c : Fin n → Fin 3 → Bool)
    (cover : ∀ f : Fin 3 → Bool, ∃ j, dist probes f (c j) ≤ 1) : 2 ≤ n :=
  metric_cover (dist probes) 1 constCenter c (weighted_triangle probes)
    (by decide) (fun i => cover (constCenter i))

/-- At distance exactly 2e the same center can serve both targets. -/
theorem equality_collision :
    let f : Fin 3 → Bool := fun _ => false
    let g : Fin 3 → Bool := fun i => i != 2
    let h : Fin 3 → Bool := fun i => i == 0
    dist probes f g = 2 ∧ dist probes f h = 1 ∧ dist probes g h = 1 := by decide

end Stagecraft
end CBLower
