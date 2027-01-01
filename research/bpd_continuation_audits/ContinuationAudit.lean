import Init

/-!
Exact reports for delayed continuations. A recorder sees the full state.
An auditor gets a public observation and a report, with no further queries.
The system below is the five-state fixture in BPD v2/tests/test_finite.py.
-/

namespace ContinuationAudit

section General

variable {X Y T M I : Type}

/-- Two different futures at the same observation need different reports. -/
theorem separate (obs : X → Y) (future : X → T)
    (send : X → M) (recover : Y → M → T)
    (correct : ∀ x, recover (obs x) (send x) = future x)
    (x z : X) (same : obs x = obs z) (different : future x ≠ future z) :
    send x ≠ send z := by
  intro collision
  apply different
  calc
    future x = recover (obs x) (send x) := (correct x).symm
    _ = recover (obs z) (send z) := by rw [same, collision]
    _ = future z := correct z

/-- Any family of distinct futures at a fixed observation injects into the
report alphabet. The witness family may be a list of certified cases from
a larger system. Its exhaustiveness is unnecessary for the lower bound. -/
theorem report_injection (obs : X → Y) (future : X → T)
    (send : X → M) (recover : Y → M → T)
    (correct : ∀ x, recover (obs x) (send x) = future x)
    (y : Y) (w : I → X) (fixed : ∀ i, obs (w i) = y)
    (distinct : ∀ i j, future (w i) = future (w j) → i = j) :
    ∀ i j, send (w i) = send (w j) → i = j := by
  intro i j collision
  apply distinct i j
  calc
    future (w i) = recover (obs (w i)) (send (w i)) := (correct (w i)).symm
    _ = recover (obs (w j)) (send (w j)) := by rw [fixed i, fixed j, collision]
    _ = future (w j) := correct (w j)

end General

inductive State where
  | p | q | r | s | t

open State

def step : State → State
  | .p => r
  | .q => s
  | .r => r
  | .s => t
  | .t => t

def current : State → Bool
  | .t => true
  | _ => false

abbrev Pair := Bool × Bool
abbrev Triple := Bool × Bool × Bool

def throughOne (x : State) : Pair := (current x, current (step x))

def throughTwo (x : State) : Triple :=
  (current x, current (step x), current (step (step x)))

theorem early : throughOne p = throughOne q := rfl

theorem delayed : throughTwo p ≠ throughTwo q := by decide

/-- A horizon-one class has two incompatible successors. -/
theorem no_stationary_one (move : Pair → Pair) :
    ¬ (∀ x, move (throughOne x) = throughOne (step x)) := by
  intro h
  have diff : throughOne (step p) ≠ throughOne (step q) := by decide
  exact diff ((h p).symm.trans ((congrArg move early).trans (h q)))

def advance (v : Triple) : Triple := (v.2.1, v.2.2, v.2.2)

/-- The horizon-two partition is closed under the declared transition. -/
theorem stationary_two (x : State) :
    advance (throughTwo x) = throughTwo (step x) := by
  cases x <;> rfl

def visit : Nat → State → State
  | 0, x => x
  | n + 1, x => step (visit n x)

/-- Equal two-step observations suffice at every later prefix length. -/
theorem all_visits (x z : State) (h : throughTwo x = throughTwo z) (n : Nat) :
    throughTwo (visit n x) = throughTwo (visit n z) := by
  induction n with
  | zero => exact h
  | succ n ih =>
    exact (stationary_two (visit n x)).symm.trans
      ((congrArg advance ih).trans (stationary_two (visit n z)))

theorem some_equal (a b c : Bool) : a = b ∨ a = c ∨ b = c := by
  cases a <;> cases b <;> cases c <;> decide

/-- States p, q and s agree now and require three different reports. -/
theorem one_bit_fails_now (send : State → Bool) (recover : Bool → Bool → Triple) :
    ¬ (∀ x, recover (current x) (send x) = throughTwo x) := by
  intro h
  have sep := separate current throughTwo send recover h
  have hpq : send p ≠ send q := sep p q rfl delayed
  have hps : send p ≠ send s := sep p s rfl (by decide)
  have hqs : send q ≠ send s := sep q s rfl (by decide)
  exact (some_equal (send p) (send q) (send s)).elim hpq (fun e => e.elim hps hqs)

theorem two_bits_suffice_now :
    ∃ send : State → Pair, ∃ recover : Bool → Pair → Triple,
      ∀ x, recover (current x) (send x) = throughTwo x :=
  ⟨fun x => throughOne (step x), fun b tail => (b, tail), fun _ => rfl⟩

theorem zero_bits_fail_later (recover : Pair → Triple) :
    ¬ (∀ x, recover (throughOne x) = throughTwo x) := by
  intro h
  exact delayed ((h p).symm.trans ((congrArg recover early).trans (h q)))

theorem one_bit_suffices_later :
    ∃ send : State → Bool, ∃ recover : Pair → Bool → Triple,
      ∀ x, recover (throughOne x) (send x) = throughTwo x :=
  ⟨fun x => current (step (step x)), fun v b => (v.1, v.2, b), fun _ => rfl⟩

#print axioms report_injection
#print axioms all_visits
#print axioms one_bit_fails_now
#print axioms one_bit_suffices_later

end ContinuationAudit
