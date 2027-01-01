import Lean

namespace GRHCUniformControls

-- Per-twist witnesses do not imply a uniform scalar.
theorem pointwise : ∀ t : Bool, ∃ c : Bool, c = t := fun t => ⟨t, rfl⟩
theorem no_uniform : ¬ (∃ c : Bool, ∀ t : Bool, c = t) := by
  intro h
  obtain ⟨c, h⟩ := h
  cases c
  · exact Bool.noConfusion (h true)
  · exact Bool.noConfusion (h false)

-- A different index subspace for each twist is strictly weaker than a common one.
def Good (s t : Bool) : Prop := s = t
theorem per_twist_index : ∀ t : Bool, ∃ s : Bool, Good s t :=
  fun t => ⟨t, rfl⟩
theorem no_shared_index : ¬ (∃ s : Bool, ∀ t : Bool, Good s t) :=
  no_uniform

-- An explicit common witness preserves all the obligations in a bundled certificate.
theorem bundle {C T P : Type} (ok : C → Prop) (good : T → P → Prop)
    (eq : C → T → P → Prop)
    (h : ∃ c, ok c ∧ ∀ t, ∃ p, good t p ∧ eq c t p) :
    ∃ c, ok c ∧ ∀ t, ∃ p, (good t p ∧ eq c t p) := h

end GRHCUniformControls
