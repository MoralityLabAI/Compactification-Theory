import Mathlib

namespace GRHC

/-- Abstract form of the compact edition's dimension-deficit argument. -/
theorem compact_comparison (d n H R L delta B : ℝ)
    (hn : n ≤ d)
    (hc : d * (H - 3 * L) ≤ n * (H - R + L) + 2 * delta)
    (hh : -(H - R + L) ≤ B) :
    d * R ≤ 4 * d * L + (d - n) * B + 2 * delta := by
  have h := mul_le_mul_of_nonneg_left hh (sub_nonneg.mpr hn)
  nlinarith only [hc, h]

/-- Abstract form of the readable edition, retaining the height penalty. -/
theorem readable_comparison (d n H R L delta : ℝ)
    (hc : d * (H - 3 * L) ≤ n * (H - R + L) + 2 * delta) :
    n * R ≤ 4 * d * L + 2 * delta - (d - n) * (H + L) := by
  nlinarith only [hc]

/-- Apply the coverage bound only after deriving the exact missing-dimension cost. -/
theorem compact_budget (d n H R L I B eta delta : ℝ)
    (hd : 0 < d) (hn : n ≤ d) (hB : 0 ≤ B)
    (hmiss : d - n ≤ d * eta) (hi : delta ≤ d * I)
    (hc : d * (H - 3 * L) ≤ n * (H - R + L) + 2 * delta)
    (hh : -(H - R + L) ≤ B) :
    R ≤ 4 * L + eta * B + 2 * I := by
  have h₁ := compact_comparison d n H R L delta B hn hc hh
  have h₂ := mul_le_mul_of_nonneg_right hmiss hB
  have h₃ : d * R ≤ d * (4 * L + eta * B + 2 * I) := by
    calc
      d * R ≤ 4 * d * L + (d - n) * B + 2 * delta := h₁
      _ ≤ 4 * d * L + (d * eta) * B + 2 * (d * I) := by linarith only [h₂, hi]
      _ = _ := by ring
  exact le_of_mul_le_mul_left h₃ hd

#print axioms compact_comparison
#print axioms readable_comparison
#print axioms compact_budget
end GRHC
