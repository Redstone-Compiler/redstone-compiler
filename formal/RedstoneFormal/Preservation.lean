/-!
# Solution preservation

A pruning clause `L` is *preserving* for a constraint system `Φ` when adding it
removes no solution: the solutions of `Φ ∧ L` are exactly those of `Φ`.
`docs/exact_placer_derived_lemmas.md` checks this per instance with Z3
(`B ∧ ¬L = UNSAT`); here it is a theorem for every instance at once.

Solutions include every auxiliary variable of the original model, so the
statement is about the full assignment `E`, not only its block projection.
-/

namespace RedstoneFormal

/-- Adding a clause implied by `Φ` keeps exactly the solutions of `Φ`. -/
theorem preserving_of_implied {α : Type} (Φ L : α → Prop) (h : ∀ x, Φ x → L x) :
    (fun x => Φ x ∧ L x) = Φ := by
  funext x
  apply propext
  exact ⟨fun hx => hx.1, fun hx => ⟨hx, h x hx⟩⟩

/-- Conversely, a clause that some solution of `Φ` violates is not preserving. -/
theorem not_preserving_of_witness {α : Type} (Φ L : α → Prop) (x : α)
    (hΦ : Φ x) (hL : ¬ L x) : (fun x => Φ x ∧ L x) ≠ Φ := by
  intro heq
  have hx : (fun x => Φ x ∧ L x) x := by rw [heq]; exact hΦ
  exact hL hx.2

end RedstoneFormal
