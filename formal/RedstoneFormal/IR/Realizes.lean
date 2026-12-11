import RedstoneFormal.IR.Basic

/-!
# IR: `Search.Realizes` (level `world`)

The set: `Realizes I w` (`SearchSpec.lean`), the S0 search specification. `Spec` adds pin
rules, `GateAcyclic` and `LeverInj`.

* Bridge (containment, proved): `realizes_contains`, a wrapper of `Spec.Spec.realizes`.
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Spec

/-- **World → `Realizes`**: every `Spec` member realizes the S0 search instance. -/
def RealizesContains : Prop :=
  ∀ (P : PinRule) (I : Instance), Contains P I (Realizes I)

/-- **Bridge `Realizes` ⊇ `Spec`** (`Spec.realizes`). -/
theorem realizes_contains : RealizesContains :=
  fun _ _ _ h => h.realizes

end RedstoneFormal.IR
