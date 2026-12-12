import RedstoneFormal.IR.Realizes
import RedstoneFormal.SearchCheckFast
import RedstoneFormal.SearchCheckS4
import RedstoneFormal.SpecAnytime

/-!
# IR: search proof trees S0–S4 (level `world`)

The objects: partial Kind assignments and the proof trees over them (`SearchSpec.lean`,
`SearchCore.lean`, checkers `check`, `checkS1`–`checkS4`, `checkFast`). Every checker
concludes `NoLayoutWithin I b`, a refutation of `Realizes` within `b` blocks.

* Bridge (proved): `searchTree_transfer`, a wrapper of `Spec.spec_none_of_noLayout`
  (through `realizes_contains`). Checker entries: `checkS3_spec`, `checkFast_spec`.
* Budget-free (anytime) trees (`SearchAnytime.lean`, `docs/anytime_bounds.md`): the same
  branching with valued leaves; `checkMin` returns a lower bound `L` of `Realizes`, hence a
  `Spec` lower bound (`checkMin_spec_lower`, through `realizes_contains`).
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Spec

/-- **Search refutation → `Spec` refutation.** -/
def SearchTreeTransfer : Prop :=
  ∀ (P : PinRule) (I : Instance) (b : Nat), NoLayoutWithin I b → SpecNoneWithin P I b

/-- **Bridge search trees → World** (`spec_none_of_noLayout`). -/
theorem searchTree_transfer : SearchTreeTransfer :=
  fun _ _ _ h => spec_none_of_noLayout h

/-- An accepted S3 tree refutes `Spec` within `b` blocks (any pin rule). -/
theorem checkS3_spec {P : PinRule} {I : Instance} {b : Nat} {lemmas : List (List Nat × Core.T3)}
    {root : Core.T3} (h : Core.checkS3 I b lemmas root = true) : SpecNoneWithin P I b :=
  searchTree_transfer P I b (Core.checkS3_sound h)

/-- An accepted fast S3 tree refutes `Spec` within `b` blocks (any pin rule). -/
theorem checkFast_spec {P : PinRule} {I : Instance} {b : Nat} {lemmas : Array (List Nat × Core.T3)}
    {root : Core.T3} {threads par : Nat} (h : Fast.checkFast I b lemmas root threads par = true) :
    SpecNoneWithin P I b :=
  searchTree_transfer P I b (Fast.checkFast_sound h)

/-- **An accepted anytime tree gives a `Spec` lower bound** (any pin rule), through
`Realizes ⊇ Spec`. -/
theorem checkMin_spec_lower {P : PinRule} {I : Instance} {cert : Anytime.Cert} {L : Nat}
    (h : Anytime.checkMin I cert = some (.val L)) : LowerBound P I L :=
  fun w hw => Anytime.checkMin_sound h w ((realizes_contains P I) w hw)

end RedstoneFormal.IR
