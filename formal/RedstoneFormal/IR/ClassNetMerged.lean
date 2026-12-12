import RedstoneFormal.IR.Basic
import RedstoneFormal.SpecNetwork

/-!
# IR: merged class networks `ClassNetM` (level `below`)

The objects: a projected problem `Pr` (`2 ^ n` cases, merged, outputs `outMasks I`, `n`
distinct single-bit inputs, vocabulary `vocab I`), a `ClassNetM` with `ContribStrong` and ranks
in `1..cost`, a support plan and a torch plan (`Domain/GeoMergedNet.lean`,
`Domain/GeoInterfere.lean`); cost `levers + cost + overload + clash`.

* Bridge, full vocabulary (proved): `classNetM_full_transfers`, a wrapper of
  `Spec.spec_merged_interference_bound`. Hypotheses: non-zero outputs, bounds up to 30
  (`DustUniform` is automatic below 30 blocks). The values come from the Rust enumerator
  (claims `A-enum-complete`, `A-evaluator-classnet`).
* Bridge, netlist vocabulary (Rust `encode::vocabulary`, what `geo_bound` and the merged
  `GeoCert2` chain use): open, `ClassNetMTransfers vocab` for that `vocab`, which is not
  transcribed into Lean.
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Spec
open RedstoneFormal.Domain.Net RedstoneFormal.Domain.Supp RedstoneFormal.Domain.Interf
  RedstoneFormal.Domain.MergedNet

/-- The problems a `Spec` member projects to, with vocabulary `vocab I` (`SpecProblem` for the
full vocabulary). -/
def SpecProblemV (vocab : Instance → Nat → Prop) (I : Instance) (Pr : Problem) : Prop :=
  Pr.N = 2 ^ I.n ∧ Pr.merged = true ∧ Pr.vocab = vocab I ∧ Pr.outputs = outMasks I ∧
    Pr.inputs.length = I.n ∧ Pr.inputs.Nodup ∧ ∀ i ∈ Pr.inputs, ∃ k, k < I.n ∧ i = Spec.inMask I.n k

/-- An object of the merged class-network IR: problem, network, support plan, torch plan. -/
abbrev MergedObj := Problem × Net × List Node × (Nat → Node)

/-- The valid objects of the instance `I` with vocabulary `vocab`. -/
def MergedValid (vocab : Instance → Nat → Prop) (I : Instance) (y : MergedObj) : Prop :=
  SpecProblemV vocab I y.1 ∧ ClassNetM y.1 y.2.1 ∧ ContribStrong y.1 y.2.1 ∧
    (∀ x ∈ y.2.1.nodes, 1 ≤ y.2.1.rank x ∧ y.2.1.rank x ≤ cost y.2.1) ∧
    SupportPlan y.1.N y.2.1 y.2.2.1 ∧ TorchPlan y.1.N y.2.1 y.2.2.2

/-- `levers + cost + overload + clash`. -/
noncomputable def mergedCost (y : MergedObj) : Nat :=
  y.1.inputs.length + cost y.2.1 + overload y.2.2.1 + clash y.2.1 y.2.2.1 y.2.2.2

/-- **World → merged class networks with vocabulary `vocab`**, bounds up to 30. -/
def ClassNetMTransfers (vocab : Instance → Nat → Prop) : Prop :=
  ∀ (P : PinRule) (I : Instance), (∀ m ∈ outMasks I, m ≠ 0) →
    TransfersUpTo P I (MergedValid vocab I) mergedCost 30

/-- The full-vocabulary instance of `ClassNetMTransfers`. -/
def ClassNetMFullTransfers : Prop := ClassNetMTransfers fun _ _ => True

/-- **Bridge World → `ClassNetM`, full vocabulary** (`spec_merged_interference_bound`). -/
theorem classNetM_full_transfers : ClassNetMFullTransfers := by
  intro _ _ hnz L hL30 hL _ hw
  exact spec_merged_interference_bound hw hnz hL30 fun Pr net sup ts hpr h1 h2 h3 h4 h5 =>
    hL ⟨Pr, net, sup, ts⟩ ⟨hpr, h1, h2, h3, h4, h5⟩

end RedstoneFormal.IR
