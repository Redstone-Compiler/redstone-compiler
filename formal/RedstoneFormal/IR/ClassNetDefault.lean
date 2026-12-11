import RedstoneFormal.IR.ClassNetMerged
import RedstoneFormal.Domain.GeoCertExamples
import RedstoneFormal.SpecWitness

/-!
# IR: default-mode class networks `ClassNet` (level `below`)

The objects: `ClassNet` networks (`Domain/GeoNetwork.lean`) of the canonical default problem
(`2 ^ n` cases, inputs `inMask n 0, …, inMask n (n-1)`, outputs `outMasks I`, not merged,
vocabulary `vocab I`); cost `levers + cost`. The projection from a world
(`phys_projects_to_network`) needs `WireRanked` with exact dust drivers, which merged dust ORs
break. The survivor and certificate bounds (`GeoTight*`, `GeoCert*`) rest on this IR.

* Bridge with any vocabulary inside the netlist vocabulary: false
  (`classNet_default_transfers_false`): `nand2_default_b9_bound` gives every network of NAND2
  cost at least 9, the 8-block NAND is a `Spec` member.
* Bridge with the full vocabulary: open (`ClassNetDefaultFullTransfers`).
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Search.Lib RedstoneFormal.Search.LibPhi
open RedstoneFormal.Spec RedstoneFormal.Domain.Net RedstoneFormal.Domain.GeoCert

/-- The canonical default-mode problem of `I` with vocabulary `vocab I`. -/
def defaultProblem (vocab : Instance → Nat → Prop) (I : Instance) : Problem :=
  ⟨2 ^ I.n, (List.range I.n).map (Spec.inMask I.n), outMasks I, false, vocab I⟩

/-- **World → default class networks with vocabulary `vocab`**, bounds up to 30. -/
def ClassNetDefaultTransfers (vocab : Instance → Nat → Prop) : Prop :=
  ∀ (P : PinRule) (I : Instance), (∀ m ∈ outMasks I, m ≠ 0) →
    TransfersUpTo P I (ClassNet (defaultProblem vocab I))
      (fun net => (defaultProblem vocab I).inputs.length + cost net) 30

/-- The full-vocabulary instance (open). -/
def ClassNetDefaultFullTransfers : Prop := ClassNetDefaultTransfers fun _ _ => True

/-- **The default class-network bound is no `Spec` bound** for any vocabulary inside the
netlist vocabulary of NAND2 (`[0, 10, 12, 5, 3, 8, 7]`, the one `geo_bound` and `GeoCert` use):
the bound 9 (`nand2_default_b9_bound`) against the 8-block NAND (`nand8_spec`). -/
theorem classNet_default_transfers_false (vocab : Instance → Nat → Prop)
    (hv : ∀ x, vocab (ttInst nand8Box 2 [7]) x → x ∈ [0, 10, 12, 5, 3, 8, 7]) :
    ¬ ClassNetDefaultTransfers vocab := by
  intro h
  have hM : Matches Examples.nand2_default_b9_inst (defaultProblem vocab (ttInst nand8Box 2 [7])) :=
    ⟨by show 2 ^ 2 = 4; rfl, by show (List.range 2).map (Spec.inMask 2) = [10, 12]; decide +kernel,
      by show outMasks (ttInst nand8Box 2 [7]) = [7]; decide +kernel, rfl, hv⟩
  have hnz : ∀ m ∈ outMasks (ttInst nand8Box 2 [7]), m ≠ 0 := by decide +kernel
  have h9 := h phiPins _ hnz 9 (by decide) (fun _ hn => Examples.nand2_default_b9_bound hM hn) _
    nand8_spec.1
  change _ ≤ blocks nand8World nand8Box.cells at h9
  have h8 := nand8_spec.2
  omega

/-- The netlist vocabulary of NAND2 (`geo_bound`, `GeoCert`), as a constant vocabulary. -/
def nand2NetlistVocab : Instance → Nat → Prop := fun _ x => x ∈ [0, 10, 12, 5, 3, 8, 7]

/-- **World → default class networks of NAND2 2x4x3 with its netlist vocabulary.** -/
def ClassNetDefaultNand2Transfers : Prop :=
  ∀ P : PinRule, TransfersUpTo P (ttInst nand8Box 2 [7])
    (ClassNet (defaultProblem nand2NetlistVocab (ttInst nand8Box 2 [7])))
    (fun net => (defaultProblem nand2NetlistVocab (ttInst nand8Box 2 [7])).inputs.length + cost net) 30

/-- **False**: the class bound 9 of NAND2 does not transfer; the 8-block NAND is a `Spec` member. -/
theorem classNetDefault_nand2_false : ¬ ClassNetDefaultNand2Transfers := by
  intro h
  have hM : Matches Examples.nand2_default_b9_inst
      (defaultProblem nand2NetlistVocab (ttInst nand8Box 2 [7])) :=
    ⟨by show 2 ^ 2 = 4; rfl, by show (List.range 2).map (Spec.inMask 2) = [10, 12]; decide +kernel,
      by show outMasks (ttInst nand8Box 2 [7]) = [7]; decide +kernel, rfl, fun _ hx => hx⟩
  have h9 := h phiPins 9 (by decide) (fun _ hn => Examples.nand2_default_b9_bound hM hn) _
    nand8_spec.1
  change _ ≤ blocks nand8World nand8Box.cells at h9
  have h8 := nand8_spec.2
  omega

end RedstoneFormal.IR
