import RedstoneFormal.Lemmas
import RedstoneFormal.RegionCut
import RedstoneFormal.Examples

/-!
# Axiom audit

`lake build` fails if any headline theorem starts to depend on `sorryAx`,
`Lean.ofReduceBool` (`native_decide`) or a new axiom. Only Lean's standard
axioms (`propext`, `Quot.sound`, `Classical.choice`) are accepted.
-/

open RedstoneFormal RedstoneFormal.Physics

/-- info: 'RedstoneFormal.L1' depends on axioms: [propext] -/
#guard_msgs in #print axioms L1

/-- info: 'RedstoneFormal.L2_formula' depends on axioms: [propext] -/
#guard_msgs in #print axioms L2_formula

/-- info: 'RedstoneFormal.L2_dust_symm' depends on axioms: [propext] -/
#guard_msgs in #print axioms L2_dust_symm

/-- info: 'RedstoneFormal.L2_not_preserving_mergedDust' depends on axioms: [propext] -/
#guard_msgs in #print axioms L2_not_preserving_mergedDust

/-- info: 'RedstoneFormal.C04' depends on axioms: [propext] -/
#guard_msgs in #print axioms C04

/-- info: 'RedstoneFormal.C12_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms C12_preserving

/--
info: 'RedstoneFormal.regionCut_preserving' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms regionCut_preserving

/-- info: 'RedstoneFormal.founded_of_measure' does not depend on any axioms -/
#guard_msgs in #print axioms founded_of_measure

/-- info: 'RedstoneFormal.oldRegionCut_not_preserving' does not depend on any axioms -/
#guard_msgs in #print axioms oldRegionCut_not_preserving

/--
info: 'RedstoneFormal.Physics.torch_unlit_of_lever_on_support' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in #print axioms torch_unlit_of_lever_on_support

/-- info: 'RedstoneFormal.Physics.inverter_settled' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms inverter_settled

/-- info: 'RedstoneFormal.Physics.inverter_rejects_wrong_torch' depends on axioms: [propext] -/
#guard_msgs in #print axioms inverter_rejects_wrong_torch
