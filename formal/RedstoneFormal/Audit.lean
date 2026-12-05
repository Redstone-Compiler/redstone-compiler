import RedstoneFormal.Encoding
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

/-! ### M1: modes and encoding lemmas (`Modes.lean`, `Encoding.lean`) -/

/-- info: 'RedstoneFormal.SoundFlags.mode_spec' does not depend on any axioms -/
#guard_msgs in #print axioms SoundFlags.mode_spec

/-- info: 'RedstoneFormal.SoundFlags.mode_encoding_independent' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.mode_encoding_independent

/-- info: 'RedstoneFormal.SoundFlags.formula_mode' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.formula_mode

/-- info: 'RedstoneFormal.SoundFlags.merged_mode' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.merged_mode

/-- info: 'RedstoneFormal.SoundFlags.busLabel_mode' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.busLabel_mode

/-- info: 'RedstoneFormal.SoundFlags.graphMask_mode' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.graphMask_mode

/-- info: 'RedstoneFormal.SoundFlags.graphMaskBus_mode' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.graphMaskBus_mode

/-- info: 'RedstoneFormal.SoundFlags.mode_of_unmerged' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.mode_of_unmerged

/-- info: 'RedstoneFormal.SoundFlags.mode_raw_bus' depends on axioms: [Quot.sound] -/
#guard_msgs in #print axioms SoundFlags.mode_raw_bus

/-- info: 'RedstoneFormal.Electrical.soundnessOn_iff_restrict' does not depend on any axioms -/
#guard_msgs in #print axioms Electrical.soundnessOn_iff_restrict

/-- info: 'RedstoneFormal.C12_on' depends on axioms: [propext] -/
#guard_msgs in #print axioms C12_on

/-- info: 'RedstoneFormal.L1Kind_implied_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms L1Kind_implied_iff

/-- info: 'RedstoneFormal.L2Kind_implied_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms L2Kind_implied_iff

/-- info: 'RedstoneFormal.C04Kind_implied_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms C04Kind_implied_iff

/-- info: 'RedstoneFormal.C12Kind_implied_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms C12Kind_implied_iff

/-- info: 'RedstoneFormal.graphMask_L1_fails' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms graphMask_L1_fails

/-- info: 'RedstoneFormal.graphMask_C12_fails' depends on axioms: [propext] -/
#guard_msgs in #print axioms graphMask_C12_fails

/-- info: 'RedstoneFormal.busLabel_L2_torch_dust_fails' depends on axioms: [propext] -/
#guard_msgs in #print axioms busLabel_L2_torch_dust_fails

/-- info: 'RedstoneFormal.busLabel_L2_dust_dust' depends on axioms: [propext] -/
#guard_msgs in #print axioms busLabel_L2_dust_dust

/-- info: 'RedstoneFormal.mergedDust_L2_dust_dust_needs_geometry' depends on axioms: [propext] -/
#guard_msgs in #print axioms mergedDust_L2_dust_dust_needs_geometry

/-- info: 'RedstoneFormal.mergedDust_C04_torch_dust_fails' depends on axioms: [propext] -/
#guard_msgs in #print axioms mergedDust_C04_torch_dust_fails

/--
info: 'RedstoneFormal.Encoded.labelsMatch_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms Encoded.labelsMatch_iff

/--
info: 'RedstoneFormal.Encoded.labelComplement_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms Encoded.labelComplement_iff

/-- info: 'RedstoneFormal.Encoded.signalSubset_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms Encoded.signalSubset_iff

/--
info: 'RedstoneFormal.rule_iff_soundnessOn' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms rule_iff_soundnessOn

/--
info: 'RedstoneFormal.torchRuleOn_of_clauses' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms torchRuleOn_of_clauses

/--
info: 'RedstoneFormal.torchRule_iff_grouped' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms torchRule_iff_grouped

/-- info: 'RedstoneFormal.labelled_of_rawClass' does not depend on any axioms -/
#guard_msgs in #print axioms labelled_of_rawClass

/-- info: 'RedstoneFormal.labelledOn_of_rawClass' does not depend on any axioms -/
#guard_msgs in #print axioms labelledOn_of_rawClass

/-- info: 'RedstoneFormal.L1_rawClass' depends on axioms: [propext] -/
#guard_msgs in #print axioms L1_rawClass

/-- info: 'RedstoneFormal.L2_rawClass' depends on axioms: [propext] -/
#guard_msgs in #print axioms L2_rawClass

/-- info: 'RedstoneFormal.raw_not_labelled' does not depend on any axioms -/
#guard_msgs in #print axioms raw_not_labelled
