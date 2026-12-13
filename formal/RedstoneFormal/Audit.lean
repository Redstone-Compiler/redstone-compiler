import RedstoneFormal.Encoding
import RedstoneFormal.Lemmas
import RedstoneFormal.RegionCut
import RedstoneFormal.Examples
import RedstoneFormal.DiffFixtures
import RedstoneFormal.Candidates
import RedstoneFormal.TickExamples
import RedstoneFormal.Certificate
import RedstoneFormal.Observation
import RedstoneFormal.TickExec
import RedstoneFormal.PhiExamples
import RedstoneFormal.DefaultMode
import RedstoneFormal.MergedDust
import RedstoneFormal.SeqExamples
import RedstoneFormal.Domain.Monotone
import RedstoneFormal.Domain.Locality
import RedstoneFormal.Domain.TorchBound
import RedstoneFormal.CaseRelax
import RedstoneFormal.Domain.Frontier
import RedstoneFormal.Domain.OrClosure
import RedstoneFormal.Domain.SupportBound
import RedstoneFormal.Domain.BlockSearch
import RedstoneFormal.Domain.BlockBound
import RedstoneFormal.Domain.Dominance
import RedstoneFormal.ClassNetwork
import RedstoneFormal.ClassCnf
import RedstoneFormal.OptCertificate
import RedstoneFormal.XorSplit
import RedstoneFormal.SearchCheck
import RedstoneFormal.Domain.GeoProjection
import RedstoneFormal.Domain.GeoSupport
import RedstoneFormal.Domain.GeoLocal
import RedstoneFormal.Domain.MirrorY
import RedstoneFormal.Domain.GeoPhiBridge
import RedstoneFormal.Domain.GeoInterfere
import RedstoneFormal.SearchCheckS1
import RedstoneFormal.SearchCheckS2
import RedstoneFormal.SearchMirror
import RedstoneFormal.SearchCheckS3
import RedstoneFormal.SearchCheckS4

import RedstoneFormal.SearchCheckFast
import RedstoneFormal.Domain.GeoTight
import RedstoneFormal.Domain.GeoTight4
import RedstoneFormal.Domain.GeoTight5AB
import RedstoneFormal.Domain.GeoTight6
import RedstoneFormal.Domain.GeoTight5R
import RedstoneFormal.TreeLibrary
import RedstoneFormal.Domain.PhiMirror
import RedstoneFormal.Domain.GeoMergedNet
import RedstoneFormal.CnfSound
import RedstoneFormal.CnfCompose
import RedstoneFormal.CnfPhi
import RedstoneFormal.CnfLate
import RedstoneFormal.CnfVocab
import RedstoneFormal.Domain.GeoTightMerged
import RedstoneFormal.Domain.PhiMirrorTrust
import RedstoneFormal.Domain.GeoTightMerged
import RedstoneFormal.Domain.PhiMirrorTrust
import RedstoneFormal.TreeLibraryPhi
import RedstoneFormal.SearchCheckS5
import RedstoneFormal.SearchCheckFastS5
import RedstoneFormal.Domain.SurvivorWitness
import RedstoneFormal.Domain.SurvivorWitnessPhi
import RedstoneFormal.Domain.GeoCertBound
import RedstoneFormal.Domain.GeoCertExamples
import RedstoneFormal.Domain.GeoCert2Tight
import RedstoneFormal.Domain.GeoCert2
import RedstoneFormal.SpecIntervals
import RedstoneFormal.IR.Registry
import RedstoneFormal.SpecCert
import RedstoneFormal.SearchAnytime
import RedstoneFormal.SpecAnytime
import RedstoneFormal.Domain.WireBound
import RedstoneFormal.SpecWire
import RedstoneFormal.SpecWireInst
import RedstoneFormal.SpecAtCheck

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

/-! Differential-test fixtures (`DiffFixtures.lean`); `decide +kernel` adds no axiom. -/

open RedstoneFormal.Physics.DiffFixtures in
/--
info: 'RedstoneFormal.Physics.DiffFixtures.twoTorchLoop_settled' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in #print axioms twoTorchLoop_settled

open RedstoneFormal.Physics.DiffFixtures in
/-- info: 'RedstoneFormal.Physics.DiffFixtures.twoTorchLoop_unique' depends on axioms: [propext] -/
#guard_msgs in #print axioms twoTorchLoop_unique

open RedstoneFormal.Physics.DiffFixtures in
/--
info: 'RedstoneFormal.Physics.DiffFixtures.leverClock_unsettled_on' depends on axioms: [propext]
-/
#guard_msgs in #print axioms leverClock_unsettled_on

open RedstoneFormal.Physics.DiffFixtures in
/--
info: 'RedstoneFormal.Physics.DiffFixtures.burnoutWorld_settled_off' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in #print axioms burnoutWorld_settled_off

open RedstoneFormal.Physics.DiffFixtures in
/--
info: 'RedstoneFormal.Physics.DiffFixtures.burnoutWorld_rejects_rust' depends on axioms: [propext]
-/
#guard_msgs in #print axioms burnoutWorld_rejects_rust

open RedstoneFormal.Physics.DiffFixtures in
/--
info: 'RedstoneFormal.Physics.DiffFixtures.missedTorch_settled' depends on axioms: [propext, Quot.sound]
-/
#guard_msgs in #print axioms missedTorch_settled

open RedstoneFormal.Physics.DiffFixtures in
/-- info: 'RedstoneFormal.Physics.DiffFixtures.missedTorch_unique' depends on axioms: [propext] -/
#guard_msgs in #print axioms missedTorch_unique

open RedstoneFormal.Physics.DiffFixtures in
/--
info: 'RedstoneFormal.Physics.DiffFixtures.missedTorch_rejects_rust' depends on axioms: [propext]
-/
#guard_msgs in #print axioms missedTorch_rejects_rust
/-! ## Order (`Order.lean`) and candidates (`Candidates.lean`) -/

/-- info: 'RedstoneFormal.powered_of_strong' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.powered_of_strong

/-- info: 'RedstoneFormal.founded_withRoots' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.founded_withRoots

/-- info: 'RedstoneFormal.founded_relay_of_strong' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.founded_relay_of_strong

/-- info: 'RedstoneFormal.orderMeasure_lt_of_rank' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.orderMeasure_lt_of_rank

/-- info: 'RedstoneFormal.orderMeasure_lt_of_stage' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.orderMeasure_lt_of_stage

/--
info: 'RedstoneFormal.eager_founded' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.eager_founded

/--
info: 'RedstoneFormal.eager_regionCut' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.eager_regionCut

/--
info: 'RedstoneFormal.eager_founded_of_given' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.eager_founded_of_given

/--
info: 'RedstoneFormal.eager_regionCut_preserving' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.eager_regionCut_preserving

/--
info: 'RedstoneFormal.founded_iff_regionCut' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.founded_iff_regionCut

/-- info: 'RedstoneFormal.supported_of_cert' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.supported_of_cert

/-- info: 'RedstoneFormal.founded_of_certificate' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.founded_of_certificate

/--
info: 'RedstoneFormal.certificate_regionCut' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.certificate_regionCut

/-- info: 'RedstoneFormal.LoopCell.cfg_rankOn' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.LoopCell.cfg_rankOn

/-- info: 'RedstoneFormal.LoopCell.cfg_stageOn' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.LoopCell.cfg_stageOn

/-- info: 'RedstoneFormal.LoopCell.eager' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.LoopCell.eager

/-- info: 'RedstoneFormal.LoopCell.strong_cut_fails' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.LoopCell.strong_cut_fails

/--
info: 'RedstoneFormal.eager_strong_counterexample' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.eager_strong_counterexample

/-- info: 'RedstoneFormal.eager_strong_regionCut_not_preserving' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.eager_strong_regionCut_not_preserving

/--
info: 'RedstoneFormal.PairCell.not_founded' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.PairCell.not_founded

/-- info: 'RedstoneFormal.PairCell.dust_eager' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.PairCell.dust_eager

/-- info: 'RedstoneFormal.PairCell.rep_eager' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.PairCell.rep_eager

/--
info: 'RedstoneFormal.eager_not_founded_without_rank' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.eager_not_founded_without_rank

/--
info: 'RedstoneFormal.eager_not_founded_without_stage' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.eager_not_founded_without_stage

/-- info: 'RedstoneFormal.Candidates.formula_forward' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.formula_forward

/-- info: 'RedstoneFormal.Candidates.mergedDust_forward' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.mergedDust_forward

/-- info: 'RedstoneFormal.Candidates.formula_reverse_wire' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.formula_reverse_wire

/-- info: 'RedstoneFormal.Candidates.mergedDust_reverse_repeater' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.mergedDust_reverse_repeater

/-- info: 'RedstoneFormal.Candidates.mergedDust_no_reverse_dust' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.mergedDust_no_reverse_dust

/-- info: 'RedstoneFormal.Candidates.soundness_mono' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.soundness_mono

/--
info: 'RedstoneFormal.Candidates.soundness_mergedDust_of_formula' does not depend on any axioms
-/
#guard_msgs in #print axioms RedstoneFormal.Candidates.soundness_mergedDust_of_formula

/-- info: 'RedstoneFormal.Candidates.sig_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.sig_iff

/-- info: 'RedstoneFormal.Candidates.sig_iff_not' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.sig_iff_not

/-- info: 'RedstoneFormal.Candidates.dust_iff_strong' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Candidates.dust_iff_strong

/-- info: 'RedstoneFormal.C01' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.C01

/-- info: 'RedstoneFormal.C01_sig' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C01_sig

/-- info: 'RedstoneFormal.C01_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C01_preserving

/-- info: 'RedstoneFormal.C02' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C02

/-- info: 'RedstoneFormal.C02_sig' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C02_sig

/-- info: 'RedstoneFormal.C02_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C02_preserving

/-- info: 'RedstoneFormal.C03' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C03

/-- info: 'RedstoneFormal.C03_sig' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C03_sig

/-- info: 'RedstoneFormal.C03_preserving_formula' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C03_preserving_formula

/-- info: 'RedstoneFormal.C05' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C05

/-- info: 'RedstoneFormal.C05_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C05_preserving

/-- info: 'RedstoneFormal.C06' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C06

/-- info: 'RedstoneFormal.C06_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C06_preserving

/-- info: 'RedstoneFormal.C07' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C07

/-- info: 'RedstoneFormal.C07_sig' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C07_sig

/-- info: 'RedstoneFormal.C07_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C07_preserving

/-- info: 'RedstoneFormal.C08' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C08

/-- info: 'RedstoneFormal.C08_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C08_preserving

/-- info: 'RedstoneFormal.C09' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C09

/-- info: 'RedstoneFormal.C09_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C09_preserving

/-- info: 'RedstoneFormal.C10' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C10

/-- info: 'RedstoneFormal.C10_sig' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C10_sig

/-- info: 'RedstoneFormal.C10_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C10_preserving

/-- info: 'RedstoneFormal.C11' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C11

/--
info: 'RedstoneFormal.C11_preserving' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.C11_preserving

/-- info: 'RedstoneFormal.C13' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C13

/-- info: 'RedstoneFormal.C13_forbidden' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C13_forbidden

/-- info: 'RedstoneFormal.C13_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C13_preserving

/-- info: 'RedstoneFormal.alternate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.alternate

/-- info: 'RedstoneFormal.C14' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C14

/--
info: 'RedstoneFormal.C14_preserving' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.C14_preserving

/-- info: 'RedstoneFormal.rankEdge_lt' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.rankEdge_lt

/-- info: 'RedstoneFormal.C17' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C17

/-- info: 'RedstoneFormal.C17_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C17_preserving

/-- info: 'RedstoneFormal.C19' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C19

/--
info: 'RedstoneFormal.C19_preserving' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.C19_preserving

/-- info: 'RedstoneFormal.chain_le' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.chain_le

/-- info: 'RedstoneFormal.psum_const_one' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.psum_const_one

/-- info: 'RedstoneFormal.rankPath_le' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.rankPath_le

/-- info: 'RedstoneFormal.C20' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C20

/-- info: 'RedstoneFormal.C20_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C20_preserving

/-- info: 'RedstoneFormal.C22' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C22

/-- info: 'RedstoneFormal.C22_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C22_preserving

/-- info: 'RedstoneFormal.stageStep_le' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.stageStep_le

/-- info: 'RedstoneFormal.stagePath_le' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.stagePath_le

/-- info: 'RedstoneFormal.C18' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C18

/-- info: 'RedstoneFormal.C18_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C18_preserving

/-- info: 'RedstoneFormal.C21' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C21

/-- info: 'RedstoneFormal.C21_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C21_preserving

/-- info: 'RedstoneFormal.C23' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C23

/--
info: 'RedstoneFormal.timingStep_le' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.timingStep_le

/--
info: 'RedstoneFormal.timingPath_le' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.timingPath_le

/-- info: 'RedstoneFormal.C24' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C24

/-- info: 'RedstoneFormal.C26' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C26

/-- info: 'RedstoneFormal.C32' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C32

/-- info: 'RedstoneFormal.C32_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C32_preserving

/-- info: 'RedstoneFormal.MCell.phi' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.MCell.phi

/-- info: 'RedstoneFormal.MCell.eqEdge_f₁' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.MCell.eqEdge_f₁

/-- info: 'RedstoneFormal.MCell.eqEdge_f₂' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.MCell.eqEdge_f₂

/-- info: 'RedstoneFormal.MCell.eqEdge_f₃' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.MCell.eqEdge_f₃

/-- info: 'RedstoneFormal.MCell.feeds_f₅' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.MCell.feeds_f₅

/-- info: 'RedstoneFormal.MCell.feeds_f₆' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.MCell.feeds_f₆

/-- info: 'RedstoneFormal.C03_not_preserving_mergedDust' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C03_not_preserving_mergedDust

/-- info: 'RedstoneFormal.C04_not_preserving_mergedDust' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C04_not_preserving_mergedDust

/-- info: 'RedstoneFormal.C06_not_preserving_mergedDust' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C06_not_preserving_mergedDust

/-- info: 'RedstoneFormal.C07_not_preserving_mergedDust' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C07_not_preserving_mergedDust

/-- info: 'RedstoneFormal.C08_not_preserving_mergedDust' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.C08_not_preserving_mergedDust

/-- info: 'RedstoneFormal.CutCell.phi' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.CutCell.phi

/-- info: 'RedstoneFormal.C13_cut_not_preserving' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.C13_cut_not_preserving

/-- info: 'RedstoneFormal.RingCell.phi' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.RingCell.phi

/-- info: 'RedstoneFormal.RingCell.ring_torch' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.RingCell.ring_torch

/-- info: 'RedstoneFormal.RingCell.ring_feed' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.RingCell.ring_feed

/-- info: 'RedstoneFormal.C14_or_links_not_preserving' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.C14_or_links_not_preserving

/-- info: 'RedstoneFormal.LatchCell.phi' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.LatchCell.phi

/-- info: 'RedstoneFormal.C47_not_preserving' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.C47_not_preserving

/-- info: 'RedstoneFormal.WeakCell.phi' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.WeakCell.phi

/-- info: 'RedstoneFormal.C48_not_preserving' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.C48_not_preserving

/-- info: 'RedstoneFormal.mergedDust_reverse_le_formula' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.mergedDust_reverse_le_formula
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

/-! ## M4: S1 ticks, S-b uniqueness, S-c convergence (`Tick`, `Uniqueness`, `Convergence`, `TickExamples`) -/

/--
info: 'RedstoneFormal.Physics.settled_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settled_iff

/--
info: 'RedstoneFormal.Physics.tick_of_settled' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms tick_of_settled

/--
info: 'RedstoneFormal.Physics.tick_from_settled' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms tick_from_settled

/--
info: 'RedstoneFormal.Physics.settled_of_tick_self' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settled_of_tick_self

/--
info: 'RedstoneFormal.Physics.settled_iff_tick_fixed' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settled_iff_tick_fixed

/-- info: 'RedstoneFormal.Physics.dust_unique' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms dust_unique

/--
info: 'RedstoneFormal.Physics.settled_gates_unique' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settled_gates_unique

/--
info: 'RedstoneFormal.Physics.settled_unique' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settled_unique

/--
info: 'RedstoneFormal.Physics.not_staged_of_two_settled' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms not_staged_of_two_settled

/--
info: 'RedstoneFormal.Physics.converges' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms converges

/--
info: 'RedstoneFormal.Physics.converges_uniform' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms converges_uniform

/--
info: 'RedstoneFormal.Physics.converges_unique' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms converges_unique

/-- info: 'RedstoneFormal.Physics.inverter_staged' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms inverter_staged

/--
info: 'RedstoneFormal.Physics.inverter_unique' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms inverter_unique

/--
info: 'RedstoneFormal.Physics.inverter_converges' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms inverter_converges

/--
info: 'RedstoneFormal.Physics.invRun_isRun' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms invRun_isRun

/-- info: 'RedstoneFormal.Physics.invRun_settles' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms invRun_settles

/-- info: 'RedstoneFormal.Physics.invRun_not_settled_2' depends on axioms: [propext] -/
#guard_msgs in #print axioms invRun_not_settled_2

/--
info: 'RedstoneFormal.Physics.latch_not_staged' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms latch_not_staged

/--
info: 'RedstoneFormal.Physics.clock_no_settled' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms clock_no_settled
/-! Certificate checker (M3, `Certificate.lean`): standard axioms only. -/

/--
info: 'RedstoneFormal.Certificate.Certificate.check_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.Certificate.Certificate.check_sound

/--
info: 'RedstoneFormal.Certificate.Certificate.check_inputs_levers' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.Certificate.Certificate.check_inputs_levers

/--
info: 'RedstoneFormal.Certificate.Certificate.inverter_check' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.Certificate.Certificate.inverter_check

/--
info: 'RedstoneFormal.Certificate.Certificate.inverter_wrong_rejected' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.Certificate.Certificate.inverter_wrong_rejected

/-! G1 run existence, S2 observation and the executed run (M4c, `Run.lean`, `Observation.lean`,
`TickExec.lean`): standard axioms only. -/

/--
info: 'RedstoneFormal.Physics.settleDust_dustSettled' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settleDust_dustSettled

/--
info: 'RedstoneFormal.Physics.fireStep_fireOne' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms fireStep_fireOne

/--
info: 'RedstoneFormal.Physics.fireSeq_exists' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms fireSeq_exists

/-- info: 'RedstoneFormal.Physics.tick_pendGates' depends on axioms: [propext] -/
#guard_msgs in #print axioms tick_pendGates

/-- info: 'RedstoneFormal.Physics.due_finite' depends on axioms: [propext] -/
#guard_msgs in #print axioms due_finite

/--
info: 'RedstoneFormal.Physics.tick_stepWith' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms tick_stepWith

/--
info: 'RedstoneFormal.Physics.tick_exists_order' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms tick_exists_order

/--
info: 'RedstoneFormal.Physics.tick_exists' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms tick_exists

/--
info: 'RedstoneFormal.Physics.runWith_isRun' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms runWith_isRun

/--
info: 'RedstoneFormal.Physics.runDet_isRun' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms runDet_isRun

/--
info: 'RedstoneFormal.Physics.converges_runWith' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms converges_runWith

/--
info: 'RedstoneFormal.Physics.run_exists_settles' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms run_exists_settles

/--
info: 'RedstoneFormal.Physics.settled_exists' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settled_exists

/-- info: 'RedstoneFormal.Physics.tick_sched' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms tick_sched

/--
info: 'RedstoneFormal.Physics.run_gate_sched' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms run_gate_sched

/-- info: 'RedstoneFormal.Physics.timed_staged' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms timed_staged

/--
info: 'RedstoneFormal.Physics.arrives' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms arrives

/--
info: 'RedstoneFormal.Physics.arrives_gate' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms arrives_gate

/--
info: 'RedstoneFormal.Physics.arrives_dust' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms arrives_dust

/--
info: 'RedstoneFormal.Physics.converges_timed' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms converges_timed

/--
info: 'RedstoneFormal.Physics.s2_run_exists' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms s2_run_exists

/--
info: 'RedstoneFormal.Physics.s2_observe' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms s2_observe

/--
info: 'RedstoneFormal.Physics.s2_arrives' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms s2_arrives

/--
info: 'RedstoneFormal.Physics.s2_by_delay' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms s2_by_delay

/-- info: 'RedstoneFormal.Physics.inverter_timed' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms inverter_timed

/--
info: 'RedstoneFormal.Physics.invRun_torch_arrives' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms invRun_torch_arrives

/-- info: 'RedstoneFormal.Physics.invRun_torch_late_2' does not depend on any axioms -/
#guard_msgs in #print axioms invRun_torch_late_2

/-- info: 'RedstoneFormal.Physics.tabulate_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms tabulate_eq

/-- info: 'RedstoneFormal.Physics.tabulateT_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms tabulateT_eq

/--
info: 'RedstoneFormal.Physics.relax_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms relax_eq

/--
info: 'RedstoneFormal.Physics.settleFast_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms settleFast_eq

/--
info: 'RedstoneFormal.Physics.runFast_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms runFast_eq

/--
info: 'RedstoneFormal.Physics.runFast_isRun' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms runFast_isRun

/--
info: 'RedstoneFormal.Physics.startState_ok' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms startState_ok
/-! S-a, geometry agreement, Φ ⇒ `Staged` and G1 for Exact solutions (`GeoPhi.lean` … `PhiExamples.lean`): standard axioms only. -/

/-- info: 'RedstoneFormal.Geo.drivesDust_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.drivesDust_iff

/-- info: 'RedstoneFormal.Geo.dustNeighbors_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.dustNeighbors_iff

/-- info: 'RedstoneFormal.Geo.blockPowered_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.blockPowered_iff

/-- info: 'RedstoneFormal.Geo.repeaterInput_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.repeaterInput_iff

/-- info: 'RedstoneFormal.Geo.strongPowered_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.strongPowered_iff

/-- info: 'RedstoneFormal.Geo.strong_eq' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.strong_eq

/-- info: 'RedstoneFormal.Geo.decodeState_dustSettled' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.decodeState_dustSettled

/-- info: 'RedstoneFormal.Geo.settled_of_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.settled_of_phi

/-- info: 'RedstoneFormal.Geo.settled_of_phi_kind' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.settled_of_phi_kind

/-- info: 'RedstoneFormal.Geo.staged_of_timing' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.staged_of_timing

/-- info: 'RedstoneFormal.Geo.g1_combinational' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.g1_combinational

/-- info: 'RedstoneFormal.Geo.g1_of_eager' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.g1_of_eager

/-- info: 'RedstoneFormal.Geo.phiSA_of_eager' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.phiSA_of_eager

/-- info: 'RedstoneFormal.Geo.strongExplained_geo' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.strongExplained_geo

/-- info: 'RedstoneFormal.Geo.inv_settled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.inv_settled

/-- info: 'RedstoneFormal.Geo.inv_decoded' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.inv_decoded

/-- info: 'RedstoneFormal.Geo.inv_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.inv_unique

/-- info: 'RedstoneFormal.Geo.decode_inv' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.decode_inv

/-- info: 'RedstoneFormal.Geo.ring_eager' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_eager

/-- info: 'RedstoneFormal.Geo.ring_settled_off' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_settled_off

/-- info: 'RedstoneFormal.Geo.ring_settled_on' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_settled_on

/-- info: 'RedstoneFormal.Geo.ring_not_staged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_not_staged

/-- info: 'RedstoneFormal.Geo.ring_no_timing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_no_timing

/-! Default-mode G1 (`DefaultMode.lean`, `docs/lean_g1_default_mode.md`). -/

/-- info: 'RedstoneFormal.Geo.gateAcyclic_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.gateAcyclic_of_check

/-- info: 'RedstoneFormal.Geo.staged_of_gateAcyclic' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.staged_of_gateAcyclic

/-- info: 'RedstoneFormal.Geo.g1_default' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.g1_default

/-- info: 'RedstoneFormal.Geo.g1_default_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.g1_default_of_check

/-- info: 'RedstoneFormal.Geo.gateAcyclic_of_timing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.gateAcyclic_of_timing

/-- info: 'RedstoneFormal.Geo.timing_of_gateAcyclic' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.timing_of_gateAcyclic

/-- info: 'RedstoneFormal.Geo.timing_iff_gateAcyclic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.timing_iff_gateAcyclic

/-- info: 'RedstoneFormal.Geo.ring_not_gateAcyclic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_not_gateAcyclic

/-- info: 'RedstoneFormal.Geo.ring_founded' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_founded

/-- info: 'RedstoneFormal.Geo.ring_founded_not_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.ring_founded_not_unique

/-- info: 'RedstoneFormal.Geo.inv_gateAcyclic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.inv_gateAcyclic
/-! ## G1 for sequential circuits (state cut, hold/set/reset, SR latch fixture) -/

/-- info: 'RedstoneFormal.Physics.cutSettled_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms cutSettled_iff

/-- info: 'RedstoneFormal.Physics.settled_iff_cut' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms settled_iff_cut

/-- info: 'RedstoneFormal.Physics.staged_input' depends on axioms: [propext] -/
#guard_msgs in #print axioms staged_input

/-- info: 'RedstoneFormal.Physics.cut_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms cut_unique

/-- info: 'RedstoneFormal.Physics.cut_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms cut_exists

/-- info: 'RedstoneFormal.Physics.cut_converges' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms cut_converges

/-- info: 'RedstoneFormal.Physics.settled_store_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms settled_store_unique

/-- info: 'RedstoneFormal.Physics.settled_differ_at_cut' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms settled_differ_at_cut

/-- info: 'RedstoneFormal.Physics.store_occurs_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms store_occurs_iff

/-- info: 'RedstoneFormal.Physics.realizes_settled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms realizes_settled

/-- info: 'RedstoneFormal.Physics.realizes_classify' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms realizes_classify

/-- info: 'RedstoneFormal.Physics.run_stays' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms run_stays

/-- info: 'RedstoneFormal.Physics.arrives_under' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms arrives_under

/-- info: 'RedstoneFormal.Physics.converges_under' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms converges_under

/-- info: 'RedstoneFormal.Physics.s2_tick2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms s2_tick2

/-- info: 'RedstoneFormal.Physics.s2_levers' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms s2_levers

/-- info: 'RedstoneFormal.Physics.seq_forced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms seq_forced

/-- info: 'RedstoneFormal.Physics.seq_hold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms seq_hold

/-- info: 'RedstoneFormal.Physics.SR.cutOf' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms SR.cutOf

/-- info: 'RedstoneFormal.Physics.SR.staged_cut' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms SR.staged_cut

/-- info: 'RedstoneFormal.Physics.SR.realizes' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms SR.realizes

/-- info: 'RedstoneFormal.Physics.SR.cut_table' depends on axioms: [propext] -/
#guard_msgs in #print axioms SR.cut_table

/-- info: 'RedstoneFormal.Physics.SR.settled_table' depends on axioms: [propext] -/
#guard_msgs in #print axioms SR.settled_table

/-- info: 'RedstoneFormal.Physics.SR.state_settled_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.state_settled_iff

/-- info: 'RedstoneFormal.Physics.SR.fixed_points' does not depend on any axioms -/
#guard_msgs in #print axioms SR.fixed_points

/-- info: 'RedstoneFormal.Physics.SR.memory' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.memory

/-- info: 'RedstoneFormal.Physics.SR.not_staged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.not_staged

/-- info: 'RedstoneFormal.Physics.SR.classify' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.classify

/-- info: 'RedstoneFormal.Physics.SR.settled_eq_state' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.settled_eq_state

/-- info: 'RedstoneFormal.Physics.SR.timed' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms SR.timed

/-- info: 'RedstoneFormal.Physics.SR.forced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.forced

/-- info: 'RedstoneFormal.Physics.SR.hold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.hold

/-- info: 'RedstoneFormal.Physics.SR.follows_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SR.follows_spec

/-- info: 'RedstoneFormal.Physics.SR.race_not_hold' does not depend on any axioms -/
#guard_msgs in #print axioms SR.race_not_hold

/-- info: 'RedstoneFormal.Physics.dffSpec_settles' does not depend on any axioms -/
#guard_msgs in #print axioms dffSpec_settles

/-- info: 'RedstoneFormal.Physics.dffSpec_falling_edge' does not depend on any axioms -/
#guard_msgs in #print axioms dffSpec_falling_edge

/-- info: 'RedstoneFormal.Physics.dffSpec_holds' does not depend on any axioms -/
#guard_msgs in #print axioms dffSpec_holds

/-- info: 'RedstoneFormal.Physics.dLatchSpec_follows' does not depend on any axioms -/
#guard_msgs in #print axioms dLatchSpec_follows

/-! ## Domain theory (layer B, docs/formal_layers_plan.md) -/

/-- info: 'RedstoneFormal.Domain.lfp_settled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.lfp_settled

/-- info: 'RedstoneFormal.Domain.lfp_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.lfp_le

/-- info: 'RedstoneFormal.Domain.lfp_mono' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.lfp_mono

/-- info: 'RedstoneFormal.Domain.least_settled_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.least_settled_exists

/-- info: 'RedstoneFormal.Domain.monotone_of_implementsAll' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.monotone_of_implementsAll

/-- info: 'RedstoneFormal.Domain.monotone_of_implementsLeast' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.monotone_of_implementsLeast

/-- info: 'RedstoneFormal.Domain.torch_of_not_monotone' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.torch_of_not_monotone

/-- info: 'RedstoneFormal.Domain.not_needs_torch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.not_needs_torch

/-- info: 'RedstoneFormal.Domain.cellSettled_local' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.cellSettled_local

/-- info: 'RedstoneFormal.Domain.cellSettled_congr_state' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.cellSettled_congr_state

/-- info: 'RedstoneFormal.Domain.settledOn_local' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.settledOn_local

/-- info: 'RedstoneFormal.Domain.settled_split' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.settled_split

/-- info: 'RedstoneFormal.Domain.settled_merge' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.settled_merge

/-- info: 'RedstoneFormal.Domain.Interference.settled_without_x' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.Interference.settled_without_x

/-- info: 'RedstoneFormal.Domain.Interference.unsettled_with_x' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.Interference.unsettled_with_x

/-- info: 'RedstoneFormal.Domain.Interference.distance_two' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.Interference.distance_two

/-! ### Markov-type torch bound (docs/torch_lower_bound.md) -/

/-- info: 'RedstoneFormal.Domain.code_anti' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.code_anti

/-- info: 'RedstoneFormal.Domain.plfp_cutSettled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.plfp_cutSettled

/-- info: 'RedstoneFormal.Domain.plfp_le' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.plfp_le

/-- info: 'RedstoneFormal.Domain.settled_le_of_same_torches' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.settled_le_of_same_torches

/-- info: 'RedstoneFormal.Domain.torch_descends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.torch_descends

/-- info: 'RedstoneFormal.Domain.drops_lt_pow' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.drops_lt_pow

/-- info: 'RedstoneFormal.Domain.drops_lt_pow_all' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.drops_lt_pow_all

/-- info: 'RedstoneFormal.Domain.torches_ge_log2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.torches_ge_log2

/-- info: 'RedstoneFormal.Domain.torchOrdered_of_staged' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.torchOrdered_of_staged

/-- info: 'RedstoneFormal.Domain.stage_sorted' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.stage_sorted

/-- info: 'RedstoneFormal.Domain.torch_lower_bound_staged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.torch_lower_bound_staged

/-- info: 'RedstoneFormal.Domain.parity4_chain' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.parity4_chain

/-- info: 'RedstoneFormal.Domain.parity8_chain' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.parity8_chain

/-- info: 'RedstoneFormal.Domain.parity4_needs_two_torches' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.parity4_needs_two_torches

/-- info: 'RedstoneFormal.Domain.parity8_needs_three_torches' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.parity8_needs_three_torches

/-! Merged-dust mode G1 and preservation (`MergedDust.lean`, `docs/lean_merged_dust_mode.md`). -/

/-- info: 'RedstoneFormal.Geo.g1_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.g1_merged

/-- info: 'RedstoneFormal.Geo.g1_merged_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.g1_merged_of_check

/-- info: 'RedstoneFormal.Geo.phys_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.phys_sound

/-- info: 'RedstoneFormal.Geo.phys_phiSA' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.phys_phiSA

/-- info: 'RedstoneFormal.Geo.phys_dustCovered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.phys_dustCovered

/-- info: 'RedstoneFormal.Geo.physical_founded' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.physical_founded

/-- info: 'RedstoneFormal.Geo.reach_of_founded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.reach_of_founded

/-- info: 'RedstoneFormal.Geo.physical_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.physical_merged

/-- info: 'RedstoneFormal.Geo.physical_regionCut' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.physical_regionCut

/-- info: 'RedstoneFormal.Geo.merged_eager_not_physical' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.merged_eager_not_physical

/-- info: 'RedstoneFormal.Geo.merged_keeps_or' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Geo.merged_keeps_or

/-! Case-subset relaxation (track T1, `CaseRelax.lean`). -/

/-- info: 'RedstoneFormal.phiOn_of_eagerPhi' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.phiOn_of_eagerPhi

/-- info: 'RedstoneFormal.phiOn_mono' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.phiOn_mono

/-- info: 'RedstoneFormal.eagerPhi_of_phiOn_univ' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.eagerPhi_of_phiOn_univ

/-- info: 'RedstoneFormal.eagerPhi_iff_cases' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.eagerPhi_iff_cases

/-- info: 'RedstoneFormal.lower_bound_of_phiOn' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.lower_bound_of_phiOn

/-- info: 'RedstoneFormal.infeasible_of_phiOn' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.infeasible_of_phiOn

/-- info: 'RedstoneFormal.phiOn_strict' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.phiOn_strict

/--
info: 'RedstoneFormal.Geo.g1_of_phiOn_univ' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms RedstoneFormal.Geo.g1_of_phiOn_univ
-- Frontier DP (track T4, docs/frontier_dp_optimal.md)

/-- info: 'RedstoneFormal.Domain.cellSettled_slocal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.cellSettled_slocal

/-- info: 'RedstoneFormal.Domain.settled_glue_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.settled_glue_iff

/-- info: 'RedstoneFormal.Domain.summary_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.summary_exact

/-- info: 'RedstoneFormal.Domain.founded_of_settled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.founded_of_settled

/-- info: 'RedstoneFormal.Domain.settled_relaxed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.settled_relaxed

/-- info: 'RedstoneFormal.Domain.phi_relaxed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.phi_relaxed


/-! ### Block lower bound: OR-closure and counting (docs/block_lower_bound.md) -/

/-- info: 'RedstoneFormal.Domain.pstep_join' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.pstep_join

/-- info: 'RedstoneFormal.Domain.plfp_atoms'' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.plfp_atoms'

/-- info: 'RedstoneFormal.Domain.buildL_lvl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.buildL_lvl

/-- info: 'RedstoneFormal.Domain.buildL_lvlWF' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.buildL_lvlWF

/-- info: 'RedstoneFormal.Domain.bound_of_trace' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.bound_of_trace

/-- info: 'RedstoneFormal.Domain.torch_nor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.torch_nor

/-- info: 'RedstoneFormal.Domain.output_or' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.output_or

/-- info: 'RedstoneFormal.Domain.wire_of_far_torch' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.wire_of_far_torch

/-- info: 'RedstoneFormal.Domain.block_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.block_bound_sound

/-- info: 'RedstoneFormal.Domain.block_bound_staged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.block_bound_staged

/-- info: 'RedstoneFormal.Domain.blockBound_and2' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.blockBound_and2

/-- info: 'RedstoneFormal.Domain.and2_needs_nine_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.and2_needs_nine_blocks

/-- info: 'RedstoneFormal.Domain.xor2_needs_nine_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.xor2_needs_nine_blocks

/-! ### Output wire support block: `Domain/SupportBound.lean` (docs/fast_optimal_a_tier.md) -/

/-- info: 'RedstoneFormal.Domain.lone_repeater' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.lone_repeater

/-- info: 'RedstoneFormal.Domain.block_bound_support' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.block_bound_support

/-- info: 'RedstoneFormal.Domain.block_bound_support_staged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.block_bound_support_staged

/-- info: 'RedstoneFormal.Domain.blockBoundSupp_nand2' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.blockBoundSupp_nand2

/-- info: 'RedstoneFormal.Domain.blockBoundSupp_table2' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.blockBoundSupp_table2

/-- info: 'RedstoneFormal.Domain.nand2_needs_eight_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.nand2_needs_eight_blocks
/-! ## Dominance (optimality-preserving) rules: `Domain/Dominance.lean` -/

/-- info: 'RedstoneFormal.Domain.OptPreserving.budget' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.OptPreserving.budget

/-- info: 'RedstoneFormal.Domain.OptPreserving.min_eq' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.OptPreserving.min_eq

/-- info: 'RedstoneFormal.Domain.OptPreserving.refl' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.OptPreserving.refl

/-- info: 'RedstoneFormal.Domain.OptPreserving.of_descent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.OptPreserving.of_descent

/-- info: 'RedstoneFormal.Domain.OptPreserving.of_strict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.OptPreserving.of_strict

/-- info: 'RedstoneFormal.Domain.OptPreserving.trans' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.OptPreserving.trans

/-- info: 'RedstoneFormal.Domain.OptPreserving.weaken' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.OptPreserving.weaken

/-- info: 'RedstoneFormal.Domain.lex_leader_preserving' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.lex_leader_preserving

/-- info: 'RedstoneFormal.Domain.lex_leader_on' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.lex_leader_on

/-- info: 'RedstoneFormal.Domain.lex_leader_partial' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.lex_leader_partial

/-- info: 'RedstoneFormal.Domain.dominance_pipeline' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.dominance_pipeline

/-- info: 'RedstoneFormal.Domain.bin_lt' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.bin_lt

/-- info: 'RedstoneFormal.Domain.lexLe_iff_bin_le' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.lexLe_iff_bin_le

/-- info: 'RedstoneFormal.Domain.translate_stepHom' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.translate_stepHom

/-- info: 'RedstoneFormal.Domain.translate_surjective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.translate_surjective

/-- info: 'RedstoneFormal.Domain.cellSettled_comp' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.cellSettled_comp

/-- info: 'RedstoneFormal.Domain.settled_comp_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.settled_comp_iff

/-- info: 'RedstoneFormal.Domain.implementsAll_translate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.implementsAll_translate

/-- info: 'RedstoneFormal.Domain.implementsAll_relabel' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.implementsAll_relabel

/-- info: 'RedstoneFormal.Domain.implementsAll_swap_symmetric' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.implementsAll_swap_symmetric

/-- info: 'RedstoneFormal.Domain.cellSettled_iso' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.cellSettled_iso

/-- info: 'RedstoneFormal.Domain.unread_solid_settled_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.unread_solid_settled_iff

/-- info: 'RedstoneFormal.Domain.IsolatedSwap.unread' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.IsolatedSwap.unread

/-- info: 'RedstoneFormal.Domain.isolated_solid_settled_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.isolated_solid_settled_iff

/-- info: 'RedstoneFormal.Domain.implementsAll_remove_unread_solid' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.implementsAll_remove_unread_solid

/-- info: 'RedstoneFormal.Domain.implementsAll_remove_isolated_solid' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.implementsAll_remove_isolated_solid

/-- info: 'RedstoneFormal.Domain.isolatedSwap_removeAt' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.isolatedSwap_removeAt

/-- info: 'RedstoneFormal.Domain.DominanceExamples.e_settled_with_solid' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.DominanceExamples.e_settled_with_solid

/-- info: 'RedstoneFormal.Domain.DominanceExamples.e_unsettled_without_solid' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.DominanceExamples.e_unsettled_without_solid

/-- info: 'RedstoneFormal.Domain.Mirror.dustTarget_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Mirror.dustTarget_mirror

/-- info: 'RedstoneFormal.Domain.Mirror.cellSettled_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Mirror.cellSettled_mirror

/-- info: 'RedstoneFormal.Domain.Mirror.settled_mirror_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Mirror.settled_mirror_iff

/-- info: 'RedstoneFormal.Domain.Mirror.implementsAll_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Mirror.implementsAll_mirror

/-! ## Class-network bound, local facts: `ClassNetwork.lean` (docs/fast_optimal_xor.md) -/

/-- info: 'RedstoneFormal.ClassNetwork.torch_complement' depends on axioms: [propext] -/
#guard_msgs in #print axioms ClassNetwork.torch_complement

/-- info: 'RedstoneFormal.ClassNetwork.support_class_ne' depends on axioms: [propext] -/
#guard_msgs in #print axioms ClassNetwork.support_class_ne

/-- info: 'RedstoneFormal.ClassNetwork.formula_delivers' depends on axioms: [propext] -/
#guard_msgs in #print axioms ClassNetwork.formula_delivers

/-- info: 'RedstoneFormal.ClassNetwork.copy_class' depends on axioms: [propext] -/
#guard_msgs in #print axioms ClassNetwork.copy_class

/-- info: 'RedstoneFormal.ClassNetwork.strong_copy' depends on axioms: [propext] -/
#guard_msgs in #print axioms ClassNetwork.strong_copy

/-- info: 'RedstoneFormal.ClassNetwork.solid_sub' depends on axioms: [propext] -/
#guard_msgs in #print axioms ClassNetwork.solid_sub

/-- info: 'RedstoneFormal.ClassNetwork.merged_dust_sub' depends on axioms: [propext] -/
#guard_msgs in #print axioms ClassNetwork.merged_dust_sub

/-- info: 'RedstoneFormal.ClassNetwork.length_le_of_nodup_subset' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ClassNetwork.length_le_of_nodup_subset

/-- info: 'RedstoneFormal.ClassNetwork.nodes_le_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ClassNetwork.nodes_le_cells

/-! ## Class-level CNF layer: `ClassCnf.lean` (docs/fast_optimal_class_cnf.md) -/

/-- info: 'RedstoneFormal.ClassCnf.implied_optPreserving' does not depend on any axioms -/
#guard_msgs in #print axioms ClassCnf.implied_optPreserving

/-- info: 'RedstoneFormal.ClassCnf.implied_budget' does not depend on any axioms -/
#guard_msgs in #print axioms ClassCnf.implied_budget

/-- info: 'RedstoneFormal.ClassCnf.implied_pair' does not depend on any axioms -/
#guard_msgs in #print axioms ClassCnf.implied_pair

/-- info: 'RedstoneFormal.ClassCnf.nodeLink_canonical' does not depend on any axioms -/
#guard_msgs in #print axioms ClassCnf.nodeLink_canonical

/-- info: 'RedstoneFormal.ClassCnf.nodeLink_iff' does not depend on any axioms -/
#guard_msgs in #print axioms ClassCnf.nodeLink_iff

/-- info: 'RedstoneFormal.ClassCnf.nodeLink_implied' does not depend on any axioms -/
#guard_msgs in #print axioms ClassCnf.nodeLink_implied

/-- info: 'RedstoneFormal.ClassCnf.nodup_map_inj' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms ClassCnf.nodup_map_inj

/-- info: 'RedstoneFormal.ClassCnf.nodup_tagged' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms ClassCnf.nodup_tagged

/-- info: 'RedstoneFormal.ClassCnf.levers_add_nodes_le_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms ClassCnf.levers_add_nodes_le_cells

/-- info: 'RedstoneFormal.ClassCnf.cost_link_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms ClassCnf.cost_link_sound
/-! ## Optimality certificates and library normalisation: `OptCertificate.lean` -/

/-- info: 'RedstoneFormal.OptCert.cnf_unsat_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms OptCert.cnf_unsat_of_check

/-- info: 'RedstoneFormal.OptCert.no_layout_within_budget' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms OptCert.no_layout_within_budget

/-- info: 'RedstoneFormal.OptCert.optimal_of_certificate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms OptCert.optimal_of_certificate

/-- info: 'RedstoneFormal.OptCert.SymEquiv.budget_iff' does not depend on any axioms -/
#guard_msgs in #print axioms OptCert.SymEquiv.budget_iff

/-- info: 'RedstoneFormal.OptCert.SymEquiv.optimal_transport' does not depend on any axioms -/
#guard_msgs in #print axioms OptCert.SymEquiv.optimal_transport

/-- info: 'RedstoneFormal.OptCert.lookup_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms OptCert.lookup_sound

/-- info: 'RedstoneFormal.OptCert.rsum_reflect' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms OptCert.rsum_reflect

/-- info: 'RedstoneFormal.OptCert.boxCost_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms OptCert.boxCost_mirror

/-- info: 'RedstoneFormal.OptCert.implementsAll_mirrorBox' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms OptCert.implementsAll_mirrorBox

/-- info: 'RedstoneFormal.OptCert.sol_mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms OptCert.sol_mirror

/-- info: 'RedstoneFormal.OptCert.phys_budget_mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms OptCert.phys_budget_mirror

/-- info: 'RedstoneFormal.OptCert.phys_budget_relabel' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms OptCert.phys_budget_relabel

/-- info: 'RedstoneFormal.OptCert.mirrorInst_mirrorInst' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms OptCert.mirrorInst_mirrorInst

/-! ## Split refutation certificates (track L0): `XorSplit.lean` -/

/-- info: 'RedstoneFormal.XorSplit.blockClause_eval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.blockClause_eval

/-- info: 'RedstoneFormal.XorSplit.coverCnf_eval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.coverCnf_eval

/-- info: 'RedstoneFormal.XorSplit.cube_of_cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.cube_of_cover

/-- info: 'RedstoneFormal.XorSplit.mem_jobs_plain' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.mem_jobs_plain

/-- info: 'RedstoneFormal.XorSplit.mem_jobs_refined' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.mem_jobs_refined

/-- info: 'RedstoneFormal.XorSplit.leaf_unsat' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.leaf_unsat

/-- info: 'RedstoneFormal.XorSplit.budget_refuted_of_split' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.budget_refuted_of_split

/-- info: 'RedstoneFormal.XorSplit.budget_refuted_of_split_mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.budget_refuted_of_split_mirror

/-- info: 'RedstoneFormal.XorSplit.optimal_of_split' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.optimal_of_split

/-- info: 'RedstoneFormal.XorSplit.xor_sites_length' does not depend on any axioms -/
#guard_msgs in #print axioms XorSplit.xor_sites_length

/-- info: 'RedstoneFormal.XorSplit.xor_groups_length' does not depend on any axioms -/
#guard_msgs in #print axioms XorSplit.xor_groups_length

/-- info: 'RedstoneFormal.XorSplit.xor_sites_once' does not depend on any axioms -/
#guard_msgs in #print axioms XorSplit.xor_sites_once

/-- info: 'RedstoneFormal.XorSplit.yz_groups_cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.yz_groups_cover

/-- info: 'RedstoneFormal.XorSplit.yz_groups_disjoint' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.yz_groups_disjoint

/-- info: 'RedstoneFormal.XorSplit.yz_groups_sub' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms XorSplit.yz_groups_sub
/-! ## Search proof trees (track S0): `SearchSpec.lean`, `SearchCheck.lean` -/

/-- info: 'RedstoneFormal.Search.check_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.check_sound

/-- info: 'RedstoneFormal.Search.checkWith_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.checkWith_sound

/-- info: 'RedstoneFormal.Search.checkAt_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.checkAt_sound

/-- info: 'RedstoneFormal.Search.optimal_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.optimal_of_check

/-- info: 'RedstoneFormal.Search.ext_baseDom' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.ext_baseDom

/-- info: 'RedstoneFormal.Search.Box.cells_nodup' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Box.cells_nodup

/-- info: 'RedstoneFormal.Search.noTorch_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.noTorch_sound

/-- info: 'RedstoneFormal.Search.bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.bound_sound

/-- info: 'RedstoneFormal.Search.inverter132_no_two_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.inverter132_no_two_blocks

/-- info: 'RedstoneFormal.Search.inverter111_none' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.inverter111_none

/-- info: 'RedstoneFormal.Search.pruneUnsupported' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.pruneUnsupported

/-- info: 'RedstoneFormal.Search.forceSupport' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.forceSupport
/-! ## Class-network projection (G0): `Domain/GeoNetwork.lean`, `Domain/GeoProjection.lean` (docs/class_network_projection.md) -/

/-- info: 'RedstoneFormal.Domain.Net.nodup_flatMap_fiber' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Net.nodup_flatMap_fiber

/-- info: 'RedstoneFormal.Domain.Net.exists_min' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Net.exists_min

/-- info: 'RedstoneFormal.Domain.Net.length_filter_lt' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Net.length_filter_lt

/-- info: 'RedstoneFormal.Domain.Net.nodes_le_cost' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Net.nodes_le_cost

/-- info: 'RedstoneFormal.Domain.Net.compress_classNet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Net.compress_classNet

/-- info: 'RedstoneFormal.Domain.Proj.feeds_dust_symm' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.feeds_dust_symm

/-- info: 'RedstoneFormal.Domain.Proj.dust_driven' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.dust_driven

/-- info: 'RedstoneFormal.Domain.Proj.rep_on' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.rep_on

/-- info: 'RedstoneFormal.Domain.Proj.torch_on' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.Proj.torch_on

/-- info: 'RedstoneFormal.Domain.Proj.proj_torch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_torch

/-- info: 'RedstoneFormal.Domain.Proj.proj_attach_one' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_attach_one

/-- info: 'RedstoneFormal.Domain.Proj.proj_under_wf' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_under_wf

/-- info: 'RedstoneFormal.Domain.Proj.proj_strong' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_strong

/-- info: 'RedstoneFormal.Domain.Proj.proj_contrib' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_contrib

/-- info: 'RedstoneFormal.Domain.Proj.proj_dust' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_dust

/-- info: 'RedstoneFormal.Domain.Proj.proj_rep' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_rep

/-- info: 'RedstoneFormal.Domain.Proj.proj_outputs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_outputs

/-- info: 'RedstoneFormal.Domain.Proj.proj_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.proj_count

/-- info: 'RedstoneFormal.Domain.Proj.phys_projects_to_network' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.phys_projects_to_network

/-- info: 'RedstoneFormal.Domain.Proj.phys_projects_to_network_impl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.phys_projects_to_network_impl

/-- info: 'RedstoneFormal.Domain.Proj.class_network_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.class_network_bound_sound

/-- info: 'RedstoneFormal.Domain.Proj.dustUniform_of_no_dust' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.Proj.dustUniform_of_no_dust

/-- info: 'RedstoneFormal.Domain.Proj.wireRanked_of_no_dust' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Proj.wireRanked_of_no_dust

/-! ## Support counting on the class-network projection (G1) -/

/-- info: 'RedstoneFormal.Domain.Supp.dust_on_strong' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Supp.dust_on_strong

/-- info: 'RedstoneFormal.Domain.Supp.proj_support_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Supp.proj_support_count

/-- info: 'RedstoneFormal.Domain.Supp.phys_projects_supported' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Supp.phys_projects_supported

/-- info: 'RedstoneFormal.Domain.Supp.supportPlan_compress' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Supp.supportPlan_compress

/-- info: 'RedstoneFormal.Domain.Supp.class_support_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Supp.class_support_bound_sound

/-! ## Local interference facts (start of G2) -/

/-- info: 'RedstoneFormal.Domain.Local.dust_lit_of_strong_adj' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Local.dust_lit_of_strong_adj

/-- info: 'RedstoneFormal.Domain.Local.dust_lit_of_switch_adj' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Local.dust_lit_of_switch_adj

/-- info: 'RedstoneFormal.Domain.Local.dust_lit_of_torch_adj' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Local.dust_lit_of_torch_adj

/-- info: 'RedstoneFormal.Domain.Local.cross_points' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Local.cross_points

/-- info: 'RedstoneFormal.Domain.Local.cross_dust_powers' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Local.cross_dust_powers

/-- info: 'RedstoneFormal.Domain.Local.wall_torch_dust_window' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Local.wall_torch_dust_window
-- y and xy mirrors of S0 (`Domain/MirrorY.lean`)

/-- info: 'RedstoneFormal.Domain.MirrorY.dustNeighbors_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorY.dustNeighbors_mirror

/-- info: 'RedstoneFormal.Domain.MirrorY.dustTarget_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorY.dustTarget_mirror

/-- info: 'RedstoneFormal.Domain.MirrorY.cellSettled_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorY.cellSettled_mirror

/-- info: 'RedstoneFormal.Domain.MirrorY.settled_mirror_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorY.settled_mirror_iff

/-- info: 'RedstoneFormal.Domain.MirrorY.implementsAll_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorY.implementsAll_mirror

/-- info: 'RedstoneFormal.Domain.MirrorXY.mw_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorXY.mw_eq

/-- info: 'RedstoneFormal.Domain.MirrorXY.settled_mirror_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorXY.settled_mirror_iff

/-- info: 'RedstoneFormal.Domain.MirrorXY.implementsAll_mirror' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MirrorXY.implementsAll_mirror
/-! ## Φ solutions satisfy the projection hypotheses (D10): `Domain/GeoPhiBridge.lean` (docs/class_network_projection.md 8절) -/

/-- info: 'RedstoneFormal.Domain.PhiNet.air_off' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.air_off

/-- info: 'RedstoneFormal.Domain.PhiNet.onSt_phiSel' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.onSt_phiSel

/-- info: 'RedstoneFormal.Domain.PhiNet.cls_phiSel' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.cls_phiSel

/-- info: 'RedstoneFormal.Domain.PhiNet.phiSel_settled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.phiSel_settled

/-- info: 'RedstoneFormal.Domain.PhiNet.physDelivers_phiSel' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiNet.physDelivers_phiSel

/-- info: 'RedstoneFormal.Domain.PhiNet.dustUniform_of_phi' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.dustUniform_of_phi

/-- info: 'RedstoneFormal.Domain.PhiNet.formula_dust_eq' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiNet.formula_dust_eq

/-- info: 'RedstoneFormal.Domain.PhiNet.dust_driver' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.dust_driver

/-- info: 'RedstoneFormal.Domain.PhiNet.wireRanked_of_phi_default' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.wireRanked_of_phi_default

/--
info: 'RedstoneFormal.Domain.PhiNet.phi_projects_to_network_default' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.PhiNet.phi_projects_to_network_default

/--
info: 'RedstoneFormal.Domain.PhiNet.phi_class_network_bound_default' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.PhiNet.phi_class_network_bound_default

/-- info: 'RedstoneFormal.Domain.PhiNet.phi_projects_to_network_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.phi_projects_to_network_merged

/-- info: 'RedstoneFormal.Domain.PhiNet.cx_merged_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.cx_merged_phi

/-- info: 'RedstoneFormal.Domain.PhiNet.cx_conn' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.cx_conn

/-- info: 'RedstoneFormal.Domain.PhiNet.cx_driver_A' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.cx_driver_A

/-- info: 'RedstoneFormal.Domain.PhiNet.cx_not_wireRanked' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiNet.cx_not_wireRanked

/-- info: 'RedstoneFormal.Domain.PhiNet.cx_classes' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiNet.cx_classes
/-! ## Track S1: search core and the list checker (`SearchCore.lean`, `SearchCheckS1.lean`) -/

/-- info: 'RedstoneFormal.Search.Core.propagate_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.propagate_sound

/-- info: 'RedstoneFormal.Search.Core.checkL_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkL_sound

/-- info: 'RedstoneFormal.Search.Core.checkS1_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkS1_sound

/-- info: 'RedstoneFormal.Search.Core.neighbor_spec' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.neighbor_spec

/-- info: 'RedstoneFormal.Search.Core.inverter111_s1' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.inverter111_s1

/-- info: 'RedstoneFormal.Search.Core.dust111_dead' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.dust111_dead

/-! ## Track G2: interference constraints (`Domain/GeoInterfere.lean`) -/

/-- info: 'RedstoneFormal.Domain.Interf.feeds_dust_solid_adj' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.feeds_dust_solid_adj

/-- info: 'RedstoneFormal.Domain.Interf.smask_sub_cls_of_feeds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.smask_sub_cls_of_feeds

/-- info: 'RedstoneFormal.Domain.Interf.torch_under_not_dust_top' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.torch_under_not_dust_top

/-- info: 'RedstoneFormal.Domain.Interf.proj_contribStrong' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.proj_contribStrong

/-- info: 'RedstoneFormal.Domain.Interf.contribStrong_compress' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.contribStrong_compress

/-- info: 'RedstoneFormal.Domain.Interf.proj_support_extra' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.proj_support_extra

/-- info: 'RedstoneFormal.Domain.Interf.proj_torchPlan' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.proj_torchPlan

/-- info: 'RedstoneFormal.Domain.Interf.clashCell_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.clashCell_spec

/-- info: 'RedstoneFormal.Domain.Interf.proj_interference_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.proj_interference_count

/-- info: 'RedstoneFormal.Domain.Interf.phys_projects_interference' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.phys_projects_interference

/-- info: 'RedstoneFormal.Domain.Interf.class_interference_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.class_interference_bound_sound

/-- info: 'RedstoneFormal.Domain.Interf.phi_interference_bound_default' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Interf.phi_interference_bound_default
/-! ## Track S2: quota leaf and lemma certificates (`SearchQuota.lean`, `SearchCheckS2.lean`) -/

/-- info: 'RedstoneFormal.Domain.block_parts_staged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.block_parts_staged

/-- info: 'RedstoneFormal.Domain.quota_alt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.quota_alt

/-- info: 'RedstoneFormal.Search.quotaVal_le_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.quotaVal_le_blocks

/-- info: 'RedstoneFormal.Search.quota_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.quota_sound

/-- info: 'RedstoneFormal.Search.Core.checkT_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkT_sound

/-- info: 'RedstoneFormal.Search.Core.checkS2_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkS2_sound

/-- info: 'RedstoneFormal.Search.Core.inverter132_quota' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.inverter132_quota

/-- info: 'RedstoneFormal.Search.Core.inverter111_lemma' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.inverter111_lemma

/-! ## Track S3: semantic leaf and box-mirror references (`SearchCheckS3.lean`, `SearchMirror.lean`) -/

/-- info: 'RedstoneFormal.Search.Core.det_world' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.det_world

/-- info: 'RedstoneFormal.Search.Core.worldRefuted_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.worldRefuted_sound

/-- info: 'RedstoneFormal.Search.Core.semOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.semOk_sound

/-- info: 'RedstoneFormal.Search.Core.staged_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.staged_box

/-- info: 'RedstoneFormal.Search.Core.realizes_mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.realizes_mirror

/-- info: 'RedstoneFormal.Search.Core.blocks_mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.blocks_mirror

/-- info: 'RedstoneFormal.Search.Core.ExtA.mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.ExtA.mirror

/-- info: 'RedstoneFormal.Search.Core.noSettled_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.noSettled_sound

/-- info: 'RedstoneFormal.Search.Core.clock124_noSettled' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Core.clock124_noSettled

/-- info: 'RedstoneFormal.Search.Core.checkT3_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkT3_sound

/-- info: 'RedstoneFormal.Search.Core.checkS3_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkS3_sound

/-- info: 'RedstoneFormal.Search.Core.copy132_sem' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.copy132_sem

/-- info: 'RedstoneFormal.Search.Core.copy132_lemma' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.copy132_lemma

/-- info: 'RedstoneFormal.Search.Core.inverter211_mref' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.inverter211_mref

/-! ## Track S4: closed-component leaves (`SearchCheckS4.lean`) -/

/-- info: 'RedstoneFormal.Search.Core.cellSettled_restrict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.cellSettled_restrict

/-- info: 'RedstoneFormal.Search.Core.closed_compl' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Core.closed_compl

/-- info: 'RedstoneFormal.Search.Core.cellSettled_mergeB_in' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.cellSettled_mergeB_in

/-- info: 'RedstoneFormal.Search.Core.cellSettled_mergeB_out' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.cellSettled_mergeB_out

/-- info: 'RedstoneFormal.Search.Core.indep_of_closed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.indep_of_closed

/-- info: 'RedstoneFormal.Search.Core.depCount_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.depCount_le

/-- info: 'RedstoneFormal.Search.Core.worldRefuted_sound_of' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.worldRefuted_sound_of

/-- info: 'RedstoneFormal.Search.Core.closedOk_closed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.closedOk_closed

/-- info: 'RedstoneFormal.Search.Core.compOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.compOk_sound

/-- info: 'RedstoneFormal.Search.Core.reach_closed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.reach_closed

/-- info: 'RedstoneFormal.Search.Core.reach_levels' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.reach_levels

/-- info: 'RedstoneFormal.Search.Core.reach_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.reach_blocks

/-- info: 'RedstoneFormal.Search.Core.reachOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.reachOk_sound

/-- info: 'RedstoneFormal.Search.Core.checkT4_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkT4_sound

/-- info: 'RedstoneFormal.Search.Core.checkS4_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkS4_sound

/-- info: 'RedstoneFormal.Search.Core.lever122_cut' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.lever122_cut

/-- info: 'RedstoneFormal.Search.Core.copy132_comp' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.copy132_comp

/-- info: 'RedstoneFormal.Search.Core.lever122_lemma' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.lever122_lemma

/-! ## Track G3: tight layouts and the XOR2 survivors (`Domain/GeoTight.lean`) -/

/-- info: 'RedstoneFormal.Domain.Tight.extra_cell' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.extra_cell

/-- info: 'RedstoneFormal.Domain.Tight.extra_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.extra_cells

/-- info: 'RedstoneFormal.Domain.Tight.nodes_count' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.nodes_count

/-- info: 'RedstoneFormal.Domain.Tight.tight_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.tight_unique

/-- info: 'RedstoneFormal.Domain.Tight.xor_forced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.xor_forced

/-- info: 'RedstoneFormal.Domain.Tight.xor_final' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.xor_final

/-- info: 'RedstoneFormal.Domain.Tight.strong_src' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.strong_src

/-- info: 'RedstoneFormal.Domain.Tight.rep_back' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.rep_back

/-- info: 'RedstoneFormal.Domain.Tight.xor_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.xor_tight_false

/-- info: 'RedstoneFormal.Domain.Tight.xor2_survivor_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.xor2_survivor_bound

/-- info: 'RedstoneFormal.Domain.Tight.phi_xor2_survivor_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight.phi_xor2_survivor_bound

/-! ### Track G4: tight XOR2 node sets beyond the survivors (`Domain/GeoTight4.lean`) -/

/-- info: 'RedstoneFormal.Domain.Tight4.xb_z' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.xb_z

/-- info: 'RedstoneFormal.Domain.Tight4.c_geom_TT' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.c_geom_TT

/-- info: 'RedstoneFormal.Domain.Tight4.xorC_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.xorC_tight_false

/-- info: 'RedstoneFormal.Domain.Tight4.da_geom' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.da_geom

/-- info: 'RedstoneFormal.Domain.Tight4.xorDa_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.xorDa_tight_false

/-- info: 'RedstoneFormal.Domain.Tight4.nodeOf_sw' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.nodeOf_sw

/-- info: 'RedstoneFormal.Domain.Tight4.xorDc_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.xorDc_tight_false

/-- info: 'RedstoneFormal.Domain.Tight4.bound_of_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.bound_of_tight_false

/-- info: 'RedstoneFormal.Domain.Tight4.xorC_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.xorC_bound

/-- info: 'RedstoneFormal.Domain.Tight4.xorDa_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.xorDa_bound

/-- info: 'RedstoneFormal.Domain.Tight4.xorDc_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.xorDc_bound

/-- info: 'RedstoneFormal.Domain.Tight4.phi_xorC_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.phi_xorC_bound

/-- info: 'RedstoneFormal.Domain.Tight4.phi_xorDa_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.phi_xorDa_bound

/-- info: 'RedstoneFormal.Domain.Tight4.phi_xorDc_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight4.phi_xorDc_bound

/-! ### Track G5a: tight XOR2 node sets with `R(5)`/`R(3)` (`Domain/GeoTight5R.lean`) -/

/-- info: 'RedstoneFormal.Domain.Tight5R.HU.odd' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.HU.odd

/-- info: 'RedstoneFormal.Domain.Tight5R.rt_geom_1' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.rt_geom_1

/-- info: 'RedstoneFormal.Domain.Tight5R.rt_geom_2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.rt_geom_2

/-- info: 'RedstoneFormal.Domain.Tight5R.rt_geom' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.rt_geom

/-- info: 'RedstoneFormal.Domain.Tight5R.xorC5_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.xorC5_tight_false

/-- info: 'RedstoneFormal.Domain.Tight5R.xorC3_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.xorC3_tight_false

/-- info: 'RedstoneFormal.Domain.Tight5R.xorC5_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.xorC5_bound

/-- info: 'RedstoneFormal.Domain.Tight5R.xorC3_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.xorC3_bound

/-- info: 'RedstoneFormal.Domain.Tight5R.phi_xorC5_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.phi_xorC5_bound

/-- info: 'RedstoneFormal.Domain.Tight5R.phi_xorC3_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5R.phi_xorC3_bound

/-! ### Track G5b: one spare cell, XOR2 groups A and B (`Domain/GeoTight5AB.lean`) -/

/-- info: 'RedstoneFormal.Domain.Tight5.slack_cell' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.slack_cell

/-- info: 'RedstoneFormal.Domain.Tight5.Slack.t9_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.Slack.t9_false

/-- info: 'RedstoneFormal.Domain.Tight5.Slack.src3_list' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.Slack.src3_list

/-- info: 'RedstoneFormal.Domain.Tight5.half' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.half

/-- info: 'RedstoneFormal.Domain.Tight5.half1' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.half1

/-- info: 'RedstoneFormal.Domain.Tight5.xorB_slack_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorB_slack_false

/-- info: 'RedstoneFormal.Domain.Tight5.xorA_slack_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorA_slack_false

/-- info: 'RedstoneFormal.Domain.Tight5.xorB_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorB_bound

/-- info: 'RedstoneFormal.Domain.Tight5.xorA_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorA_bound

/-- info: 'RedstoneFormal.Domain.Tight5.xorB_set_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorB_set_bound

/-- info: 'RedstoneFormal.Domain.Tight5.xorA_set_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorA_set_bound

/-- info: 'RedstoneFormal.Domain.Tight5.xorBc_set_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorBc_set_bound

/-- info: 'RedstoneFormal.Domain.Tight5.phi_xorB_set_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.phi_xorB_set_bound

/-- info: 'RedstoneFormal.Domain.Tight5.phi_xorBc_set_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.phi_xorBc_set_bound

/-- info: 'RedstoneFormal.Domain.Tight5.phi_xorA_set_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.phi_xorA_set_bound

/-- info: 'RedstoneFormal.Domain.Tight5.tightFree_R5' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.tightFree_R5

/-- info: 'RedstoneFormal.Domain.Tight5.tightFree_R3' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.tightFree_R3

/-- info: 'RedstoneFormal.Domain.Tight5.xorA_set_bound'' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.xorA_set_bound'

/-- info: 'RedstoneFormal.Domain.Tight5.phi_xorA_set_bound'' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight5.phi_xorA_set_bound'
/-! ## Track L2: search-tree certificates in the library (`TreeLibrary.lean`) -/

/-- info: 'RedstoneFormal.Search.Lib.ttInst_periodic' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.ttInst_periodic

/-- info: 'RedstoneFormal.Search.Lib.witWorld_fin' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.witWorld_fin

/-- info: 'RedstoneFormal.Search.Lib.nonAir_fin' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.nonAir_fin

/-- info: 'RedstoneFormal.Search.Lib.witOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.witOk_sound

/-- info: 'RedstoneFormal.Search.Lib.isOpt_of' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Lib.isOpt_of

/-- info: 'RedstoneFormal.Search.Lib.treeEntry2_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.treeEntry2_sound

/-- info: 'RedstoneFormal.Search.Lib.treeEntry3_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.treeEntry3_sound

/-- info: 'RedstoneFormal.Search.Lib.isOpt_mirror_witness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.isOpt_mirror_witness

/-- info: 'RedstoneFormal.Search.Lib.testBit_pack' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.testBit_pack

/-- info: 'RedstoneFormal.Search.Lib.pack_lt' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.pack_lt

/-- info: 'RedstoneFormal.Search.Lib.testBit_permIn' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.testBit_permIn

/-- info: 'RedstoneFormal.Search.Lib.permIn_lt' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.permIn_lt

/-- info: 'RedstoneFormal.Search.Lib.realizes_relabel' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.realizes_relabel

/-- info: 'RedstoneFormal.Search.Lib.permOk_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.permOk_spec

/-- info: 'RedstoneFormal.Search.Lib.permIn_permIn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.permIn_permIn

/-- info: 'RedstoneFormal.Search.Lib.relabel_relabel' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.relabel_relabel

/-- info: 'RedstoneFormal.Search.Lib.isOpt_relabel' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.isOpt_relabel

/-- info: 'RedstoneFormal.Search.Lib.permIn_mod' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.permIn_mod

/-- info: 'RedstoneFormal.Search.Lib.ttInst_relabel' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.ttInst_relabel

/-- info: 'RedstoneFormal.Search.Lib.ttLookup_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.ttLookup_sound

/-- info: 'RedstoneFormal.Search.Lib.ttQuery3_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.ttQuery3_sound

/-- info: 'RedstoneFormal.Search.Lib.relabel_andNot' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Lib.relabel_andNot

/-- info: 'RedstoneFormal.Search.Lib.permOk_swap' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Lib.permOk_swap

/-- info: 'RedstoneFormal.Search.Lib.inverter132_entry' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.inverter132_entry

/-- info: 'RedstoneFormal.Search.Lib.inverter132_isOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Lib.inverter132_isOpt
-- Φ closed under the box mirrors (`Domain/PhiMirror.lean`, track T3b)

/-- info: 'RedstoneFormal.Domain.PhiMirror.eagerPhi_map' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirror.eagerPhi_map

/-- info: 'RedstoneFormal.Domain.PhiMirror.timing_map' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirror.timing_map

/-- info: 'RedstoneFormal.Domain.PhiMirror.founded_strong_map' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirror.founded_strong_map

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.feeds_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.feeds_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.hard_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.hard_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.strong_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.strong_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.toElectrical_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.toElectrical_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.kindsOf_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.kindsOf_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.torchesOf_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.torchesOf_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.support_img' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.support_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.dustCovered_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.dustCovered_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.noRepeaterLock_img' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.noRepeaterLock_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.HInv.noSwitchSide_img' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirror.HInv.noSwitchSide_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.PhiSol.map' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.PhiSol.map

/-- info: 'RedstoneFormal.Domain.PhiMirror.phiSet_map' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.phiSet_map

/-- info: 'RedstoneFormal.Domain.PhiMirror.mirrorX_img' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.mirrorX_img

/-- info: 'RedstoneFormal.Domain.PhiMirror.freePins_map_x' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.freePins_map_x

/-- info: 'RedstoneFormal.Domain.PhiMirror.freePins_map_y' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.freePins_map_y

/-- info: 'RedstoneFormal.Domain.PhiMirror.freePins_map_xy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.freePins_map_xy

/-- info: 'RedstoneFormal.Domain.PhiMirror.phiSet_closed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.phiSet_closed

/-- info: 'RedstoneFormal.Domain.PhiMirror.blocks_mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.blocks_mirror

/-- info: 'RedstoneFormal.Domain.PhiMirror.mirror_rule_preserving' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.mirror_rule_preserving

/-- info: 'RedstoneFormal.Domain.PhiMirror.mirror_rule_budget' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirror.mirror_rule_budget
/-! ## Merged-mode class network without `WireRanked` (D10b): `Domain/GeoMergedNet.lean` (docs/class_network_projection.md 9절) -/

/-- info: 'RedstoneFormal.Domain.MergedNet.classNetM_of_classNet' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.MergedNet.classNetM_of_classNet

/-- info: 'RedstoneFormal.Domain.MergedNet.classNet_of_classNetM_default' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.MergedNet.classNet_of_classNetM_default

/-- info: 'RedstoneFormal.Domain.MergedNet.compress_classNetM' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.compress_classNetM

/-- info: 'RedstoneFormal.Domain.MergedNet.contribStrong_compressM' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.contribStrong_compressM

/-- info: 'RedstoneFormal.Domain.MergedNet.dust_reaches_driver' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.dust_reaches_driver

/-- info: 'RedstoneFormal.Domain.MergedNet.weak_dust' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.weak_dust

/-- info: 'RedstoneFormal.Domain.MergedNet.gate_driver' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.gate_driver

/-- info: 'RedstoneFormal.Domain.MergedNet.proj_contrib_m' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.proj_contrib_m

/-- info: 'RedstoneFormal.Domain.MergedNet.proj_dust_m' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.proj_dust_m

/-- info: 'RedstoneFormal.Domain.MergedNet.proj_contribStrong_m' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.proj_contribStrong_m

/--
info: 'RedstoneFormal.Domain.MergedNet.phys_projects_to_merged_network' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.MergedNet.phys_projects_to_merged_network

/--
info: 'RedstoneFormal.Domain.MergedNet.phys_projects_merged_interference' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.MergedNet.phys_projects_merged_interference

/--
info: 'RedstoneFormal.Domain.MergedNet.merged_interference_bound_sound' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.MergedNet.merged_interference_bound_sound

/-- info: 'RedstoneFormal.Domain.MergedNet.merged_support_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.merged_support_bound_sound

/--
info: 'RedstoneFormal.Domain.MergedNet.merged_class_network_bound_sound' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.MergedNet.merged_class_network_bound_sound

/--
info: 'RedstoneFormal.Domain.MergedNet.phi_projects_to_merged_network' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.MergedNet.phi_projects_to_merged_network

/--
info: 'RedstoneFormal.Domain.MergedNet.phi_class_network_bound_merged' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.MergedNet.phi_class_network_bound_merged

/--
info: 'RedstoneFormal.Domain.MergedNet.phi_interference_bound_merged' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.MergedNet.phi_interference_bound_merged

/-- info: 'RedstoneFormal.Domain.MergedNet.cx_leverList' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.cx_leverList

/-- info: 'RedstoneFormal.Domain.MergedNet.cx_dustUniform' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.cx_dustUniform

/-- info: 'RedstoneFormal.Domain.MergedNet.cx_projects_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.MergedNet.cx_projects_merged

/-! Track V-CNF: the encoder mirror and the final-CNF trace checker (`docs/cnf_grounding_check.md`). -/

/-- info: 'RedstoneFormal.CnfGround.F.flatten_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.F.flatten_spec

/-- info: 'RedstoneFormal.CnfGround.F.eval_junction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.F.eval_junction

/-- info: 'RedstoneFormal.CnfGround.F.eval_neg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.F.eval_neg

/-- info: 'RedstoneFormal.CnfGround.childLits_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.childLits_spec

/-- info: 'RedstoneFormal.CnfGround.litVal_litOf' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.litVal_litOf

/-- info: 'RedstoneFormal.CnfGround.normClause_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.normClause_sound

/-- info: 'RedstoneFormal.CnfGround.require_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.require_sound

/-- info: 'RedstoneFormal.CnfGround.cardValid_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.cardValid_sound

/-- info: 'RedstoneFormal.CnfGround.checkTrace_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.checkTrace_sound

/-- info: 'RedstoneFormal.CnfGround.expectedFinal_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.expectedFinal_sound

/-- info: 'RedstoneFormal.CnfGround.resolve_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.resolve_sound

/-- info: 'RedstoneFormal.CnfGround.itemClauses_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.itemClauses_sound

/-- info: 'RedstoneFormal.CnfGround.families_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.families_sound

/-- info: 'RedstoneFormal.CnfGround.check_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.check_sound

/-- info: 'RedstoneFormal.CnfGround.no_valuation_of_lrat' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.no_valuation_of_lrat

/-- info: 'RedstoneFormal.CnfGround.decl_hold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.decl_hold

/-- info: 'RedstoneFormal.CnfGround.fits_of_phi' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.fits_of_phi

/-- info: 'RedstoneFormal.CnfGround.early_hold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.early_hold

/-- info: 'RedstoneFormal.CnfGround.late_live' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.late_live

/-- info: 'RedstoneFormal.CnfGround.no_phi_layout_of_lrat' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.no_phi_layout_of_lrat

/-- info: 'RedstoneFormal.CnfGround.no_phi_layout_of_lrat_wf' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.no_phi_layout_of_lrat_wf

/-! ## V-CNF3: `LateHold` proved, the lex-leader part of `Vocab` dropped (`CnfLate.lean`, `CnfVocab.lean`) -/

/-- info: 'RedstoneFormal.CnfGround.mem_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.mem_cells

/-- info: 'RedstoneFormal.CnfGround.contrib_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.contrib_sound

/-- info: 'RedstoneFormal.CnfGround.contrib_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.contrib_complete

/-- info: 'RedstoneFormal.CnfGround.feedTuples_eval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.feedTuples_eval

/-- info: 'RedstoneFormal.CnfGround.feedTuples_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.feedTuples_complete

/-- info: 'RedstoneFormal.CnfGround.late_hold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.late_hold

/-- info: 'RedstoneFormal.CnfGround.lateHold_of_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.lateHold_of_phi

/-- info: 'RedstoneFormal.CnfGround.no_phi_layout_of_lrat_wf'' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.no_phi_layout_of_lrat_wf'

/-- info: 'RedstoneFormal.CnfGround.VocabCore.map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.VocabCore.map

/-- info: 'RedstoneFormal.CnfGround.cost_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.cost_map

/-- info: 'RedstoneFormal.CnfGround.phiInst_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.phiInst_map

/-- info: 'RedstoneFormal.CnfGround.lexLe_get' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.lexLe_get

/-- info: 'RedstoneFormal.CnfGround.mirrorLex_of_key' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.mirrorLex_of_key

/-- info: 'RedstoneFormal.CnfGround.exists_mirrorLex' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.exists_mirrorLex

/-- info: 'RedstoneFormal.CnfGround.within_iff_mirrorLex' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.within_iff_mirrorLex

/-- info: 'RedstoneFormal.CnfGround.no_phiInst_of_lrat' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CnfGround.no_phiInst_of_lrat
/-! ## Fast S3 checker (`SearchCheckFast.lean`) -/

/-- info: 'RedstoneFormal.Search.Fast.parAll_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.parAll_sound

/-- info: 'RedstoneFormal.Search.Fast.propagateA_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.propagateA_eq

/-- info: 'RedstoneFormal.Search.Fast.cells_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.cells_eq

/-- info: 'RedstoneFormal.Search.Fast.quotaA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.quotaA_eq

/-- info: 'RedstoneFormal.Search.Fast.detOkA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.detOkA_eq

/-- info: 'RedstoneFormal.Search.Fast.maskKindF_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.maskKindF_eq

/-- info: 'RedstoneFormal.Search.Fast.semA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.semA_eq

/-- info: 'RedstoneFormal.Search.Fast.chk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.chk_sound

/-- info: 'RedstoneFormal.Search.Fast.lemmas_refuted' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.lemmas_refuted

/-- info: 'RedstoneFormal.Search.Fast.checkFast_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Fast.checkFast_sound

/-! ## Track G-merged: merged-mode XOR2 survivors and the 14-block witness (`Domain/GeoTightMerged.lean`) -/

/-- info: 'RedstoneFormal.Domain.TightM.xor_tight_false_h' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.xor_tight_false_h

/-- info: 'RedstoneFormal.Domain.TightM.xor2_survivor_bound_h' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.xor2_survivor_bound_h

/-- info: 'RedstoneFormal.Domain.TightM.phi_xor2_survivor_bound_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.phi_xor2_survivor_bound_merged

/-- info: 'RedstoneFormal.Domain.TightM.Witness.mx_support' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.Witness.mx_support

/-- info: 'RedstoneFormal.Domain.TightM.Witness.mx_settled' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.Witness.mx_settled

/-- info: 'RedstoneFormal.Domain.TightM.Witness.mx_gateAcyclic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.Witness.mx_gateAcyclic

/-- info: 'RedstoneFormal.Domain.TightM.Witness.mx_merged_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.Witness.mx_merged_phi

/-- info: 'RedstoneFormal.Domain.TightM.Witness.mx_blocks' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.TightM.Witness.mx_blocks

/-- info: 'RedstoneFormal.Domain.TightM.Witness.mx_xor' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.Witness.mx_xor

/-- info: 'RedstoneFormal.Domain.TightM.Witness.mx_levers' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightM.Witness.mx_levers
-- Φ mirror-closure trust items (`Domain/PhiMirrorTrust.lean`, track T3c)

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.phiSet_restrict_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.phiSet_restrict_iff

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.split_budget' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.split_budget

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.split_refutes' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.split_refutes

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.leaderClosed_of_optPreserving' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.leaderClosed_of_optPreserving

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.yzRestrict_map_x' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.yzRestrict_map_x

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.yzRestrict_map_y' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.yzRestrict_map_y

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.yzRestrict_map_xy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.yzRestrict_map_xy

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.yzGroups_cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.yzGroups_cover

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.xor_sites_fixed' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.xor_sites_fixed

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.xor_groups_x_fixed' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.xor_groups_x_fixed

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.xor_groups_y_paired' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.xor_groups_y_paired

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.xor_groups_y_moved' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.xor_groups_y_moved

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.xor_groups_xy_paired' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.xor_groups_xy_paired

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.xor_groups_xy_moved' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.xor_groups_xy_moved

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.xor_zgroups_fixed' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.xor_zgroups_fixed

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.chainSat_iff_lexLe' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.chainSat_iff_lexLe

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.lexLe_filter' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.lexLe_filter

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.chainSat_iff_key' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.chainSat_iff_key

/--
info: 'RedstoneFormal.Domain.PhiMirrorTrust.rust_mirror_rule_preserving' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.rust_mirror_rule_preserving

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.leaderClosed_free' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.leaderClosed_free

/-- info: 'RedstoneFormal.Domain.PhiMirrorTrust.yz_split_refutes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.PhiMirrorTrust.yz_split_refutes

/-! ## Track L2b: Φ optimum of search-tree entries (`TreeLibraryPhi.lean`) -/

/-- info: 'RedstoneFormal.Search.LibPhi.boxIn_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.boxIn_iff

/-- info: 'RedstoneFormal.Search.LibPhi.rsum_eq_sum' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.rsum_eq_sum

/-- info: 'RedstoneFormal.Search.LibPhi.filter_flatMap_length' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.filter_flatMap_length

/-- info: 'RedstoneFormal.Search.LibPhi.nonAir_eq' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.nonAir_eq

/-- info: 'RedstoneFormal.Search.LibPhi.blocks_eq_phiBlocks' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.blocks_eq_phiBlocks

/-- info: 'RedstoneFormal.Search.LibPhi.map_finRange_get' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.map_finRange_get

/-- info: 'RedstoneFormal.Search.LibPhi.decode_switch' does not depend on any axioms -/
#guard_msgs in #print axioms Search.LibPhi.decode_switch

/-- info: 'RedstoneFormal.Search.LibPhi.outB_of_outCell'' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.outB_of_outCell'

/-- info: 'RedstoneFormal.Search.LibPhi.ttOn_out' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.ttOn_out

/-- info: 'RedstoneFormal.Search.LibPhi.phi_air' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.phi_air

/-- info: 'RedstoneFormal.Search.LibPhi.phi_fin' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phi_fin

/-- info: 'RedstoneFormal.Search.LibPhi.phi_class_lt' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.phi_class_lt

/-- info: 'RedstoneFormal.Search.LibPhi.phiAcyclic_gate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiAcyclic_gate

/-- info: 'RedstoneFormal.Search.LibPhi.phi_input_congr' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phi_input_congr

/-- info: 'RedstoneFormal.Search.LibPhi.obsAt_decode' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.obsAt_decode

/-- info: 'RedstoneFormal.Search.LibPhi.realizes_of_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.realizes_of_phi

/-- info: 'RedstoneFormal.Search.LibPhi.realizes_of_phiAdm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.realizes_of_phiAdm

/-- info: 'RedstoneFormal.Search.LibPhi.noPhi_of_noLayout' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.noPhi_of_noLayout

/-- info: 'RedstoneFormal.Search.LibPhi.phi_lower_of_isOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phi_lower_of_isOpt

/-- info: 'RedstoneFormal.Search.LibPhi.decodeKind_toKind' does not depend on any axioms -/
#guard_msgs in #print axioms Search.LibPhi.decodeKind_toKind

/-- info: 'RedstoneFormal.Search.LibPhi.decode_witKappa' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.decode_witKappa

/-- info: 'RedstoneFormal.Search.LibPhi.stageOf_eq' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.stageOf_eq

/-- info: 'RedstoneFormal.Search.LibPhi.toKind_switch' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.toKind_switch

/-- info: 'RedstoneFormal.Search.LibPhi.simGates_arr' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.simGates_arr

/-- info: 'RedstoneFormal.Search.LibPhi.simulate_level_out' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.simulate_level_out

/-- info: 'RedstoneFormal.Search.LibPhi.physPw_air' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.physPw_air

/-- info: 'RedstoneFormal.Search.LibPhi.kinds_phys' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.kinds_phys

/-- info: 'RedstoneFormal.Search.LibPhi.mem_nonAir' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.mem_nonAir

/-- info: 'RedstoneFormal.Search.LibPhi.noLock_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.noLock_of_check

/-- info: 'RedstoneFormal.Search.LibPhi.noSwitchSide_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.noSwitchSide_of_check

/-- info: 'RedstoneFormal.Search.LibPhi.repeaterBox_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.repeaterBox_of_check

/-- info: 'RedstoneFormal.Search.LibPhi.boundary_of_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.boundary_of_check

/-- info: 'RedstoneFormal.Search.LibPhi.phiAdm_of_checks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiAdm_of_checks

/-- info: 'RedstoneFormal.Search.LibPhi.mem_switches_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.mem_switches_iff

/-- info: 'RedstoneFormal.Search.LibPhi.phiWitOkσ_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiWitOkσ_sound

/-- info: 'RedstoneFormal.Search.LibPhi.phiWitOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiWitOk_sound

/-- info: 'RedstoneFormal.Search.LibPhi.phiOpt_of' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOpt_of

/-- info: 'RedstoneFormal.Search.LibPhi.phiOpt_of_treeEntry' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOpt_of_treeEntry

/-- info: 'RedstoneFormal.Search.LibPhi.phiOpt_of_treeEntry2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOpt_of_treeEntry2

/-- info: 'RedstoneFormal.Search.LibPhi.phiOpt_of_query' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOpt_of_query

/-- info: 'RedstoneFormal.Search.LibPhi.phiEntryOk3_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiEntryOk3_sound

/-- info: 'RedstoneFormal.Search.LibPhi.testBit_pack_range' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.testBit_pack_range

/-- info: 'RedstoneFormal.Search.LibPhi.phi_default_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phi_default_exact

/-- info: 'RedstoneFormal.Search.LibPhi.phiOpt_default_of_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOpt_default_of_exact

/-- info: 'RedstoneFormal.Search.LibPhi.noExact_of_noLayout' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.noExact_of_noLayout

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_settled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_settled

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_violation' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_violation

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_not_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_not_exact

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_not_default_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_not_default_phi

/-- info: 'RedstoneFormal.Search.LibPhi.interior_lever_not_phi' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.interior_lever_not_phi

/-- info: 'RedstoneFormal.Search.LibPhi.inverter132_phiWit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.inverter132_phiWit

/-- info: 'RedstoneFormal.Search.LibPhi.inverter132_phiWit_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.inverter132_phiWit_merged

/-- info: 'RedstoneFormal.Search.LibPhi.inverter132_phiOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.inverter132_phiOpt

/-- info: 'RedstoneFormal.Search.LibPhi.inverter132_phiOpt_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.inverter132_phiOpt_merged

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_phiWit_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_phiWit_merged

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_entry' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_entry

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_phiOpt_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_phiOpt_merged

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_phiWit_default_fails' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_phiWit_default_fails

/-- info: 'RedstoneFormal.Search.LibPhi.exists_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.exists_exact

/-- info: 'RedstoneFormal.Search.LibPhi.exact_unique' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.exact_unique

/-- info: 'RedstoneFormal.Search.LibPhi.exact_pred' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.exact_pred

/-- info: 'RedstoneFormal.Search.LibPhi.exact_chain' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.exact_chain

/-- info: 'RedstoneFormal.Search.LibPhi.reach14_of_reach' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.reach14_of_reach

/-- info: 'RedstoneFormal.Search.LibPhi.eagerPhi_comap' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.eagerPhi_comap

/-- info: 'RedstoneFormal.Search.LibPhi.reach_of_conn' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.reach_of_conn

/-- info: 'RedstoneFormal.Search.LibPhi.reach_of_rank' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.reach_of_rank

/-- info: 'RedstoneFormal.Search.LibPhi.phiAdm_of_L' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiAdm_of_L

/-- info: 'RedstoneFormal.Search.LibPhi.phiAdmL_of_phiAdm' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.LibPhi.phiAdmL_of_phiAdm

/-- info: 'RedstoneFormal.Search.LibPhi.phiOptL_of' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOptL_of

/-- info: 'RedstoneFormal.Search.LibPhi.phiOptL_of_treeEntry' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOptL_of_treeEntry

/-- info: 'RedstoneFormal.Search.LibPhi.cfgDefault_rankOn' does not depend on any axioms -/
#guard_msgs in #print axioms Search.LibPhi.cfgDefault_rankOn

/-- info: 'RedstoneFormal.Search.LibPhi.inverter132_phiOptL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.inverter132_phiOptL

/-- info: 'RedstoneFormal.Search.LibPhi.nand8_phiOptL_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.nand8_phiOptL_merged

/-- info: 'RedstoneFormal.Search.LibPhi.noLayout_of_isOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.noLayout_of_isOpt

/-- info: 'RedstoneFormal.Search.LibPhi.phiOptL_of_query' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiOptL_of_query

/-- info: 'RedstoneFormal.Search.LibPhi.phiModeOf_ok' does not depend on any axioms -/
#guard_msgs in #print axioms Search.LibPhi.phiModeOf_ok

/-- info: 'RedstoneFormal.Search.LibPhi.phiModeOf_reach' does not depend on any axioms -/
#guard_msgs in #print axioms Search.LibPhi.phiModeOf_reach

/-- info: 'RedstoneFormal.Search.LibPhi.phiQueryOk3_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.LibPhi.phiQueryOk3_sound

/-! ## Track S5: exact-layout leaves (`SearchCheckS5.lean`) -/

/-- info: 'RedstoneFormal.Search.Core.noExact_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Core.noExact_iff

/-- info: 'RedstoneFormal.Search.Core.exactLayout_of_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.exactLayout_of_phi

/-- info: 'RedstoneFormal.Search.Core.not_exact_of_violAt' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.not_exact_of_violAt

/-- info: 'RedstoneFormal.Search.Core.xStateOk_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.xStateOk_sound

/-- info: 'RedstoneFormal.Search.Core.xsemOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.xsemOk_sound

/-- info: 'RedstoneFormal.Search.Core.feeds_src_ne_air' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Core.feeds_src_ne_air

/-- info: 'RedstoneFormal.Search.Core.feeds_dust_rb' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.feeds_dust_rb

/-- info: 'RedstoneFormal.Search.Core.viol_transfer' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.viol_transfer

/-- info: 'RedstoneFormal.Search.Core.xcompOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.xcompOk_sound

/-- info: 'RedstoneFormal.Search.Core.switch_of_kindIdx' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Core.switch_of_kindIdx

/-- info: 'RedstoneFormal.Search.Core.switch_of_leverM' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.switch_of_leverM

/-- info: 'RedstoneFormal.Search.Core.feeds_of_linkOk' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.feeds_of_linkOk

/-- info: 'RedstoneFormal.Search.Core.chain_lit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.chain_lit

/-- info: 'RedstoneFormal.Search.Core.lit_of_lever' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.lit_of_lever

/-- info: 'RedstoneFormal.Search.Core.walk_lit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.walk_lit

/-- info: 'RedstoneFormal.Search.Core.lever_cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.lever_cover

/-- info: 'RedstoneFormal.Search.Core.bits_distinct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.bits_distinct

/-- info: 'RedstoneFormal.Search.Core.xdrvOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.xdrvOk_sound

/-- info: 'RedstoneFormal.Search.Core.checkT5_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkT5_sound

/-- info: 'RedstoneFormal.Search.Core.runLemmas5_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.runLemmas5_sound

/-- info: 'RedstoneFormal.Search.Core.checkS5_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.checkS5_sound

/-- info: 'RedstoneFormal.Search.Core.phiOpt_default_of_checkS5' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.phiOpt_default_of_checkS5

/-- info: 'RedstoneFormal.Search.Core.or132_allRel' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Core.or132_allRel

/-- info: 'RedstoneFormal.Search.Core.or132_xdrv' depends on axioms: [propext] -/
#guard_msgs in #print axioms Search.Core.or132_xdrv

/-- info: 'RedstoneFormal.Search.Core.or132_lemma' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.Core.or132_lemma
/-! ## Track W: witnesses from enumerator survivors (`Domain/SurvivorWitness.lean`) -/

/--
info: 'RedstoneFormal.Domain.SurvivorWitness.Wit.certified_of_check' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.SurvivorWitness.Wit.certified_of_check

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.xor14_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.xor14_certified

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.xnor15_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.xnor15_certified

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.and3_12_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.and3_12_certified

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.mux17_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.mux17_certified

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.muxD18_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.muxD18_certified

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.xorAuto14_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.xorAuto14_certified

/-! ## Track W2: dust wires and default-Φ survivor witnesses (`Domain/SurvivorWitness.lean`, `Domain/SurvivorWitnessPhi.lean`) -/

/--
info: 'RedstoneFormal.Domain.SurvivorWitness.WitL.certified_of_check' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.SurvivorWitness.WitL.certified_of_check

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.wireInv_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.wireInv_certified

/-- info: 'RedstoneFormal.Domain.SurvivorWitness.wireInv_needs_levels' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.SurvivorWitness.wireInv_needs_levels

/-- info: 'RedstoneFormal.Domain.SurvivorWitnessPhi.muxD18_same' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.SurvivorWitnessPhi.muxD18_same

/--
info: 'RedstoneFormal.Domain.SurvivorWitnessPhi.muxD18_phiWit_fails' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Domain.SurvivorWitnessPhi.muxD18_phiWit_fails

/-- info: 'RedstoneFormal.Domain.SurvivorWitnessPhi.muxD18b_certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitnessPhi.muxD18b_certified

/-- info: 'RedstoneFormal.Domain.SurvivorWitnessPhi.muxD18b_same' does not depend on any axioms -/
#guard_msgs in #print axioms Domain.SurvivorWitnessPhi.muxD18b_same

/-- info: 'RedstoneFormal.Domain.SurvivorWitnessPhi.muxD18b_phiWit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitnessPhi.muxD18b_phiWit

/-- info: 'RedstoneFormal.Domain.SurvivorWitnessPhi.muxD18b_phiAdm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.SurvivorWitnessPhi.muxD18b_phiAdm
/-! ## Track G-cert: class-network bound certificates (`Domain/GeoCert.lean`, `Domain/GeoCertBound.lean`) -/

/-- info: 'RedstoneFormal.Domain.GeoCert.rawRk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.rawRk_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.rawUr_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.rawUr_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.rawGl_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.rawGl_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.valid_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.valid_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.witnesses' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.witnesses

/-- info: 'RedstoneFormal.Domain.GeoCert.leaf_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.leaf_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.check_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.check_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.check_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.check_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.phys_cert_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.phys_cert_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.phi_cert_bound_default' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.phi_cert_bound_default

/-- info: 'RedstoneFormal.Domain.GeoCert.blockA_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.blockA_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.effNeg_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.effNeg_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.checkCertFast_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.checkCertFast_eq

/-- info: 'RedstoneFormal.Domain.GeoCert.checkFast_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.checkFast_sound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.and2_default_b9_check' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.and2_default_b9_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.and2_default_b9_bound' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.and2_default_b9_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.and2_merged_b9_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.and2_merged_b9_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.and2_merged_b9_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.and2_merged_b9_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nand2_default_b9_check' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nand2_default_b9_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nand2_default_b9_bound' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nand2_default_b9_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nand2_merged_b8_check' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nand2_merged_b8_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nand2_merged_b8_bound' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nand2_merged_b8_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nor2_default_b4_check' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nor2_default_b4_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nor2_default_b4_bound' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nor2_default_b4_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nor2_merged_b4_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nor2_merged_b4_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.nor2_merged_b4_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.nor2_merged_b4_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.not_default_b3_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.not_default_b3_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.not_default_b3_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.not_default_b3_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.not_merged_b3_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.not_merged_b3_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.not_merged_b3_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.not_merged_b3_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.or2_default_b4_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.or2_default_b4_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.or2_default_b4_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.or2_default_b4_bound

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.or2_merged_b4_check' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.or2_merged_b4_check

/-- info: 'RedstoneFormal.Domain.GeoCert.Examples.or2_merged_b4_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert.Examples.or2_merged_b4_bound

/-! ## Track G-cert2: survivor leaves and stronger obligations (`Domain/GeoCert2.lean`, `Domain/GeoCert2Tight.lean`) -/

/-- info: 'RedstoneFormal.Domain.GeoCert2.csA_ranked' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.csA_ranked

/-- info: 'RedstoneFormal.Domain.GeoCert2.blockA_ranked' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.blockA_ranked

/-- info: 'RedstoneFormal.Domain.GeoCert2.rkX_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.rkX_sound

/-- info: 'RedstoneFormal.Domain.GeoCert2.validX_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.validX_sound

/-- info: 'RedstoneFormal.Domain.GeoCert2.check2_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.check2_sound

/-- info: 'RedstoneFormal.Domain.GeoCert2.check_nodes_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.check_nodes_sound

/-- info: 'RedstoneFormal.Domain.GeoCert2.checkCert2Fast_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.checkCert2Fast_eq

/-- info: 'RedstoneFormal.Domain.GeoCert2.xorRules_hold' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.xorRules_hold

/-- info: 'RedstoneFormal.Domain.GeoCert2.phi_cert_bound_default'' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.phi_cert_bound_default'

/-- info: 'RedstoneFormal.Domain.GeoCert2.classNet_widen' depends on axioms: [propext] -/
#guard_msgs in #print axioms Domain.GeoCert2.classNet_widen

/-- info: 'RedstoneFormal.Domain.GeoCert2.check_sound_m' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.check_sound_m

/-- info: 'RedstoneFormal.Domain.GeoCert2.phi_cert_bound_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.phi_cert_bound_merged

/-- info: 'RedstoneFormal.Domain.GeoCert2.phi_cert2_bound_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.GeoCert2.phi_cert2_bound_merged

/-- info: 'RedstoneFormal.Domain.TightBB.xorBB_tight_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightBB.xorBB_tight_false

/-- info: 'RedstoneFormal.Domain.TightBB.xorBB_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightBB.xorBB_bound

/-- info: 'RedstoneFormal.Domain.TightBB.phi_xorBB_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.TightBB.phi_xorBB_bound
/-! ## Track S6: fast S5 checker on pre-order bytes (`SearchCheckFastS5.lean`) -/

/-- info: 'RedstoneFormal.Search.FastS5.allowA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.allowA_eq

/-- info: 'RedstoneFormal.Search.FastS5.countA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.countA_eq

/-- info: 'RedstoneFormal.Search.FastS5.closedOkF_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.closedOkF_eq

/-- info: 'RedstoneFormal.Search.FastS5.kindsKF_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.kindsKF_eq

/-- info: 'RedstoneFormal.Search.FastS5.swCountF_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.swCountF_eq

/-- info: 'RedstoneFormal.Search.FastS5.compA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.compA_eq

/-- info: 'RedstoneFormal.Search.FastS5.xStateOkF_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.xStateOkF_eq

/-- info: 'RedstoneFormal.Search.FastS5.xsemA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.xsemA_eq

/-- info: 'RedstoneFormal.Search.FastS5.xcompA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.xcompA_eq

/-- info: 'RedstoneFormal.Search.FastS5.ext_arr' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.ext_arr

/-- info: 'RedstoneFormal.Search.FastS5.leafB_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.leafB_sound

/-- info: 'RedstoneFormal.Search.FastS5.chkB_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.chkB_sound

/-- info: 'RedstoneFormal.Search.FastS5.lemmasB_refuted' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.lemmasB_refuted

/-- info: 'RedstoneFormal.Search.FastS5.checkFastS5_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.checkFastS5_sound

/-- info: 'RedstoneFormal.Search.FastS5.phiOpt_default_of_checkFastS5' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.phiOpt_default_of_checkFastS5

/-- info: 'RedstoneFormal.Search.FastS5.maskFn_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.maskFn_eq

/-- info: 'RedstoneFormal.Search.FastS5.binInst_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.binInst_eq

/--
info: 'RedstoneFormal.Search.FastS5.phiOpt_default_of_checkFastS5_bin' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Search.FastS5.phiOpt_default_of_checkFastS5_bin

/-- info: 'RedstoneFormal.Search.FastS5.nand9_phiWit_default' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.nand9_phiWit_default

/-- info: 'RedstoneFormal.Search.FastS5.nand9_phiOpt_default' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Search.FastS5.nand9_phiOpt_default
/-! ### Track G6: general-list slack bounds for XOR2 (`Domain/GeoTight6.lean`) -/

/-- info: 'RedstoneFormal.Domain.Tight6.xorA_gen_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight6.xorA_gen_bound

/-- info: 'RedstoneFormal.Domain.Tight6.xorBc_gen_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight6.xorBc_gen_bound

/-- info: 'RedstoneFormal.Domain.Tight6.phi_xorA_gen_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight6.phi_xorA_gen_bound

/-- info: 'RedstoneFormal.Domain.Tight6.phi_xorB_gen_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight6.phi_xorB_gen_bound

/-- info: 'RedstoneFormal.Domain.Tight6.phi_xorBc_gen_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Domain.Tight6.phi_xorBc_gen_bound

/-! ### The reference problem `Spec` and the IR relations (`Spec*.lean`, `docs/spec_relations.md`) -/

/-- info: 'RedstoneFormal.Spec.hBoundary_iff' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.hBoundary_iff

/-- info: 'RedstoneFormal.Spec.Spec.mono' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Spec.mono

/-- info: 'RedstoneFormal.Spec.Spec.realizes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Spec.realizes

/-- info: 'RedstoneFormal.Spec.spec_none_of_noLayout' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_none_of_noLayout

/-- info: 'RedstoneFormal.Spec.spec_lower_of_noLayout' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_lower_of_noLayout

/-- info: 'RedstoneFormal.Spec.spec_static_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_static_bound

/-- info: 'RedstoneFormal.Spec.specOpt_of' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.specOpt_of

/-- info: 'RedstoneFormal.Spec.specOpt_of_bound' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.specOpt_of_bound

/-- info: 'RedstoneFormal.Spec.isOpt_le_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.isOpt_le_spec

/-- info: 'RedstoneFormal.Spec.specOpt_of_isOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.specOpt_of_isOpt

/-- info: 'RedstoneFormal.Spec.not_spec_of_interior_lever' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.not_spec_of_interior_lever

/-- info: 'RedstoneFormal.Spec.leverInj_of_bits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.leverInj_of_bits

/-- info: 'RedstoneFormal.Spec.spec_of_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_of_phi

/-- info: 'RedstoneFormal.Spec.spec_of_phiAdm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_of_phiAdm

/-- info: 'RedstoneFormal.Spec.spec_of_phiAdmL' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_of_phiAdmL

/-- info: 'RedstoneFormal.Spec.phi_lower_of_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.phi_lower_of_spec

/-- info: 'RedstoneFormal.Spec.specOpt_le_phiOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.specOpt_le_phiOpt

/-- info: 'RedstoneFormal.Spec.specWitOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.specWitOk_sound

/-- info: 'RedstoneFormal.Spec.nand8_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand8_spec

/-- info: 'RedstoneFormal.Spec.nand8_specOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand8_specOpt

/-- info: 'RedstoneFormal.Spec.nand8_specOpt_any' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand8_specOpt_any

/-- info: 'RedstoneFormal.Spec.inverter132_specOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.inverter132_specOpt

/-- info: 'RedstoneFormal.Spec.xorAuto14_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xorAuto14_spec

/-- info: 'RedstoneFormal.Spec.xorAuto14_specWit_face' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xorAuto14_specWit_face

/-- info: 'RedstoneFormal.Spec.xorAuto14_same' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xorAuto14_same

/-- info: 'RedstoneFormal.Spec.xor14_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor14_spec

/-- info: 'RedstoneFormal.Spec.xnor15_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xnor15_spec

/-- info: 'RedstoneFormal.Spec.and3_12_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.and3_12_spec

/-- info: 'RedstoneFormal.Spec.muxD18b_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.muxD18b_spec

/-- info: 'RedstoneFormal.Spec.mux17_spec_any' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux17_spec_any

/-- info: 'RedstoneFormal.Spec.mux17_not_spec' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux17_not_spec

/-- info: 'RedstoneFormal.Spec.haM18_spec_any' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.haM18_spec_any

/-- info: 'RedstoneFormal.Spec.haM18_not_spec' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.haM18_not_spec

/-- info: 'RedstoneFormal.Spec.nand8_spec_face' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand8_spec_face

/-- info: 'RedstoneFormal.Spec.dust_chain' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.dust_chain

/-- info: 'RedstoneFormal.Spec.thirty_of_level_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.thirty_of_level_one

/-- info: 'RedstoneFormal.Spec.lit_of_feeds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.lit_of_feeds

/-- info: 'RedstoneFormal.Spec.dustUniform_of_small' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.dustUniform_of_small

/-- info: 'RedstoneFormal.Spec.inMask_inj' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.inMask_inj

/-- info: 'RedstoneFormal.Spec.spec_merged_interference_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_merged_interference_bound

/-- info: 'RedstoneFormal.Spec.xor2_spec_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2_spec_lower

/-- info: 'RedstoneFormal.Spec.xnor2_spec_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xnor2_spec_lower

/-- info: 'RedstoneFormal.Spec.ha_spec_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.ha_spec_lower

/-- info: 'RedstoneFormal.Spec.mux_spec_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux_spec_lower

/-- info: 'RedstoneFormal.Spec.xor2_spec_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2_spec_interval

/-- info: 'RedstoneFormal.Spec.xnor2_spec_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xnor2_spec_interval

/-- info: 'RedstoneFormal.Spec.mux_spec_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux_spec_interval

/-- info: 'RedstoneFormal.Spec.mux_spec_any_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux_spec_any_interval

/-- info: 'RedstoneFormal.Spec.ha15_specWit' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.ha15_specWit

/-- info: 'RedstoneFormal.Spec.ha15_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.ha15_spec

/-- info: 'RedstoneFormal.Spec.ha_spec_interval15' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.ha_spec_interval15

/-- info: 'RedstoneFormal.Spec.ha_spec_any_interval15' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.ha_spec_any_interval15

/-- info: 'RedstoneFormal.Spec.ha_spec_any_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.ha_spec_any_interval

/-- info: 'RedstoneFormal.Spec.and3_spec_upper' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.and3_spec_upper

/-- info: 'RedstoneFormal.Spec.nand_default_phi_strict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_default_phi_strict

/-- info: 'RedstoneFormal.Spec.nand_spec_vs_phi' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_spec_vs_phi

/-- info: 'RedstoneFormal.Spec.xor14_phiAdm_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor14_phiAdm_merged

/-- info: 'RedstoneFormal.Spec.muxD18b_phiAdm_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.muxD18b_phiAdm_merged

/-- info: 'RedstoneFormal.Spec.mux14_specWit' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux14_specWit

/-- info: 'RedstoneFormal.Spec.mux14_specWit_13' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux14_specWit_13

/-- info: 'RedstoneFormal.Spec.mux14_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux14_spec

/-- info: 'RedstoneFormal.Spec.mux14_phiWit_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux14_phiWit_merged

/-- info: 'RedstoneFormal.Spec.mux14_phiAdm_merged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux14_phiAdm_merged

/-- info: 'RedstoneFormal.Spec.mux_spec_interval14' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux_spec_interval14

/-- info: 'RedstoneFormal.Spec.mux_spec_any_interval14' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mux_spec_any_interval14

/-- info: 'RedstoneFormal.Spec.survivor_switchSide_fails' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.survivor_switchSide_fails

/-- info: 'RedstoneFormal.Spec.xor2_phi_merged_upper' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2_phi_merged_upper

/-- info: 'RedstoneFormal.Spec.xor2_phi_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2_phi_lower

/-! ### The IR spine (`IR/*.lean`, `docs/ir_hierarchy.md`) -/

/-- info: 'RedstoneFormal.IR.Sound.upper' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.Sound.upper

/-- info: 'RedstoneFormal.IR.Sound.optComplete' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.Sound.optComplete

/-- info: 'RedstoneFormal.IR.OptComplete.lower' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.OptComplete.lower

/-- info: 'RedstoneFormal.IR.Contains.none' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.Contains.none

/-- info: 'RedstoneFormal.IR.Projects.transfers' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.Projects.transfers

/-- info: 'RedstoneFormal.IR.Transfers.upTo' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.Transfers.upTo

/-- info: 'RedstoneFormal.IR.not_lowerBound' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.not_lowerBound

/-- info: 'RedstoneFormal.IR.phi_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phi_sound

/-- info: 'RedstoneFormal.IR.phi_default_complete_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phi_default_complete_false

/-- info: 'RedstoneFormal.IR.phi_default_optComplete_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phi_default_optComplete_false

/-- info: 'RedstoneFormal.IR.phi_anyPins_complete_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phi_anyPins_complete_false

/-- info: 'RedstoneFormal.IR.cnf_refutes_phiInst' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.cnf_refutes_phiInst

/-- info: 'RedstoneFormal.IR.spec_none_of_cnf' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.spec_none_of_cnf

/-- info: 'RedstoneFormal.IR.realizes_contains' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.realizes_contains

/-- info: 'RedstoneFormal.IR.witness_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.witness_sound

/-- info: 'RedstoneFormal.IR.searchTree_transfer' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.searchTree_transfer

/-- info: 'RedstoneFormal.IR.checkS3_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.checkS3_spec

/-- info: 'RedstoneFormal.IR.checkFast_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.checkFast_spec

/-- info: 'RedstoneFormal.IR.exactLayout_contains_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.exactLayout_contains_false

/-- info: 'RedstoneFormal.IR.s5Tree_transfer_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.s5Tree_transfer_false

/-- info: 'RedstoneFormal.IR.staticBound_projects' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.staticBound_projects

/-- info: 'RedstoneFormal.IR.classNetM_full_transfers' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.classNetM_full_transfers

/-- info: 'RedstoneFormal.IR.classNet_default_transfers_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.classNet_default_transfers_false

/-! #### IR spine revision: solver-set Φ bridges, `ContainsUpTo`, dump instance, NAND2 netlist class bound -/

/-- info: 'RedstoneFormal.IR.Contains.upTo' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.Contains.upTo

/-- info: 'RedstoneFormal.IR.ContainsUpTo.none' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.IR.ContainsUpTo.none

/-- info: 'RedstoneFormal.IR.reachConfig_default' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.IR.reachConfig_default

/-- info: 'RedstoneFormal.IR.phiAdm_of_solver' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phiAdm_of_solver

/-- info: 'RedstoneFormal.IR.phiSolver_default_complete_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phiSolver_default_complete_false

/-- info: 'RedstoneFormal.IR.phiSolver_default_optComplete_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phiSolver_default_optComplete_false

/-- info: 'RedstoneFormal.IR.phiSolver_anyPins_complete_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.phiSolver_anyPins_complete_false

/-- info: 'RedstoneFormal.IR.exactLayout_containsUpTo_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.exactLayout_containsUpTo_false

/-- info: 'RedstoneFormal.IR.spec_none_of_cnf_dump' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.spec_none_of_cnf_dump

/-- info: 'RedstoneFormal.IR.classNetDefault_nand2_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.classNetDefault_nand2_false

/-! ## Track Spec-XOR: certified full-vocabulary merged bound for `Spec` (`Domain/GeoCertFit.lean`, `Domain/GeoCertIv.lean`, `SpecCert.lean`) -/

/-- info: 'RedstoneFormal.Domain.GeoCertFit.fitA_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertFit.fitA_sound

/-- info: 'RedstoneFormal.Domain.GeoCertFit.dustFit_of_plan' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertFit.dustFit_of_plan

/-- info: 'RedstoneFormal.Domain.GeoCertFit.vsound_validF' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertFit.vsound_validF

/-- info: 'RedstoneFormal.Domain.GeoCertFit.checkFit_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertFit.checkFit_sound

/-- info: 'RedstoneFormal.Domain.GeoCertFit.checkCertFitFast_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertFit.checkCertFitFast_eq

/-- info: 'RedstoneFormal.Domain.GeoCertFit.checkCertFit_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertFit.checkCertFit_false

/-- info: 'RedstoneFormal.Domain.GeoCertIv.ivVal_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertIv.ivVal_le

/-- info: 'RedstoneFormal.Domain.GeoCertIv.checkV3_sound_aux' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertIv.checkV3_sound_aux

/-- info: 'RedstoneFormal.Domain.GeoCertIv.checkIv_sound_m' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertIv.checkIv_sound_m

/-- info: 'RedstoneFormal.Domain.GeoCertIv.checkCertIvFast_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertIv.checkCertIvFast_eq

/-- info: 'RedstoneFormal.Domain.GeoCertIv.zip_unique' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertIv.zip_unique

/-- info: 'RedstoneFormal.Domain.GeoCertIv.count_demand_le_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.GeoCertIv.count_demand_le_one

/-- info: 'RedstoneFormal.Spec.classNetM_inputs' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.classNetM_inputs

/-- info: 'RedstoneFormal.Spec.mem_inMask_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mem_inMask_iff

/-- info: 'RedstoneFormal.Spec.spec_certIv_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_certIv_bound

/-- info: 'RedstoneFormal.Spec.xor2FullInst_spec' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2FullInst_spec

/-- info: 'RedstoneFormal.Spec.xor2_spec_certIv_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2_spec_certIv_bound

/-- info: 'RedstoneFormal.Spec.xor2_spec_certIvFast_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2_spec_certIvFast_bound

/-- info: 'RedstoneFormal.Spec.xor2_spec_none_of_certIv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor2_spec_none_of_certIv

/-! ## Anytime lower bounds: budget-free search trees (`SearchAnytime.lean`, `SpecAnytime.lean`, `docs/anytime_bounds.md`) -/

/-- info: 'RedstoneFormal.Domain.expand_eq_cached' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.expand_eq_cached

/-- info: 'RedstoneFormal.Domain.expandWF_eq_cached' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.expandWF_eq_cached

/-- info: 'RedstoneFormal.Search.xorFloor_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.xorFloor_sound

/-- info: 'RedstoneFormal.Search.Anytime.LB.below_min_left' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.below_min_left

/-- info: 'RedstoneFormal.Search.Anytime.LB.below_min_right' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.below_min_right

/-- info: 'RedstoneFormal.Search.Anytime.LB.below_of_leq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.below_of_leq

/-- info: 'RedstoneFormal.Search.Anytime.LB.leq_refl' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.leq_refl

/-- info: 'RedstoneFormal.Search.Anytime.LB.min_mono' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.min_mono

/-- info: 'RedstoneFormal.Search.Anytime.minO_some' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.minO_some

/-- info: 'RedstoneFormal.Search.Anytime.mkCtx_ok' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.mkCtx_ok

/-- info: 'RedstoneFormal.Search.Anytime.quotaValA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.quotaValA_eq

/-- info: 'RedstoneFormal.Search.Anytime.allowCountA_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.allowCountA_eq

/-- info: 'RedstoneFormal.Search.Anytime.lbA_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.lbA_sound

/-- info: 'RedstoneFormal.Search.Anytime.semV_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.semV_sound

/-- info: 'RedstoneFormal.Search.Anytime.parPair_eq' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.parPair_eq

/-- info: 'RedstoneFormal.Search.Anytime.empty_toDom' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.empty_toDom

/-- info: 'RedstoneFormal.Search.Anytime.mn_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.mn_sound

/-- info: 'RedstoneFormal.Search.Anytime.lemmas_bounded' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.lemmas_bounded

/-- info: 'RedstoneFormal.Search.Anytime.cpC_ok' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.cpC_ok

/-- info: 'RedstoneFormal.Search.Anytime.checkMinPar_below' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.checkMinPar_below

/-- info: 'RedstoneFormal.Search.Anytime.checkMinPar_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.checkMinPar_sound

/-- info: 'RedstoneFormal.Search.Anytime.checkMin_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.checkMin_sound

/-- info: 'RedstoneFormal.Search.Anytime.checkMin_top_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.checkMin_top_sound

/-- info: 'RedstoneFormal.Search.Anytime.checkMinPar_top_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.checkMinPar_top_sound

/-- info: 'RedstoneFormal.Search.Anytime.noLayout_of_checkMin' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.noLayout_of_checkMin

/-- info: 'RedstoneFormal.Search.Anytime.noLayout_of_checkMin_top' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.noLayout_of_checkMin_top

/-- info: 'RedstoneFormal.Search.Anytime.mn_par' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.mn_par

/-- info: 'RedstoneFormal.Search.Anytime.checkMinPar_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.checkMinPar_eq

/-- info: 'RedstoneFormal.Search.Anytime.expand_mono' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.expand_mono

/-- info: 'RedstoneFormal.Search.Anytime.expand_leaf' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.expand_leaf

/-- info: 'RedstoneFormal.Search.Anytime.checkMin_expand' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.checkMin_expand

/-- info: 'RedstoneFormal.Search.Anytime.LB.below_max' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.below_max

/-- info: 'RedstoneFormal.Search.Anytime.LB.leq_max_left' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.leq_max_left

/-- info: 'RedstoneFormal.Search.Anytime.LB.max_mono_right' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.max_mono_right

/-- info: 'RedstoneFormal.Search.Anytime.LB.leq_trans' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.LB.leq_trans

/-- info: 'RedstoneFormal.Search.Anytime.capOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.capOk_sound

/-- info: 'RedstoneFormal.Search.Anytime.cap_ge' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.cap_ge

/-- info: 'RedstoneFormal.Search.Anytime.expand_cap' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.expand_cap

/-- info: 'RedstoneFormal.Search.Anytime.expand_lb_cap' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.expand_lb_cap

/-- info: 'RedstoneFormal.Search.Anytime.expand_bound_cap' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.expand_bound_cap

/-- info: 'RedstoneFormal.Search.Anytime.expand_sem_cap' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Search.Anytime.expand_sem_cap

/-- info: 'RedstoneFormal.Spec.spec_lower_of_checkMin' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_lower_of_checkMin

/-- info: 'RedstoneFormal.Spec.spec_lower_of_checkMinPar' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_lower_of_checkMinPar

/-- info: 'RedstoneFormal.Spec.spec_none_of_checkMin_top' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.spec_none_of_checkMin_top

/-- info: 'RedstoneFormal.Spec.specOpt_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.specOpt_exists

/-- info: 'RedstoneFormal.Spec.anytime_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.anytime_interval

/-- info: 'RedstoneFormal.Spec.anytime_interval_par' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.anytime_interval_par

/-- info: 'RedstoneFormal.Spec.anytime_specOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.anytime_specOpt

/-- info: 'RedstoneFormal.Spec.anytime_top_witness_absurd' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.anytime_top_witness_absurd

/-- info: 'RedstoneFormal.Spec.maskFn_eq_ttFn' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.maskFn_eq_ttFn

/-- info: 'RedstoneFormal.Spec.maskInst_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.maskInst_eq

/-- info: 'RedstoneFormal.Spec.anytime_check_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.anytime_check_interval

/-- info: 'RedstoneFormal.Spec.pairFloor_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.pairFloor_sound

/-- info: 'RedstoneFormal.Spec.checkSpecMinPar_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.checkSpecMinPar_sound

/-- info: 'RedstoneFormal.Spec.anytime_check_spec_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.anytime_check_spec_interval

/-- info: 'RedstoneFormal.Spec.unary_spec_roots' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.unary_spec_roots

/-- info: 'RedstoneFormal.Spec.unary_tree_reject' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.unary_tree_reject

/-- info: 'RedstoneFormal.Spec.xor_anytime_root' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor_anytime_root

/-- info: 'RedstoneFormal.Spec.half_adder_anytime_root' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.half_adder_anytime_root

/-- info: 'RedstoneFormal.Spec.half_subtractor_anytime_root' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.half_subtractor_anytime_root

/-- info: 'RedstoneFormal.Spec.xor_anytime_reject' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor_anytime_reject

/-- info: 'RedstoneFormal.Spec.xor_floor_three_inputs' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.xor_floor_three_inputs

/-- info: 'RedstoneFormal.Spec.nand_anytime_root' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_root

/-- info: 'RedstoneFormal.Spec.nand_anytime_split' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_split

/-- info: 'RedstoneFormal.Spec.nand_anytime_ref' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_ref

/-- info: 'RedstoneFormal.Spec.nand_anytime_reject' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_reject

/-- info: 'RedstoneFormal.Spec.nand_anytime_cap' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_cap

/-- info: 'RedstoneFormal.Spec.nand_anytime_cap_reject' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_cap_reject

/-- info: 'RedstoneFormal.Spec.nand_anytime_fuel0' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_fuel0

/-- info: 'RedstoneFormal.Spec.nand_anytime_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_lower

/-- info: 'RedstoneFormal.Spec.nand_anytime_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_interval

/-- info: 'RedstoneFormal.Spec.nand_anytime_specOpt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.nand_anytime_specOpt

/-- info: 'RedstoneFormal.Spec.inverter_anytime_sem' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.inverter_anytime_sem

/-- info: 'RedstoneFormal.IR.checkMin_spec_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.IR.checkMin_spec_lower

/-! ## Wiring lower bound (`docs/wire_lower_bound.md`) -/

/-- info: 'RedstoneFormal.Domain.Wire.step_opposite' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.step_opposite

/-- info: 'RedstoneFormal.Domain.Wire.step4_eq' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.step4_eq

/-- info: 'RedstoneFormal.Domain.Wire.step4_down' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.step4_down

/-- info: 'RedstoneFormal.Domain.Wire.Link.symm' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Link.symm

/-- info: 'RedstoneFormal.Domain.Wire.SLink.symm' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.SLink.symm

/-- info: 'RedstoneFormal.Domain.Wire.Diag.symm' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Diag.symm

/-- info: 'RedstoneFormal.Domain.Wire.link_step' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.link_step

/-- info: 'RedstoneFormal.Domain.Wire.FConn.trans' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.FConn.trans

/-- info: 'RedstoneFormal.Domain.Wire.FConn.of_link' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.FConn.of_link

/-- info: 'RedstoneFormal.Domain.Wire.FConn.symm' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.FConn.symm

/-- info: 'RedstoneFormal.Domain.Wire.fconn_step' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.fconn_step

/-- info: 'RedstoneFormal.Domain.Wire.SConn.trans' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.SConn.trans

/-- info: 'RedstoneFormal.Domain.Wire.SConn.symm' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.SConn.symm

/-- info: 'RedstoneFormal.Domain.Wire.SConn.fconn' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.SConn.fconn

/-- info: 'RedstoneFormal.Domain.Wire.WConn.trans' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.WConn.trans

/-- info: 'RedstoneFormal.Domain.Wire.WConn.symm' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.WConn.symm

/-- info: 'RedstoneFormal.Domain.Wire.SConn.wconn' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.SConn.wconn

/-- info: 'RedstoneFormal.Domain.Wire.dustBased_of_dustOnSolid' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dustBased_of_dustOnSolid

/-- info: 'RedstoneFormal.Domain.Wire.Diag.sconn' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Diag.sconn

/-- info: 'RedstoneFormal.Domain.Wire.WConn.sconn' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.WConn.sconn

/-- info: 'RedstoneFormal.Domain.Wire.Closed.not' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Closed.not

/-- info: 'RedstoneFormal.Domain.Wire.closed_wconn' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.closed_wconn

/-- info: 'RedstoneFormal.Domain.Wire.Closed.step' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Closed.step

/-- info: 'RedstoneFormal.Domain.Wire.and_lit_agree' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.and_lit_agree

/-- info: 'RedstoneFormal.Domain.Wire.and_level_agree' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.and_level_agree

/-- info: 'RedstoneFormal.Domain.Wire.ne_air_of_solid' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.ne_air_of_solid

/-- info: 'RedstoneFormal.Domain.Wire.strongPowered_agree' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.strongPowered_agree

/-- info: 'RedstoneFormal.Domain.Wire.dustPowered_agree' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dustPowered_agree

/-- info: 'RedstoneFormal.Domain.Wire.blockPowered_agree' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.blockPowered_agree

/-- info: 'RedstoneFormal.Domain.Wire.drivesDust_agree' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.drivesDust_agree

/-- info: 'RedstoneFormal.Domain.Wire.dustNeighbors_closed' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dustNeighbors_closed

/-- info: 'RedstoneFormal.Domain.Wire.dustTarget_agree' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dustTarget_agree

/-- info: 'RedstoneFormal.Domain.Wire.repeaterInput_agree' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.repeaterInput_agree

/-- info: 'RedstoneFormal.Domain.Wire.cellSettled_agree' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.cellSettled_agree

/-- info: 'RedstoneFormal.Domain.Wire.settled_glue' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.settled_glue

/-- info: 'RedstoneFormal.Domain.Wire.settled_input_congr' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.settled_input_congr

/-- info: 'RedstoneFormal.Domain.Wire.dependency_closed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dependency_closed

/-- info: 'RedstoneFormal.Domain.Wire.dependency_wconn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dependency_wconn

/-- info: 'RedstoneFormal.Domain.Wire.dependency_sconn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dependency_sconn

/-- info: 'RedstoneFormal.Domain.Wire.dependency_fconn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dependency_fconn

/-- info: 'RedstoneFormal.Domain.Wire.dependsOn_of_flip' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.dependsOn_of_flip

/-- info: 'RedstoneFormal.Domain.Wire.lever_sconn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.lever_sconn

/-- info: 'RedstoneFormal.Domain.Wire.lever_fconn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.lever_fconn

/-- info: 'RedstoneFormal.Domain.Wire.Grown.poly' does not depend on any axioms -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Grown.poly

/-- info: 'RedstoneFormal.Domain.Wire.Grown.nodup' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Grown.nodup

/-- info: 'RedstoneFormal.Domain.Wire.Grown.ne_air' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Grown.ne_air

/-- info: 'RedstoneFormal.Domain.Wire.Grown.extend' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Grown.extend

/-- info: 'RedstoneFormal.Domain.Wire.Grown.cover' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Grown.cover

/-- info: 'RedstoneFormal.Domain.Wire.Poly.box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Poly.box

/-- info: 'RedstoneFormal.Domain.Wire.Poly.span' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.Poly.span

/-- info: 'RedstoneFormal.Domain.Wire.steiner_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.steiner_bound

/-- info: 'RedstoneFormal.Domain.Wire.fconn_span' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.fconn_span

/-- info: 'RedstoneFormal.Domain.Wire.fconn_dist' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.fconn_dist

/-- info: 'RedstoneFormal.Domain.Wire.lever_dist_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Domain.Wire.lever_dist_bound

/-- info: 'RedstoneFormal.Spec.pinEnc_lev' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.pinEnc_lev

/-- info: 'RedstoneFormal.Spec.SpecAt.finite' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.finite

/-- info: 'RedstoneFormal.Spec.dustBased_of_support' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.dustBased_of_support

/-- info: 'RedstoneFormal.Spec.SpecAt.spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.spec

/-- info: 'RedstoneFormal.Spec.SpecAt.static_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.static_bound

/-- info: 'RedstoneFormal.Spec.SpecAt.sconn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.sconn

/-- info: 'RedstoneFormal.Spec.SpecAt.fconn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.fconn

/-- info: 'RedstoneFormal.Spec.SpecAt.lever_ne_air' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.lever_ne_air

/-- info: 'RedstoneFormal.Spec.SpecAt.wire_dist' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.wire_dist

/-- info: 'RedstoneFormal.Spec.SpecAt.fconn_of_depConn' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.fconn_of_depConn

/-- info: 'RedstoneFormal.Spec.SpecAt.fconn_terminal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.fconn_terminal

/-- info: 'RedstoneFormal.Spec.SpecAt.wire_span' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.wire_span

/-- info: 'RedstoneFormal.Spec.SpecAt.steiner' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.steiner

/-- info: 'RedstoneFormal.Spec.hub_of_check' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.hub_of_check

/-- info: 'RedstoneFormal.Spec.depConn_pin' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.depConn_pin

/-- info: 'RedstoneFormal.Spec.SpecAt.wire_span_hub' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.wire_span_hub

/-- info: 'RedstoneFormal.Spec.SpecAt.steiner_hub' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.steiner_hub

/-- info: 'RedstoneFormal.Spec.fullAdder_hub' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.fullAdder_hub

/-- info: 'RedstoneFormal.Spec.decoder_hub' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.decoder_hub

/-- info: 'RedstoneFormal.Spec.decoder_full' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.decoder_full

/-- info: 'RedstoneFormal.Spec.adder2_hub' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.adder2_hub

/-- info: 'RedstoneFormal.Spec.adder8_hub' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.adder8_hub

/-- info: 'RedstoneFormal.Spec.WireTight.fin' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.fin

/-- info: 'RedstoneFormal.Spec.WireTight.support' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.support

/-- info: 'RedstoneFormal.Spec.WireTight.gateAcyclic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.gateAcyclic

/-- info: 'RedstoneFormal.Spec.WireTight.settled' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.settled

/-- info: 'RedstoneFormal.Spec.WireTight.mem_cells' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.mem_cells

/-- info: 'RedstoneFormal.Spec.WireTight.specAt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.specAt

/-- info: 'RedstoneFormal.Spec.WireTight.tight_blocks' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.tight_blocks

/-- info: 'RedstoneFormal.Spec.WireTight.depends' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireTight.depends

/-! ### Pinned mounts (`SpecAtK`) and the real pin geometries (`SpecWireInst.lean`) -/

/-- info: 'RedstoneFormal.Spec.mount_solid' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.mount_solid

/-- info: 'RedstoneFormal.Spec.SpecAtK.specAt' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAtK.specAt

/-- info: 'RedstoneFormal.Spec.SpecAtK.spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAtK.spec

/-- info: 'RedstoneFormal.Spec.SpecAt.toK' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAt.toK

/-- info: 'RedstoneFormal.Spec.SpecAtK.lever_mount_solid' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAtK.lever_mount_solid

/-- info: 'RedstoneFormal.Spec.SpecAtK.out_mount_solid' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAtK.out_mount_solid

/-- info: 'RedstoneFormal.Spec.SpecAtK.terminal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAtK.terminal

/-- info: 'RedstoneFormal.Spec.SpecAtK.wire_span_hub' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAtK.wire_span_hub

/-- info: 'RedstoneFormal.Spec.SpecAtK.steiner_hub' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.SpecAtK.steiner_hub

-- BEGIN GENERATED WIRE GUARDS
/-- info: 'RedstoneFormal.Spec.WireInst.faExopt.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faExopt.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.faExopt.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faExopt.wire

/-- info: 'RedstoneFormal.Spec.WireInst.faEx13x7.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faEx13x7.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.faEx13x7.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faEx13x7.wire

/-- info: 'RedstoneFormal.Spec.WireInst.faBaseline.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faBaseline.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.faBaseline.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faBaseline.wire

/-- info: 'RedstoneFormal.Spec.WireInst.adder2.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder2.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.adder2.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder2.wire

/-- info: 'RedstoneFormal.Spec.WireInst.adder8.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder8.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.adder8.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder8.wire

/-- info: 'RedstoneFormal.Spec.WireInst.decNative.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decNative.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.decNative.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decNative.wire

/-- info: 'RedstoneFormal.Spec.WireInst.decMatrix.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decMatrix.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.decMatrix.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decMatrix.wire

/-- info: 'RedstoneFormal.Spec.WireInst.decWholeExact.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decWholeExact.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.decWholeExact.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decWholeExact.wire

/-- info: 'RedstoneFormal.Spec.WireInst.decVoxel.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decVoxel.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.decVoxel.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decVoxel.wire

/-- info: 'RedstoneFormal.Spec.WireInst.faBaseline_264.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faBaseline_264.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.faBaseline_264.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.faBaseline_264.wire

/-- info: 'RedstoneFormal.Spec.WireInst.adder2_583.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder2_583.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.adder2_583.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder2_583.wire

/-- info: 'RedstoneFormal.Spec.WireInst.adder8_2791.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder8_2791.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.adder8_2791.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.adder8_2791.wire

/-- info: 'RedstoneFormal.Spec.WireInst.decMatrix_2413.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decMatrix_2413.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.decMatrix_2413.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decMatrix_2413.wire

/-- info: 'RedstoneFormal.Spec.WireInst.decWholeExact_3090.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decWholeExact_3090.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.decWholeExact_3090.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decWholeExact_3090.wire

/-- info: 'RedstoneFormal.Spec.WireInst.decVoxel_2003.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decVoxel_2003.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.decVoxel_2003.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.decVoxel_2003.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfFaBaseline_322.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfFaBaseline_322.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfFaBaseline_322.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfFaBaseline_322.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfFaBaseline_412.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfFaBaseline_412.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfFaBaseline_412.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfFaBaseline_412.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfAdder2_599.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfAdder2_599.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfAdder2_599.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfAdder2_599.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfAdder8_2767.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfAdder8_2767.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfAdder8_2767.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfAdder8_2767.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecMatrix_2467.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecMatrix_2467.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecMatrix_2467.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecMatrix_2467.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecMatrix_2627.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecMatrix_2627.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecMatrix_2627.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecMatrix_2627.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecWholeExact_3830.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecWholeExact_3830.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecWholeExact_3830.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecWholeExact_3830.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecWholeExact_4060.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecWholeExact_4060.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecWholeExact_4060.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecWholeExact_4060.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecVoxel_2174.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecVoxel_2174.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecVoxel_2174.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecVoxel_2174.wire

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecVoxel_2254.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecVoxel_2254.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.pfDecVoxel_2254.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.pfDecVoxel_2254.wire

/-- info: 'RedstoneFormal.Spec.WireInst.psFaBaseline_384.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psFaBaseline_384.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.psFaBaseline_384.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psFaBaseline_384.wire

/-- info: 'RedstoneFormal.Spec.WireInst.psAdder2_599.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psAdder2_599.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.psAdder2_599.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psAdder2_599.wire

/-- info: 'RedstoneFormal.Spec.WireInst.psAdder8_2767.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psAdder8_2767.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.psAdder8_2767.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psAdder8_2767.wire

/-- info: 'RedstoneFormal.Spec.WireInst.psDecMatrix_2739.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psDecMatrix_2739.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.psDecMatrix_2739.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psDecMatrix_2739.wire

/-- info: 'RedstoneFormal.Spec.WireInst.psDecWholeExact_3862.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psDecWholeExact_3862.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.psDecWholeExact_3862.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psDecWholeExact_3862.wire

/-- info: 'RedstoneFormal.Spec.WireInst.psDecVoxel_2570.hpwl' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psDecVoxel_2570.hpwl

/-- info: 'RedstoneFormal.Spec.WireInst.psDecVoxel_2570.wire' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.WireInst.psDecVoxel_2570.wire
-- END GENERATED WIRE GUARDS

/-! ### Pinned S0 certificates -/

/-- info: 'RedstoneFormal.Spec.Pinned.nearby_of_feed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Pinned.nearby_of_feed

/-- info: 'RedstoneFormal.Spec.Pinned.stageOK_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Pinned.stageOK_sound

/-- info: 'RedstoneFormal.Spec.Pinned.mountOK_sound' depends on axioms: [propext] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Pinned.mountOK_sound

/-- info: 'RedstoneFormal.Spec.Pinned.check_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Pinned.check_sound

/-- info: 'RedstoneFormal.Spec.Pinned.checkStream_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Pinned.checkStream_sound

/-- info: 'RedstoneFormal.Spec.Pinned.checkParallel_eq_checkStream' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Pinned.checkParallel_eq_checkStream

/-- info: 'RedstoneFormal.Spec.Pinned.checkParallel_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneFormal.Spec.Pinned.checkParallel_sound
