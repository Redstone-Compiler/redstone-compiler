import AeneasBridge.Stages
import AeneasBridge.GateAcyclic
import AeneasBridge.ExactCoreProp

/-! Axiom audit: the bridge theorems use only Lean's standard axioms (no `sorry`,
no axiom from the Aeneas standard-library models). The build fails if this list
changes. -/

/-- info: 'RedstoneAeneas.stages_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.stages_spec

/-- info: 'RedstoneAeneas.gateAcyclic_of_stages' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.gateAcyclic_of_stages

/-- info: 'RedstoneAeneas.stages_no_panic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.stages_no_panic

/-! Track S1: the Rust `exact_core` propagation equals the Lean twin `Search.Core`
and is sound (`docs/exact_core_aeneas.md`). -/

/-- info: 'RedstoneAeneas.ExactCoreBridge.sweep_cell_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.sweep_cell_spec

/-- info: 'RedstoneAeneas.ExactCoreBridge.propagate_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.propagate_spec

/-- info: 'RedstoneAeneas.ExactCoreBridge.fix_fuel_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.fix_fuel_spec

/-- info: 'RedstoneAeneas.ExactCoreBridge.rust_propagate_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.rust_propagate_sound
