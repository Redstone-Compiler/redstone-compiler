import AeneasBridge.Stages
import AeneasBridge.GateAcyclic
import AeneasBridge.ExactCoreProp
import AeneasBridge.ExactCoreBound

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

/-! The bound bridge `BoundAgrees`: Rust `block_bound_supp` = Lean `Domain.blockBoundSupp`
(`AeneasBridge/ExactCoreBound.lean`). -/

/-- info: 'RedstoneAeneas.ExactCoreBridge.boundAgrees' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.boundAgrees

/-- info: 'RedstoneAeneas.ExactCoreBridge.block_bound_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.block_bound_spec

/-- info: 'RedstoneAeneas.ExactCoreBridge.covers_exists' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.covers_exists

/-! Track S1b: the bound bridge for every size the crate represents (`n ≤ 2`, with
`n = 0`), totality on every `u32` input, and the chained soundness of the Rust value
(`docs/exact_core_aeneas.md`, section 2.5). -/

/-- info: 'RedstoneAeneas.ExactCoreBridge.boundAgreesLe2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.boundAgreesLe2

/-- info: 'RedstoneAeneas.ExactCoreBridge.boundTotal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.boundTotal

/-- info: 'RedstoneAeneas.ExactCoreBridge.boundLe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.boundLe

/-- info: 'RedstoneAeneas.ExactCoreBridge.rust_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.rust_bound_sound

/-- info: 'RedstoneAeneas.ExactCoreBridge.covers_exists_le2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.ExactCoreBridge.covers_exists_le2
