import AeneasBridge.Stages
import AeneasBridge.GateAcyclic

/-! Axiom audit: the bridge theorems use only Lean's standard axioms (no `sorry`,
no axiom from the Aeneas standard-library models). The build fails if this list
changes. -/

/-- info: 'RedstoneAeneas.stages_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.stages_spec

/-- info: 'RedstoneAeneas.gateAcyclic_of_stages' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.gateAcyclic_of_stages

/-- info: 'RedstoneAeneas.stages_no_panic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms RedstoneAeneas.stages_no_panic
