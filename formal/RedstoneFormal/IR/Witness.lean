import RedstoneFormal.IR.Basic
import RedstoneFormal.SpecWitness

/-!
# IR: witness cell lists (level `world`)

The set: cell lists `cells` with a bit map `σ` that pass `specWitOk P I b cells σ`
(`SpecWitness.lean`); decoding `witWorld I.box cells`, cost `b`. A SAT model or a survivor
embedding becomes a `Spec` upper bound only through this check.

* Bridge (down, proved): `witness_sound`, a wrapper of `Spec.specWitOk_sound`. Hypothesis
  `Periodic I` (true for every `ttInst`, `ttInst_periodic`).
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Search.Lib
open RedstoneFormal.Spec

/-- **Witness → World**: a checked witness is a `Spec P` member with `b` blocks. -/
def WitnessSound : Prop :=
  ∀ (P : PinRule) (I : Instance) (b : Nat) (σ : List Nat), Periodic I →
    Sound P I (fun cells => specWitOk P I b cells σ = true) (witWorld I.box) (fun _ => b)

/-- **Bridge witness → World** (`specWitOk_sound`). -/
theorem witness_sound : WitnessSound :=
  fun _ _ _ _ hp _ h => specWitOk_sound hp h

end RedstoneFormal.IR
